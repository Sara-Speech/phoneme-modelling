"""Fine-tunes Sara's wav2vec2 CTC phoneme model on the synthetic clips (needs a GPU for a full run).

    uv run --group training python -m phoneme_modelling.training.finetune_sara \
        --splits data/splits/splits_voice.csv --audio-base-dir data \
        --model .hf_cache/sara/wav2vec2-xls-r-300m-timit-phoneme --output models/sara-finetuned

The label is actual_phoneme_ipa (the sound that is in the clip, so a distorted clip is labelled with the error),
written in the checkpoint's own tokens. The checkpoint's tokenizer and 44-way CTC head are reused unchanged, and the
feature encoder is frozen. Validation phoneme error rate (PER) is computed every epoch, the best epoch is kept, and
training stops after --patience epochs without improvement. Weights are only written to --output; nothing is uploaded.

The first runs (2026-11-24, one T4) used these defaults with --prep raw: best epoch 10 of 13, about 33 minutes.
Score the result with the sara_finetuned evaluator (see the README).
"""
import argparse
import inspect
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import pandas as pd
import torch
from transformers import (
    EarlyStoppingCallback,
    Trainer,
    TrainerCallback,
    TrainingArguments,
    Wav2Vec2ForCTC,
    Wav2Vec2Processor,
)

from phoneme_modelling.training.audio_prep import PREPS, load_prepared

SAMPLE_RATE = 16000
# the repo writes these sounds differently from the TIMIT checkpoint vocab
TO_CHECKPOINT_IPA = {"tʃ": "ʧ", "dʒ": "ʤ", "ɡ": "g", "r": "ɹ"}


class Labeler:
    """Turns an IPA label into checkpoint token ids, longest token first, so "aʊ" is one token and not two."""

    def __init__(self, tokenizer: Any):
        self.tokenizer = tokenizer
        not_phonemes = set(tokenizer.all_special_tokens) | {tokenizer.word_delimiter_token, " "}
        self.tokens = sorted((t for t in tokenizer.get_vocab() if t not in not_phonemes), key=lambda t: (-len(t), t))

    def segment(self, ipa: str) -> list[str]:
        text = str(ipa).strip().replace(" ", "")
        for repo_ipa, checkpoint_ipa in TO_CHECKPOINT_IPA.items():
            text = text.replace(repo_ipa, checkpoint_ipa)
        if not text:
            raise ValueError("empty IPA label")
        tokens, i = [], 0
        while i < len(text):
            token = next((t for t in self.tokens if text.startswith(t, i)), None)
            if token is None:
                raise ValueError(f"symbol {text[i]!r} in {ipa!r} is not in the model vocab")
            tokens.append(token)
            i += len(token)
        return tokens

    def ids(self, ipa: str) -> list[int]:
        return self.tokenizer.convert_tokens_to_ids(self.segment(ipa))


def edit_distance(reference: list[int], hypothesis: list[int]) -> int:
    previous = list(range(len(hypothesis) + 1))
    for i, ref_token in enumerate(reference, 1):
        current = [i]
        for j, hyp_token in enumerate(hypothesis, 1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (ref_token != hyp_token)))
        previous = current
    return previous[-1]


def collapse_ctc(ids, skip: set[int]) -> list[int]:
    """Greedy CTC decode of argmax ids: merge repeats, then drop padding, blanks and word delimiters."""
    out, previous = [], None
    for token in ids:
        if token != previous and token not in skip:
            out.append(int(token))
        previous = token
    return out


def non_phoneme_ids(tokenizer: Any) -> set[int]:
    ids = {tokenizer.pad_token_id, tokenizer.unk_token_id, tokenizer.bos_token_id, tokenizer.eos_token_id,
           tokenizer.convert_tokens_to_ids("|"), tokenizer.convert_tokens_to_ids(" ")}
    return {i for i in ids if i is not None}


class ClipDataset(torch.utils.data.Dataset):
    def __init__(self, rows: pd.DataFrame, processor: Any, labeler: Labeler, prep: str):
        self.items = []
        for row in rows.itertuples():
            audio, sample_rate = load_prepared(row.file_path, prep)
            if sample_rate != SAMPLE_RATE:
                audio = librosa.resample(audio, orig_sr=sample_rate, target_sr=SAMPLE_RATE)
            values = processor.feature_extractor(audio, sampling_rate=SAMPLE_RATE).input_values[0]
            self.items.append({"input_values": np.asarray(values, dtype=np.float32),
                               "labels": labeler.ids(row.actual_phoneme_ipa)})

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> dict:
        return self.items[i]


@dataclass
class CTCCollator:
    processor: Any

    def __call__(self, features: list[dict]) -> dict:
        batch = self.processor.feature_extractor.pad([{"input_values": f["input_values"]} for f in features],
                                                     padding=True, return_attention_mask=True, return_tensors="pt")
        labels = self.processor.tokenizer.pad({"input_ids": [f["labels"] for f in features]}, padding=True,
                                              return_tensors="pt")
        batch["labels"] = labels["input_ids"].masked_fill(labels["attention_mask"].ne(1), -100)
        return batch


class JsonLog(TrainerCallback):
    def __init__(self, path: Path):
        self.path = path

    def on_log(self, args, state, control, logs=None, **kwargs):
        with open(self.path, "a", encoding="utf-8") as log_file:
            log_file.write(json.dumps({"step": state.global_step, "epoch": state.epoch, **(logs or {})}) + "\n")


def load_split_rows(splits_path: Path, audio_base_dir: Path | None, fold: str | None,
                    max_clips: int) -> dict[str, pd.DataFrame]:
    rows = pd.read_csv(splits_path)
    if "fold" in rows.columns:
        if fold is None:
            raise ValueError(f"{splits_path} has folds {sorted(rows.fold.astype(str).unique())}; pick one with --fold")
        rows = rows[rows.fold.astype(str) == fold]
    if audio_base_dir is not None:
        rows["file_path"] = [p if Path(p).is_absolute() else str(audio_base_dir / p) for p in rows.file_path]
    missing = [p for p in rows.file_path if not Path(p).is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} of {len(rows)} clips not found, e.g. {missing[0]}")
    by_split = {split: rows[rows.split == split] for split in ("train", "val")}
    if max_clips:
        by_split = {split: part.sample(min(len(part), max_clips), random_state=0) for split, part in by_split.items()}
    return by_split


def training_arguments(args: argparse.Namespace) -> TrainingArguments:
    use_cuda = torch.cuda.is_available()
    parameters = inspect.signature(TrainingArguments.__init__).parameters
    # transformers 4 has warmup_ratio; 5 folded it into warmup_steps, where a float below 1 is a ratio
    warmup = {"warmup_ratio": args.warmup} if "warmup_ratio" in parameters else {"warmup_steps": args.warmup}
    return TrainingArguments(
        output_dir=str(args.output), per_device_train_batch_size=args.batch_size, per_device_eval_batch_size=16,
        gradient_accumulation_steps=args.grad_accum, num_train_epochs=args.epochs, max_steps=args.max_steps,
        learning_rate=args.lr, weight_decay=0.01, lr_scheduler_type="linear", fp16=use_cuda, **warmup,
        eval_strategy="epoch", save_strategy="epoch", save_total_limit=1, load_best_model_at_end=True,
        metric_for_best_model="per", greater_is_better=False, save_only_model=True, logging_steps=10,
        report_to=[], seed=args.seed, data_seed=args.seed, remove_unused_columns=False,
        dataloader_num_workers=2 if use_cuda else 0, use_cpu=not use_cuda,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--splits", type=Path, required=True, help="a CSV from phoneme_modelling.training.splits")
    parser.add_argument("--fold", help="for a leave-one-out CSV, the held-out voice or generator")
    parser.add_argument("--audio-base-dir", type=Path, help="relative file_paths are resolved against this")
    parser.add_argument("--model", required=True, help="local folder of the Sara checkpoint to start from")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prep", choices=PREPS, default="raw", help="audio cleanup, see training/audio_prep.py")
    parser.add_argument("--epochs", type=float, default=20)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--warmup", type=float, default=0.1, help="share of steps spent warming up")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-steps", type=int, default=-1, help="stop after this many steps (smoke test)")
    parser.add_argument("--max-clips", type=int, default=0, help="use at most this many clips per split (smoke test)")
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    processor = Wav2Vec2Processor.from_pretrained(args.model)
    labeler = Labeler(processor.tokenizer)
    rows = load_split_rows(args.splits, args.audio_base_dir, args.fold, args.max_clips)
    started = time.time()
    datasets = {split: ClipDataset(part, processor, labeler, args.prep) for split, part in rows.items()}
    print({split: len(d) for split, d in datasets.items()}, f"clips loaded in {time.time() - started:.0f} s")

    model = Wav2Vec2ForCTC.from_pretrained(args.model, ctc_loss_reduction="mean", ctc_zero_infinity=True,
                                           pad_token_id=processor.tokenizer.pad_token_id)
    if model.lm_head.out_features != len(processor.tokenizer):
        raise ValueError("the checkpoint's CTC head and tokenizer have different sizes")
    model.freeze_feature_encoder()
    skip = non_phoneme_ids(processor.tokenizer)

    def compute_metrics(prediction) -> dict:
        edits = reference_length = exact = 0
        for predicted, labels in zip(prediction.predictions, prediction.label_ids):
            reference = [int(t) for t in labels if t != -100]
            hypothesis = collapse_ctc([t for t in predicted if t != -100], skip)
            edits += edit_distance(reference, hypothesis)
            reference_length += len(reference)
            exact += hypothesis == reference
        return {"per": edits / max(reference_length, 1), "exact": exact / len(prediction.predictions)}

    trainer = Trainer(
        model=model, args=training_arguments(args), train_dataset=datasets["train"], eval_dataset=datasets["val"],
        data_collator=CTCCollator(processor), compute_metrics=compute_metrics,
        preprocess_logits_for_metrics=lambda logits, labels: logits.argmax(-1),
        callbacks=[JsonLog(args.output / "train_log.jsonl"), EarlyStoppingCallback(early_stopping_patience=args.patience)],
    )
    before = trainer.evaluate()
    started = time.time()
    result = trainer.train()
    final_model = args.output / "final-model"
    trainer.save_model(str(final_model))
    processor.save_pretrained(str(final_model))
    summary = {
        "train_seconds": round(time.time() - started, 1), "steps": result.global_step,
        "best_val_per": trainer.state.best_metric, "best_checkpoint": trainer.state.best_model_checkpoint,
        "val_before": before, "clips": {split: len(d) for split, d in datasets.items()},
        "args": {k: str(v) for k, v in vars(args).items()},
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }
    with open(args.output / "train_summary.json", "w", encoding="utf-8") as summary_file:
        json.dump(summary, summary_file, indent=1)
    print(json.dumps(summary, indent=1))
    print(f"Model saved to {final_model}")


if __name__ == "__main__":
    main()
