"""Baseline without fine-tuning: embeddings from a frozen speech encoder, then logistic regression for
(a) which of the 23 sounds the clip was meant to be, and (b) correct vs. distorted. Needs a GPU to embed in good time.

    uv run --group training python -m phoneme_modelling.training.frozen_probe \
        data/splits/splits_random.csv data microsoft/wavlm-base-plus [--exclude-for-error google_tts]

Mean-pooled embeddings of every layer are cached once per clip list, then about 6 layers are probed. Generators given
to --exclude-for-error are left out of the error task's training (the sound task always uses all) and still scored,
to see whether error detection transfers to an unseen generator. PREP=canon in the environment uses canonical clips.
Writes predictions.csv: file_name, split, model, task, pred_label, pred_score, model_name.
"""
import argparse
import hashlib
import os
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from transformers import AutoFeatureExtractor, AutoModel

from phoneme_modelling.training.audio_prep import load_prepared

SAMPLE_RATE = 16000


def embed(split: pd.DataFrame, audio_base_dir: Path, encoder_name: str, prep: str) -> np.ndarray:
    """Array of shape [clips, layers, dim], cached on disk and keyed on the clip list."""
    key = hashlib.md5("\n".join(split.file_path).encode()).hexdigest()[:8]
    cache = Path(f"emb_{encoder_name.split('/')[-1]}_{prep}_v2_{key}.npy")
    if cache.exists():
        return np.load(cache)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device, flush=True)
    extractor = AutoFeatureExtractor.from_pretrained(encoder_name)
    encoder = AutoModel.from_pretrained(encoder_name).to(device).eval()
    embeddings = []
    for i, path in enumerate(split.file_path):
        if i % 200 == 0:
            print(f"embedding {i}/{len(split)}", flush=True)
        audio, sample_rate = load_prepared(audio_base_dir / path, prep)
        if sample_rate != SAMPLE_RATE:
            audio = librosa.resample(audio, orig_sr=sample_rate, target_sr=SAMPLE_RATE)
        inputs = extractor(audio, sampling_rate=SAMPLE_RATE, return_tensors="pt").to(device)
        with torch.no_grad():
            hidden_states = encoder(**inputs, output_hidden_states=True).hidden_states
        embeddings.append(torch.stack([h.mean(1)[0] for h in hidden_states]).cpu().numpy())
    np.save(cache, np.stack(embeddings))
    return np.load(cache)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("splits", type=Path)
    parser.add_argument("audio_base_dir", type=Path)
    parser.add_argument("encoder", help="Hugging Face encoder, e.g. microsoft/wavlm-base-plus")
    parser.add_argument("--exclude-for-error", default="", help="comma list of generators")
    args = parser.parse_args()
    excluded = [g for g in args.exclude_for_error.split(",") if g]
    prep = os.environ.get("PREP", "trim")
    split = pd.read_csv(args.splits)
    if "fold" in split.columns:
        raise SystemExit("use a split without folds (splits_random.csv or splits_voice.csv)")
    tag = args.encoder.split("/")[-1]
    labels = {"sound": split.target_phoneme_text, "error": split.is_error}
    X = embed(split, args.audio_base_dir, args.encoder, prep)
    is_train, is_val, is_test = [(split.split == s).values for s in ("train", "val", "test")]
    outputs = []
    n_layers = X.shape[1]
    for layer in range(0, n_layers, max(1, n_layers // 6)):
        Z = X[:, layer]
        Z = (Z - Z.mean(0)) / (Z.std(0) + 1e-6)
        for task, y in labels.items():
            fit = is_train & ~split.model.isin(excluded).values if task == "error" else is_train
            classifier = LogisticRegression(max_iter=2000, C=0.1, class_weight="balanced" if task == "error" else None)
            classifier.fit(Z[fit], y[fit])
            predicted, probabilities = classifier.predict(Z), classifier.predict_proba(Z)
            line = (f"acc={accuracy_score(y[is_test], predicted[is_test]):.3f} "
                    f"f1={f1_score(y[is_test], predicted[is_test], average='macro'):.3f}")
            if task == "error":
                line += f" auc={roc_auc_score(y[is_test], probabilities[is_test, 1]):.3f}"
            print(f"layer {layer:2d} {task:5s} val_acc={accuracy_score(y[is_val], predicted[is_val]):.3f} test {line}")
            if task == "error":
                for generator in sorted(split.model.unique()):
                    mask = is_test & (split.model == generator).values
                    if y[mask].nunique() == 2:
                        note = " (excluded from training)" if generator in excluded else ""
                        print(f"         error AUC on {generator:11s}{note:26s} "
                              f"{roc_auc_score(y[mask], probabilities[mask, 1]):.3f}  n={int(mask.sum())}")
            outputs.append(pd.DataFrame({
                "file_name": split.file_name, "split": split.split, "model": split.model, "task": task, "pred_label": predicted,
                "pred_score": probabilities[:, 1] if task == "error" else probabilities.max(1),
                "model_name": f"{tag}_L{layer}_logreg"}))
    pd.concat(outputs).to_csv("predictions.csv", index=False)


if __name__ == "__main__":
    main()
