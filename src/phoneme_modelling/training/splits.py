"""Train / val / test splits that keep a clean clip and all of its distortions on the same side.

    uv run python -m phoneme_modelling.training.splits data/phonemes_metadata.csv data/splits

Writes one CSV per scheme, with the metadata columns plus group, is_error and split (and fold for the leave-one-out
schemes, which hold out each value in turn):

    splits_voice.csv          whole voices held out: per generator about 18% of voices test, 11% val, at least 1 each.
                              No test voice is heard in training. This is the split the first fine-tuning runs used.
    splits_random.csv         group = generator|voice|sound, 70/15/15 per sound. A test voice can be in training with
                              other sounds.
    splits_loo_voice.csv      each voice in turn is the test set.
    splits_loo_generator.csv  each generator in turn is the test set (does the model transfer to an unseen TTS?).
    test_voice.csv            the test rows of splits_voice.csv in the metadata format, for make eval.

Rows marked Y in the Remove? column are left out.
"""
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from phoneme_modelling.util.loaders import load_audio_metadata

SPLITS = ("train", "val", "test")


def load_split_frame(metadata_path: Path) -> pd.DataFrame:
    frame = pd.DataFrame(load_audio_metadata(metadata_path))
    # distorted clips get their own running number, so the file name does not link them to their clean clip
    frame["group"] = frame.model + "|" + frame.voice.astype(str) + "|" + frame.target_phoneme_text.astype(str)
    frame["is_error"] = (frame.distortion_intensity.fillna(0).astype(float) > 0).astype(int)
    return frame


def assign_groups(groups, rng: np.random.RandomState, fractions=(0.7, 0.15, 0.15)) -> dict[str, str]:
    """Splits the groups of each sound separately, so every sound with at least 3 groups is in train, val and test."""
    by_sound: dict[str, list[str]] = {}
    for group in groups:
        by_sound.setdefault(group.split("|")[2], []).append(group)
    split_of = {}
    for sound in sorted(by_sound):
        shuffled = np.array(sorted(by_sound[sound]))
        rng.shuffle(shuffled)
        n = len(shuffled)
        a = max(1, round(fractions[0] * n))
        b = a + (max(1, round(fractions[1] * n)) if fractions[1] and n > 2 else 0)
        if fractions[2] == 0:
            b = n
        for group in shuffled[:a]:
            split_of[group] = "train"
        for group in shuffled[a:b]:
            split_of[group] = "val"
        for group in shuffled[b:]:
            split_of[group] = "test"
    return split_of


def voice_split(frame: pd.DataFrame, seed: int = 42, test_fraction: float = 0.18,
                val_fraction: float = 0.11) -> pd.DataFrame:
    rng = random.Random(seed)
    split_of = {}
    for _, rows in frame.groupby("model"):
        voices = sorted(rows.voice.astype(str).unique())
        rng.shuffle(voices)
        n_test = max(1, round(len(voices) * test_fraction))
        n_val = max(1, round(len(voices) * val_fraction))
        for i, voice in enumerate(voices):
            split_of[voice] = "test" if i < n_test else "val" if i < n_test + n_val else "train"
    out = frame.copy()
    out["split"] = out.voice.astype(str).map(split_of)
    return out


def random_split(frame: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    out = frame.copy()
    out["split"] = out.group.map(assign_groups(out.group.unique(), np.random.RandomState(seed)))
    return out


def leave_one_out(frame: pd.DataFrame, column: str, seed: int = 0) -> pd.DataFrame:
    """One fold per value of column: that value is the test set, and the rest is split 85/15 into train and val."""
    rng = np.random.RandomState(seed)
    folds = []
    for held_out in sorted(frame[column].astype(str).unique()):
        fold = frame.copy()
        is_test = fold[column].astype(str) == held_out
        split_of = assign_groups(fold[~is_test].group.unique(), rng, (0.85, 0.15, 0))
        fold["split"] = np.where(is_test, "test", fold.group.map(split_of).fillna("train"))
        fold["fold"] = held_out
        folds.append(fold)
    return pd.concat(folds, ignore_index=True)


def check_no_leak(split: pd.DataFrame) -> None:
    keys = ["fold", "group"] if "fold" in split.columns else ["group"]
    worst = split.groupby(keys).split.nunique().max()
    if worst != 1:
        raise ValueError(f"a group is in {worst} splits; a clean clip and its distortions must stay together")


def write_splits(metadata_path: Path, output_dir: Path) -> dict[str, pd.DataFrame]:
    output_dir.mkdir(parents=True, exist_ok=True)
    frame = load_split_frame(metadata_path)
    schemes = {
        "voice": voice_split(frame),
        "random": random_split(frame),
        "loo_voice": leave_one_out(frame, "voice"),
        "loo_generator": leave_one_out(frame, "model"),
    }
    for name, split in schemes.items():
        check_no_leak(split)
        split.to_csv(output_dir / f"splits_{name}.csv", index=False)
    # the voice split's test clips as a metadata file, so the evaluators can score only clips no model trained on
    test = schemes["voice"]
    test[test.split == "test"].drop(columns=["group", "is_error", "split"]).to_csv(output_dir / "test_voice.csv",
                                                                                   index=False)
    return schemes


def describe(split: pd.DataFrame) -> str:
    summary = split.groupby("split").agg(clips=("file_name", "size"), voices=("voice", "nunique"),
                                         share_distorted=("is_error", "mean"))
    missing = {s: sorted(set(split.target_phoneme_text) - set(split[split.split == s].target_phoneme_text))
               for s in SPLITS}
    return f"{summary.reindex(list(SPLITS)).round(3).to_string()}\nsounds missing from a split: {missing}"


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python -m phoneme_modelling.training.splits METADATA_CSV_OR_XLSX OUTPUT_DIR")
    written = write_splits(Path(sys.argv[1]), Path(sys.argv[2]))
    for scheme in ("voice", "random"):
        print(f"\n{scheme}:\n{describe(written[scheme])}")
    print(f"\nWrote {', '.join(f'splits_{name}.csv' for name in written)} and test_voice.csv to {sys.argv[2]}")
