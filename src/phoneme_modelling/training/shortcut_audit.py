"""Can a model tell correct from distorted clips without listening to the sound? Fits a classifier on features that
say nothing about the phoneme (length, where the sound sits in the clip, noise floor, loudness) and reports the
held-out AUC. About 0.5 means no shortcut; well above 0.5 means the clips give the answer away.

    uv run --group training python -m phoneme_modelling.training.shortcut_audit data/splits/splits_random.csv data trim

The last argument is the audio cleanup to audit (raw, trim or canon, see audio_prep.py): audit what the model will see.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score

from phoneme_modelling.training.audio_prep import PREPS, load_prepared

FEATURE_GROUPS = {
    "duration": ["dur"],
    "position": ["onset", "offset", "centre", "active"],
    "noise": ["noise_floor", "head_db", "tail_db"],
    "loudness": ["peak", "rms"],
}


def clip_features(path: Path | str, prep: str) -> dict[str, float]:
    audio, sample_rate = load_prepared(path, prep)
    db = 20 * np.log10(np.abs(audio) + 1e-9)
    active = np.where(db > db.max() - 40)[0]
    start, end = (active[0], active[-1]) if len(active) else (0, len(audio) - 1)
    floor = np.percentile(db, 10)
    return {"dur": len(audio) / sample_rate, "onset": start / sample_rate, "offset": end / sample_rate,
                "centre": ((start + end) / 2) / len(audio), "active": (end - start) / sample_rate, "peak": db.max(),
                "noise_floor": floor, "rms": 20 * np.log10(np.sqrt((audio**2).mean()) + 1e-9),
                "head_db": db[:max(1, start)].mean(), "tail_db": db[end:].mean() if end < len(audio) - 1 else floor}


def held_out_auc(train: pd.DataFrame, test: pd.DataFrame, columns: list[str], target: str = "y") -> float:
    classifier = GradientBoostingClassifier().fit(train[columns], train[target])
    return roc_auc_score(test[target], classifier.predict_proba(test[columns])[:, 1])


def main(splits_path: str, audio_base_dir: str, prep: str = "raw") -> None:
    if prep not in PREPS:
        sys.exit(f"prep must be one of {PREPS}")
    split = pd.read_csv(splits_path)
    if "fold" in split.columns:
        sys.exit("use a split without folds (splits_random.csv or splits_voice.csv)")
    features = pd.DataFrame([clip_features(Path(audio_base_dir) / p, prep) for p in split.file_path])
    columns = list(features.columns)
    features["y"], features["split"], features["model"] = split.is_error.values, split.split.values, split.model.values
    train, test = features[features.split == "train"], features[features.split == "test"]

    print(f"held-out AUC per feature group, prep={prep} (0.5 = no shortcut):")
    for name, group_columns in {**FEATURE_GROUPS, "ALL non-phonetic": columns}.items():
        print(f"  {name:18s} {held_out_auc(train, test, group_columns):.3f}")

    # a shortcut that differs by generator points at how that generator's clips were processed, not at the speech
    print("\nALL non-phonetic AUC by generator:")
    for generator, rows in features.groupby("model"):
        train, test = rows[rows.split == "train"], rows[rows.split == "test"]
        if train.y.nunique() < 2 or test.y.nunique() < 2:
            print(f"  {generator:12s} n/a (one class)")
            continue
        print(f"  {generator:12s} n={len(rows):5d} clean={int((rows.y == 0).sum()):4d} "
              f"AUC={held_out_auc(train, test, columns):.3f}")

    # control: among distorted clips only, can the same features tell strength 1.0 from weaker ones?
    distorted = features[split.is_error.values == 1].copy()
    distorted["strong"] = (split.distortion_intensity.values[split.is_error.values == 1] >= 0.99).astype(int)
    train, test = distorted[distorted.split == "train"], distorted[distorted.split == "test"]
    if train.strong.nunique() == 2 and test.strong.nunique() == 2:
        print(f"\ncontrol: strength 1.0 vs weaker, distorted clips only, "
              f"AUC={held_out_auc(train, test, columns, 'strong'):.3f}")
        print("  (high here means the features follow a real acoustic change, so part of a high AUC above may be"
              " real signal)")


if __name__ == "__main__":
    if len(sys.argv) not in (3, 4):
        sys.exit("usage: python -m phoneme_modelling.training.shortcut_audit SPLITS_CSV AUDIO_BASE_DIR [raw|trim|canon]")
    main(*sys.argv[1:])
