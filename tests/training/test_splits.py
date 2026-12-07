from pathlib import Path

import pandas as pd
import pytest

from phoneme_modelling.training.splits import check_no_leak, write_splits

VOICES = {"gemini": ["aoede", "kore", "puck", "leda"], "openai": ["alloy", "ash", "echo", "sage"],
          "google_tts": ["neural2a", "neural2c", "neural2d", "neural2e"]}
SOUNDS = {"r": "ɹ", "s": "s", "p": "p"}


@pytest.fixture
def metadata(tmp_path: Path) -> Path:
    """A clean clip and two distortions for every generator, voice and sound, plus one row marked for removal."""
    rows = []
    for model, voices in VOICES.items():
        for voice in voices:
            for sound, ipa in SOUNDS.items():
                for intensity in (0.0, 0.6, 1.0):
                    rows.append(dict(file_name=f"{len(rows):04d}_{sound}_{voice}.wav",
                                     file_path=f"phonemes/{len(rows):04d}.wav", model=model, voice=voice,
                                     target_phoneme_text=sound, actual_phoneme_text=sound, actual_phoneme_ipa=ipa,
                                     distortion_intensity=intensity, **{"Remove?": None}))
    rows[0]["Remove?"] = "Y"
    path = tmp_path / "phonemes_metadata.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def test_every_scheme_keeps_a_clip_with_its_distortions(metadata: Path, tmp_path: Path) -> None:
    schemes = write_splits(metadata, tmp_path / "splits")
    assert sorted(p.name for p in (tmp_path / "splits").iterdir()) == [
        "splits_loo_generator.csv", "splits_loo_voice.csv", "splits_random.csv", "splits_voice.csv", "test_voice.csv"]
    for split in schemes.values():
        check_no_leak(split)
        assert "0000_r_aoede.wav" not in set(split.file_name)  # Remove? = Y


def test_voice_split_holds_out_whole_voices(metadata: Path, tmp_path: Path) -> None:
    split = write_splits(metadata, tmp_path)["voice"]
    assert split.groupby("voice").split.nunique().max() == 1
    for _, rows in split.groupby("model"):
        assert set(rows.split) == {"train", "val", "test"}


def test_leave_one_voice_out_has_one_fold_per_voice(metadata: Path, tmp_path: Path) -> None:
    split = write_splits(metadata, tmp_path)["loo_voice"]
    assert set(split.fold) == {v for voices in VOICES.values() for v in voices}
    for fold, rows in split.groupby("fold"):
        assert set(rows[rows.split == "test"].voice) == {fold}


def test_check_no_leak_catches_a_split_group() -> None:
    split = pd.DataFrame({"group": ["gemini|kore|r", "gemini|kore|r"], "split": ["train", "test"]})
    with pytest.raises(ValueError):
        check_no_leak(split)
