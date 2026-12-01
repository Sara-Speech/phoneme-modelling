from pathlib import Path

import numpy as np
import soundfile as sf

from phoneme_modelling.training.audio_prep import (
    load_clip,
    load_clip_canon,
    load_prepared,
)

SAMPLE_RATE = 16000


def write_padded_tone(path: Path, seconds: float, padding: float = 1.0, amplitude: float = 0.05) -> Path:
    t = np.arange(int(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    silence = np.zeros(int(padding * SAMPLE_RATE))
    sf.write(path, np.concatenate([silence, amplitude * np.sin(2 * np.pi * 220 * t), silence]), SAMPLE_RATE)
    return path


def rms_dbfs(audio: np.ndarray) -> float:
    return 20 * np.log10(np.sqrt((audio**2).mean()))


def test_trim_removes_padding_and_sets_the_level(tmp_path: Path) -> None:
    audio, sample_rate = load_clip(write_padded_tone(tmp_path / "tone.wav", 0.3))
    assert abs(len(audio) / sample_rate - 0.3) < 0.03
    assert abs(rms_dbfs(audio) - -23.0) < 0.5


def test_a_very_short_sound_keeps_a_minimum_window(tmp_path: Path) -> None:
    audio, sample_rate = load_clip(write_padded_tone(tmp_path / "click.wav", 0.02))
    assert abs(len(audio) / sample_rate - 0.15) < 0.01


def test_canon_crops_long_clips_and_fades_both_ends(tmp_path: Path) -> None:
    audio, sample_rate = load_clip_canon(write_padded_tone(tmp_path / "long.wav", 1.0))
    assert len(audio) == int(0.6 * sample_rate)
    assert audio[0] == 0 and audio[-1] == 0


def test_raw_leaves_the_clip_alone(tmp_path: Path) -> None:
    audio, sample_rate = load_prepared(write_padded_tone(tmp_path / "raw.wav", 0.3), "raw")
    assert len(audio) == int(2.3 * sample_rate)
