"""Clip loaders that remove the cues a model could use instead of the sound itself: silence padding, loudness,
clip length and how the clip starts and ends.

    raw    the clip as it is, mono
    trim   cut to the active speech, then set the level to the same RMS for every clip
    canon  trim, crop to at most 0.6 s around the loudest point, the same fade in and out on every clip, same level
"""
from pathlib import Path
from typing import Literal

import numpy as np
import soundfile as sf

Prep = Literal["raw", "trim", "canon"]
PREPS: tuple[str, ...] = ("raw", "trim", "canon")


def load_raw(path: Path | str) -> tuple[np.ndarray, int]:
    audio, sample_rate = sf.read(str(path))
    if audio.ndim > 1:
        audio = audio.mean(1)
    return audio.astype(np.float32), sample_rate


def set_level(audio: np.ndarray, target_dbfs: float) -> np.ndarray:
    rms = np.sqrt((audio**2).mean()) + 1e-9
    return np.clip(audio * (10 ** (target_dbfs / 20) / rms), -1, 1).astype(np.float32)


def load_clip(path: Path | str, trim_db: float = 35.0, margin: float = 0.0, target_dbfs: float = -23.0,
              min_len: float = 0.15) -> tuple[np.ndarray, int]:
    """Trims to the part within trim_db of the loudest 20 ms, then normalises the level. A sound shorter than
    min_len seconds (a stop such as /p/) keeps a min_len window centred on it, instead of the whole padded clip."""
    audio, sample_rate = load_raw(path)
    # energy smoothed over 20 ms, so a single noisy sample does not count as speech
    window = max(1, int(0.02 * sample_rate))
    envelope = 20 * np.log10(np.sqrt(np.convolve(audio**2, np.ones(window) / window, "same")) + 1e-9)
    active = np.where(envelope > envelope.max() - trim_db)[0]
    if len(active):
        start = max(0, active[0] - int(margin * sample_rate))
        end = min(len(audio), active[-1] + int(margin * sample_rate))
        needed = int(min_len * sample_rate)
        if end - start < needed:
            centre = (start + end) // 2
            start = max(0, min(centre - needed // 2, len(audio) - needed))
            end = min(len(audio), start + needed)
        audio = audio[start:end]
    return set_level(audio, target_dbfs), sample_rate


def load_clip_canon(path: Path | str, max_len: float = 0.6, fade: float = 0.025, target_dbfs: float = -23.0,
                    trim_db: float = 35.0) -> tuple[np.ndarray, int]:
    """load_clip, then crop to at most max_len seconds centred on the loudest point and give every clip the same
    fades. Shorter clips keep their length, since padding them would add a cue of its own."""
    audio, sample_rate = load_clip(path, trim_db=trim_db, target_dbfs=target_dbfs)
    length, max_samples = len(audio), int(max_len * sample_rate)
    if length > max_samples:
        window = max(1, int(0.02 * sample_rate))
        centre = int(np.argmax(np.convolve(audio**2, np.ones(window) / window, "same")))
        start = min(max(0, centre - max_samples // 2), length - max_samples)
        audio = audio[start:start + max_samples]
    fade_samples = min(int(fade * sample_rate), len(audio) // 2)
    if fade_samples > 1:
        ramp = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, fade_samples))
        audio = audio.copy()
        audio[:fade_samples] *= ramp
        audio[-fade_samples:] *= ramp[::-1]
    return set_level(audio, target_dbfs), sample_rate


def load_prepared(path: Path | str, prep: Prep = "raw") -> tuple[np.ndarray, int]:
    if prep == "raw":
        return load_raw(path)
    if prep == "trim":
        return load_clip(path)
    if prep == "canon":
        return load_clip_canon(path)
    raise ValueError(f"prep must be one of {PREPS}, got {prep!r}")
