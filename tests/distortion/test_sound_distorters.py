import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from conftest import RATE, seconds

from phoneme_modelling.distortion.pair_distorter import INTENSITIES, PARAMETERS_FOLDER
from phoneme_modelling.distortion.pair_registry import PAIR_DISTORTERS
from phoneme_modelling.distortion.sound_distorter import SoundDistorter
from phoneme_modelling.distortion.sound_distortion_recipes import whole_sound
from phoneme_modelling.distortion.sound_distortion_registry import SOUND_DISTORTERS
from phoneme_modelling.phonemes import TEXT_TO_IPA
from phoneme_modelling.util.acoustics import landmarks
from phoneme_modelling.util.acoustics.clip import Clip, Segment
from phoneme_modelling.util.acoustics.delivery import speech_extent

PLAIN = [cls for cls in SOUND_DISTORTERS if not cls.MATCH_NUISANCE]
ENDPOINT_ERRORS = {"r_distortion", "other_substitution"}


def run(cls: type[SoundDistorter], source: Path, intensity: float, target: Path) -> tuple[bool, str | None, str | None]:
    return cls().distort(source, cls.FROM_PHONEME, TEXT_TO_IPA[cls.FROM_PHONEME], intensity, target)


def speech(path: Path) -> np.ndarray:
    samples, _ = sf.read(path)
    start, end = speech_extent(samples, RATE)
    return samples[start:end]


def band_db(samples: np.ndarray, low: float, high: float) -> float:
    freqs, power = landmarks.power_spectrum(samples, RATE)
    band = power[(freqs >= low) & (freqs < high)].sum()
    return float(10 * np.log10(band / power[freqs >= 250].sum()))


def test_every_distortion_has_a_plain_and_a_matched_distorter_and_a_settings_file() -> None:
    names = [cls.get_name() for cls in SOUND_DISTORTERS]
    assert len(names) == len(set(names)) == 2 * len(PLAIN) == 20
    assert {f"{cls.get_name()}_matched" for cls in PLAIN} == set(names) - {cls.get_name() for cls in PLAIN}
    files = {path.stem for path in (PARAMETERS_FOLDER / "sound_distortions").glob("*.json")}
    assert files == {cls.get_name() for cls in PLAIN}


def test_kept_apart_from_the_pairs() -> None:
    assert not {cls.get_name() for cls in SOUND_DISTORTERS} & {cls.get_name() for cls in PAIR_DISTORTERS}


@pytest.mark.parametrize("cls", PLAIN, ids=lambda cls: cls.get_name())
def test_describes_itself_and_keeps_the_sound(cls: type[SoundDistorter]) -> None:
    assert cls.FROM_PHONEME == cls.TO_PHONEME
    assert cls.ENDPOINT_ERROR in ENDPOINT_ERRORS
    assert cls.MISTAKE
    settings = json.loads((PARAMETERS_FOLDER / f"{cls.PAIR_NAME}.json").read_text(encoding="utf-8"))
    assert settings["pair_name"] == cls.get_name()
    assert settings["correct_clips"]
    calibrated = cls().parameters.intensity_alpha
    assert set(calibrated) == set(INTENSITIES)
    assert 0 < calibrated[0.3] < calibrated[0.6] < calibrated[1.0]


@pytest.mark.parametrize("cls", SOUND_DISTORTERS, ids=lambda cls: cls.get_name())
@pytest.mark.parametrize("intensity", INTENSITIES)
def test_makes_a_standard_clip_labelled_as_the_sound(
    cls: type[SoundDistorter], intensity: float, sound_files: dict[str, Path], tmp_path: Path
) -> None:
    target = tmp_path / "out.wav"
    generated, ipa, other_ipa = run(cls, sound_files[cls.FROM_PHONEME], intensity, target)
    samples, rate = sf.read(target)
    assert generated
    assert rate == RATE
    assert len(samples) >= seconds(2.5)
    assert np.isfinite(samples).all()
    assert ipa == other_ipa == TEXT_TO_IPA[cls.FROM_PHONEME]


@pytest.mark.parametrize("cls", PLAIN, ids=lambda cls: cls.get_name())
def test_stronger_edits_differ_more_from_the_correct_sound(
    cls: type[SoundDistorter], sound_files: dict[str, Path], tmp_path: Path
) -> None:
    def spectrum(path: Path) -> np.ndarray:
        freqs, power = landmarks.power_spectrum(speech(path), RATE)
        keep = (freqs >= 250) & (freqs < 7500)
        return 10 * np.log10(power[keep] / power[keep].sum() + 1e-20)

    source = sound_files[cls.FROM_PHONEME]
    distances = []
    for intensity in INTENSITIES:
        target = tmp_path / f"{intensity}.wav"
        assert run(cls, source, intensity, target)[0]
        reference = tmp_path / "reference.wav"
        sf.write(reference, sf.read(source)[0], RATE)
        distances.append(float(np.mean(np.abs(spectrum(target) - spectrum(reference)))))
    assert distances[0] < distances[2]


def test_whole_sound_covers_a_held_hiss_that_the_segment_cuts_short() -> None:
    samples = np.concatenate([np.zeros(seconds(0.2)), 0.3 * np.ones(seconds(1.0)), np.zeros(seconds(0.2))])
    samples += 1e-4 * np.random.default_rng(0).standard_normal(len(samples))
    clip = Clip(samples, RATE, [Segment("s", 0.5, 0.7)])
    start, end = whole_sound(clip).speech_bounds()
    assert start <= seconds(0.21) and end >= seconds(1.19)


def test_lateral_lisp_moves_the_hiss_down(sound_files: dict[str, Path], tmp_path: Path) -> None:
    by_name = {cls.get_name(): cls for cls in PLAIN}
    target = tmp_path / "lateral.wav"
    assert run(by_name["s_lateral"], sound_files["s"], 1.0, target)[0]
    before, after = speech(sound_files["s"]), speech(target)
    assert band_db(after, 1500, 4000) > band_db(before, 1500, 4000) + 3


def test_nasal_s_adds_low_noise(sound_files: dict[str, Path], tmp_path: Path) -> None:
    by_name = {cls.get_name(): cls for cls in PLAIN}
    target = tmp_path / "nasal.wav"
    assert run(by_name["s_nasal"], sound_files["s"], 1.0, target)[0]
    assert band_db(speech(target), 250, 2000) > band_db(speech(sound_files["s"]), 250, 2000) + 6
