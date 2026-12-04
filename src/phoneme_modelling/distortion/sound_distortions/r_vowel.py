import numpy as np

from phoneme_modelling.distortion.sound_distorter import SoundDistorter
from phoneme_modelling.distortion.sound_distortion_recipes import vowel_like
from phoneme_modelling.util.acoustics.clip import Clip


class RVowelDistorter(SoundDistorter):
    """vowel-like r (derhotacized): moves F1 to F3 toward a neutral vowel, so the r loses its r colour and sounds like "uh"."""

    FROM_PHONEME = "r"
    TO_PHONEME = "r"
    PAIR_NAME = "sound_distortions/r_vowel"
    MISTAKE = 'vowel-like r: r (as in red) that sounds like a vowel ("uh"), with no r colour'
    COMPARE_WITH = None
    ENDPOINT_ERROR = "r_distortion"

    @staticmethod
    def get_name() -> str:
        return "r_vowel"

    def _apply(
        self,
        clip: Clip,
        measures: dict[str, object],
        alpha: float,
        voice_f0: float,
        rng: np.random.Generator,
    ) -> np.ndarray:
        return vowel_like(clip, alpha, self.parameters)


class RVowelMatchedDistorter(RVowelDistorter):
    """Same distortion, with length, pitch and level taken from a correct clip so they can't give the label away."""

    MATCH_NUISANCE = True

    @staticmethod
    def get_name() -> str:
        return "r_vowel_matched"
