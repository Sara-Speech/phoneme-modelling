import numpy as np

from phoneme_modelling.distortion.sound_distorter import SoundDistorter
from phoneme_modelling.distortion.sound_distortion_recipes import lateralize
from phoneme_modelling.util.acoustics.clip import Clip


class ShLateralDistorter(SoundDistorter):
    """lateral lisp on sh: flattens and lowers the hiss and adds a wet flutter."""

    FROM_PHONEME = "sh"
    TO_PHONEME = "sh"
    PAIR_NAME = "sound_distortions/sh_lateral"
    MISTAKE = 'lateral lisp on sh (as in shoe): "slushy" sh'
    COMPARE_WITH = None
    ENDPOINT_ERROR = "other_substitution"

    @staticmethod
    def get_name() -> str:
        return "sh_lateral"

    def _apply(
        self,
        clip: Clip,
        measures: dict[str, object],
        alpha: float,
        voice_f0: float,
        rng: np.random.Generator,
    ) -> np.ndarray:
        return lateralize(clip, alpha, self.parameters, rng)


class ShLateralMatchedDistorter(ShLateralDistorter):
    """Same distortion, with length, pitch and level taken from a correct clip so they can't give the label away."""

    MATCH_NUISANCE = True

    @staticmethod
    def get_name() -> str:
        return "sh_lateral_matched"
