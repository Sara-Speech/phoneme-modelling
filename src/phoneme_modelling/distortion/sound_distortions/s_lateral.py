import numpy as np

from phoneme_modelling.distortion.sound_distorter import SoundDistorter
from phoneme_modelling.distortion.sound_distortion_recipes import lateralize
from phoneme_modelling.util.acoustics.clip import Clip


class SLateralDistorter(SoundDistorter):
    """lateral lisp on s: flattens and lowers the hiss and adds a wet flutter, as when air escapes over the sides of the tongue."""

    FROM_PHONEME = "s"
    TO_PHONEME = "s"
    PAIR_NAME = "sound_distortions/s_lateral"
    MISTAKE = 'lateral lisp on s (as in sip): "slushy" s, air over the sides of the tongue'
    COMPARE_WITH = None
    ENDPOINT_ERROR = "other_substitution"

    @staticmethod
    def get_name() -> str:
        return "s_lateral"

    def _apply(
        self,
        clip: Clip,
        measures: dict[str, object],
        alpha: float,
        voice_f0: float,
        rng: np.random.Generator,
    ) -> np.ndarray:
        return lateralize(clip, alpha, self.parameters, rng)


class SLateralMatchedDistorter(SLateralDistorter):
    """Same distortion, with length, pitch and level taken from a correct clip so they can't give the label away."""

    MATCH_NUISANCE = True

    @staticmethod
    def get_name() -> str:
        return "s_lateral_matched"
