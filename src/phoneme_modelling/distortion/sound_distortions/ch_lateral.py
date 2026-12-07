import numpy as np

from phoneme_modelling.distortion.sound_distorter import SoundDistorter
from phoneme_modelling.distortion.sound_distortion_recipes import lateralize
from phoneme_modelling.util.acoustics.clip import Clip


class ChLateralDistorter(SoundDistorter):
    """lateral lisp on ch: flattens and lowers the hiss after the release and adds a wet flutter."""

    FROM_PHONEME = "ch"
    TO_PHONEME = "ch"
    PAIR_NAME = "sound_distortions/ch_lateral"
    MISTAKE = 'lateral lisp on ch (as in chip): "slushy" ch'
    COMPARE_WITH = None
    ENDPOINT_ERROR = "other_substitution"

    @staticmethod
    def get_name() -> str:
        return "ch_lateral"

    def _apply(
        self,
        clip: Clip,
        measures: dict[str, object],
        alpha: float,
        voice_f0: float,
        rng: np.random.Generator,
    ) -> np.ndarray:
        return lateralize(clip, alpha, self.parameters, rng)


class ChLateralMatchedDistorter(ChLateralDistorter):
    """Same distortion, with length, pitch and level taken from a correct clip so they can't give the label away."""

    MATCH_NUISANCE = True

    @staticmethod
    def get_name() -> str:
        return "ch_lateral_matched"
