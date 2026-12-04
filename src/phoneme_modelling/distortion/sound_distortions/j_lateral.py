import numpy as np

from phoneme_modelling.distortion.sound_distorter import SoundDistorter
from phoneme_modelling.distortion.sound_distortion_recipes import lateralize
from phoneme_modelling.util.acoustics.clip import Clip


class JLateralDistorter(SoundDistorter):
    """lateral lisp on j: flattens and lowers the hiss after the release and adds a wet flutter; the buzz is kept."""

    FROM_PHONEME = "j"
    TO_PHONEME = "j"
    PAIR_NAME = "sound_distortions/j_lateral"
    MISTAKE = 'lateral lisp on j (as in jam): "slushy" j'
    COMPARE_WITH = None
    ENDPOINT_ERROR = "other_substitution"

    @staticmethod
    def get_name() -> str:
        return "j_lateral"

    def _apply(
        self,
        clip: Clip,
        measures: dict[str, object],
        alpha: float,
        voice_f0: float,
        rng: np.random.Generator,
    ) -> np.ndarray:
        return lateralize(clip, alpha, self.parameters, rng)


class JLateralMatchedDistorter(JLateralDistorter):
    """Same distortion, with length, pitch and level taken from a correct clip so they can't give the label away."""

    MATCH_NUISANCE = True

    @staticmethod
    def get_name() -> str:
        return "j_lateral_matched"
