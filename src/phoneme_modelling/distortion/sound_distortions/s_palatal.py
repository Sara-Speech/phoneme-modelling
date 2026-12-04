import numpy as np

from phoneme_modelling.distortion.sound_distorter import SoundDistorter
from phoneme_modelling.distortion.sound_distortion_recipes import palatalize
from phoneme_modelling.util.acoustics.clip import Clip


class SPalatalDistorter(SoundDistorter):
    """palatal lisp on s: the sh-to-s hiss shape run backwards, so the s moves toward sh."""

    FROM_PHONEME = "s"
    TO_PHONEME = "s"
    PAIR_NAME = "sound_distortions/s_palatal"
    MISTAKE = "palatal lisp on s (as in sip): s drifting toward sh (as in shoe)"
    COMPARE_WITH = "sh"
    ENDPOINT_ERROR = "other_substitution"

    @staticmethod
    def get_name() -> str:
        return "s_palatal"

    def _apply(
        self,
        clip: Clip,
        measures: dict[str, object],
        alpha: float,
        voice_f0: float,
        rng: np.random.Generator,
    ) -> np.ndarray:
        return palatalize(clip, alpha, self.parameters)


class SPalatalMatchedDistorter(SPalatalDistorter):
    """Same distortion, with length, pitch and level taken from a correct clip so they can't give the label away."""

    MATCH_NUISANCE = True

    @staticmethod
    def get_name() -> str:
        return "s_palatal_matched"
