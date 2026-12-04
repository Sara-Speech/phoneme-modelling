import numpy as np

from phoneme_modelling.distortion.sound_distorter import SoundDistorter
from phoneme_modelling.distortion.sound_distortion_recipes import whistle
from phoneme_modelling.util.acoustics.clip import Clip


class SWhistleDistorter(SoundDistorter):
    """whistled s: adds a narrow resonance and a tone at the hiss's own peak."""

    FROM_PHONEME = "s"
    TO_PHONEME = "s"
    PAIR_NAME = "sound_distortions/s_whistle"
    MISTAKE = "whistled s (as in sip)"
    COMPARE_WITH = None
    ENDPOINT_ERROR = "other_substitution"

    @staticmethod
    def get_name() -> str:
        return "s_whistle"

    def _apply(
        self,
        clip: Clip,
        measures: dict[str, object],
        alpha: float,
        voice_f0: float,
        rng: np.random.Generator,
    ) -> np.ndarray:
        return whistle(clip, alpha, self.parameters, rng)


class SWhistleMatchedDistorter(SWhistleDistorter):
    """Same distortion, with length, pitch and level taken from a correct clip so they can't give the label away."""

    MATCH_NUISANCE = True

    @staticmethod
    def get_name() -> str:
        return "s_whistle_matched"
