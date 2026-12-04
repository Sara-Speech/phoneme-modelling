import numpy as np

from phoneme_modelling.distortion.sound_distorter import SoundDistorter
from phoneme_modelling.distortion.sound_distortion_recipes import whistle
from phoneme_modelling.util.acoustics.clip import Clip


class ZWhistleDistorter(SoundDistorter):
    """whistled z: adds a narrow resonance and a tone at the hiss's own peak; the buzz is kept."""

    FROM_PHONEME = "z"
    TO_PHONEME = "z"
    PAIR_NAME = "sound_distortions/z_whistle"
    MISTAKE = "whistled z (as in zip)"
    COMPARE_WITH = None
    ENDPOINT_ERROR = "other_substitution"

    @staticmethod
    def get_name() -> str:
        return "z_whistle"

    def _apply(
        self,
        clip: Clip,
        measures: dict[str, object],
        alpha: float,
        voice_f0: float,
        rng: np.random.Generator,
    ) -> np.ndarray:
        return whistle(clip, alpha, self.parameters, rng)


class ZWhistleMatchedDistorter(ZWhistleDistorter):
    """Same distortion, with length, pitch and level taken from a correct clip so they can't give the label away."""

    MATCH_NUISANCE = True

    @staticmethod
    def get_name() -> str:
        return "z_whistle_matched"
