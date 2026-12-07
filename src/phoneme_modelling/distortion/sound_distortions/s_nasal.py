import numpy as np

from phoneme_modelling.distortion.sound_distorter import SoundDistorter
from phoneme_modelling.distortion.sound_distortion_recipes import nasalize
from phoneme_modelling.util.acoustics.clip import Clip


class SNasalDistorter(SoundDistorter):
    """nasal s (nasal emission): weakens the hiss and adds low, snorting noise, as when air goes out through the nose."""

    FROM_PHONEME = "s"
    TO_PHONEME = "s"
    PAIR_NAME = "sound_distortions/s_nasal"
    MISTAKE = "nasal s (as in sip): air out through the nose, snorty"
    COMPARE_WITH = None
    ENDPOINT_ERROR = "other_substitution"

    @staticmethod
    def get_name() -> str:
        return "s_nasal"

    def _apply(
        self,
        clip: Clip,
        measures: dict[str, object],
        alpha: float,
        voice_f0: float,
        rng: np.random.Generator,
    ) -> np.ndarray:
        return nasalize(clip, alpha, self.parameters, rng)


class SNasalMatchedDistorter(SNasalDistorter):
    """Same distortion, with length, pitch and level taken from a correct clip so they can't give the label away."""

    MATCH_NUISANCE = True

    @staticmethod
    def get_name() -> str:
        return "s_nasal_matched"
