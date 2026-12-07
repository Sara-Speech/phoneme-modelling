"""Every sound-level distorter (lisps, whistles, nasal s, vowel-like r), plain and matched.

Kept apart from ``pair_registry.PAIR_DISTORTERS``: these keep the sound and distort it rather than moving it toward
another sound, and the pipeline's pair list stays as it is. Their settings files are in
``config/distortion/sound_distortions/``.
"""

from phoneme_modelling.distortion.sound_distorter import SoundDistorter
from phoneme_modelling.distortion.sound_distortions.ch_lateral import (
    ChLateralDistorter,
    ChLateralMatchedDistorter,
)
from phoneme_modelling.distortion.sound_distortions.j_lateral import (
    JLateralDistorter,
    JLateralMatchedDistorter,
)
from phoneme_modelling.distortion.sound_distortions.r_vowel import (
    RVowelDistorter,
    RVowelMatchedDistorter,
)
from phoneme_modelling.distortion.sound_distortions.s_lateral import (
    SLateralDistorter,
    SLateralMatchedDistorter,
)
from phoneme_modelling.distortion.sound_distortions.s_nasal import (
    SNasalDistorter,
    SNasalMatchedDistorter,
)
from phoneme_modelling.distortion.sound_distortions.s_palatal import (
    SPalatalDistorter,
    SPalatalMatchedDistorter,
)
from phoneme_modelling.distortion.sound_distortions.s_whistle import (
    SWhistleDistorter,
    SWhistleMatchedDistorter,
)
from phoneme_modelling.distortion.sound_distortions.sh_lateral import (
    ShLateralDistorter,
    ShLateralMatchedDistorter,
)
from phoneme_modelling.distortion.sound_distortions.z_lateral import (
    ZLateralDistorter,
    ZLateralMatchedDistorter,
)
from phoneme_modelling.distortion.sound_distortions.z_whistle import (
    ZWhistleDistorter,
    ZWhistleMatchedDistorter,
)

SOUND_DISTORTERS: list[type[SoundDistorter]] = [
    RVowelDistorter,
    RVowelMatchedDistorter,
    SLateralDistorter,
    SLateralMatchedDistorter,
    ZLateralDistorter,
    ZLateralMatchedDistorter,
    ShLateralDistorter,
    ShLateralMatchedDistorter,
    ChLateralDistorter,
    ChLateralMatchedDistorter,
    JLateralDistorter,
    JLateralMatchedDistorter,
    SPalatalDistorter,
    SPalatalMatchedDistorter,
    SWhistleDistorter,
    SWhistleMatchedDistorter,
    ZWhistleDistorter,
    ZWhistleMatchedDistorter,
    SNasalDistorter,
    SNasalMatchedDistorter,
]
