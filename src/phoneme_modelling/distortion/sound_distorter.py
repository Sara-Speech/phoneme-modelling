from phoneme_modelling.distortion.pair_distorter import PairDistorter


class SoundDistorter(PairDistorter):
    """A distortion that keeps the sound but makes it wrong (a lisp, a whistle, a vowel-like r) instead of moving it
    toward another sound, so FROM_PHONEME and TO_PHONEME are the same and the clip is labelled as that sound, like the
    distorted r. Which distortion it is lives in the file name (the distorter's name), as for ``r_distortion``.

    MISTAKE describes it in plain words, COMPARE_WITH names a real sound it moves toward (None when there is none), and
    ENDPOINT_ERROR is the phoneme-endpoint error type it is meant to train.
    """

    MISTAKE: str
    COMPARE_WITH: str | None = None
    ENDPOINT_ERROR: str
