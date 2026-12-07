"""The edits of the sound-level distortions: the sound stays the same sound, but is made the way a speech-language
pathologist would call distorted (a lisp, a whistle, air through the nose, an r that sounds like a vowel).

Like ``recipes``, each function takes a segmented clip of the sound and ``alpha`` (0.3, 0.6 or 1: the share of the full
edit) and returns the edited samples. Every amount is ``alpha`` x a constant from the distortion's settings file
(``target_value``), written by ``scripts/export_sound_distortion_parameters.py`` in phoneme-endpoint, which notes where
each constant comes from.
"""

import librosa
import numpy as np
from scipy.ndimage import uniform_filter1d

from phoneme_modelling.distortion.recipes import _splice, _stft_gain, reshape_fricative
from phoneme_modelling.schema.pair_parameters import PairParameters
from phoneme_modelling.util.acoustics import dsp, landmarks
from phoneme_modelling.util.acoustics.clip import Clip, Segment

N_FFT = 512
ENVELOPE_MS = 20.0
DIFFUSE_FROM_HZ = (
    800.0,
    1200.0,
)  # fixed: below this the spectrum (voicing) is never smoothed
FLUTTER_FROM_HZ = 1000.0  # fixed: only the hiss above this flutters, so voicing stays steady
GAIN_GRID_STEP_HZ = 25.0


def _ramp(freqs: np.ndarray, low: float, high: float) -> np.ndarray:
    """0 below ``low``, 1 above ``high``, linear between."""
    return np.clip((freqs - low) / max(high - low, 1e-9), 0.0, 1.0)


def _band(freqs: np.ndarray, low: float, high: float, edge: float = 500.0) -> np.ndarray:
    """1 inside [low, high], falling to 0 over ``edge`` Hz on each side."""
    return np.minimum(_ramp(freqs, low - edge, low), 1.0 - _ramp(freqs, high, high + edge))


def whole_sound(clip: Clip) -> Clip:
    """The clip with one segment covering the whole sound: its segments joined with its active span.

    ``segment_sound``'s frication rule can keep only the loudest part of a held hiss (on Fenrir's s take 1, 0.26 to
    0.45 s of a hiss that runs from 0.01 to 1.79 s), and delivery keeps the whole active span, so an edit of the
    segment alone would leave most of the hiss as it was.
    """
    rate = clip.sample_rate
    start, end = clip.speech_bounds()
    active_start, active_end = landmarks.active_span(clip.samples, rate)
    start, end = min(start, active_start), max(end, active_end)
    return Clip(clip.samples, rate, [Segment(clip.segments[0].phone, start / rate, end / rate)])


def _span(clip: Clip) -> tuple[int, int, np.ndarray]:
    start, end = whole_sound(clip).speech_bounds()
    return start, end, clip.samples[start:end]


def _envelope(x: np.ndarray, rate: int) -> np.ndarray:
    """RMS envelope over ENVELOPE_MS."""
    width = max(1, dsp.to_samples(rate, ENVELOPE_MS))
    return np.sqrt(uniform_filter1d(x**2, size=width, mode="nearest"))


def _flutter(length: int, rate: int, rate_hz: float, rng: np.random.Generator) -> np.ndarray:
    """Slow random wobble in [-1, 1], about ``rate_hz`` fast (the wet, irregular quality of a lisp or a snort)."""
    noise = dsp.lowpass(rng.standard_normal(length), rate, rate_hz, order=2)
    return noise / (float(np.max(np.abs(noise))) + 1e-12)


def _gain_grid(rate: int) -> np.ndarray:
    return np.arange(0.0, rate / 2 + GAIN_GRID_STEP_HZ, GAIN_GRID_STEP_HZ)


def lateralize(clip: Clip, alpha: float, parameters: PairParameters, rng: np.random.Generator) -> np.ndarray:
    """Lateral lisp: flatten the hiss peak, move its energy down into a lower band, add an irregular flutter, and make
    it a little weaker. Voicing below 1 kHz is left as it was."""
    p = parameters.target
    start, end, x = _span(clip)
    rate = clip.sample_rate
    if len(x) < N_FFT:
        return clip.samples
    hop = N_FFT // 4
    stft = librosa.stft(x, n_fft=N_FFT, hop_length=hop)
    magnitude, phase = np.abs(stft), np.exp(1j * np.angle(stft))
    freqs = librosa.fft_frequencies(sr=rate, n_fft=N_FFT)

    width = max(1, round(p("diffuse_width_hz", 1500.0) / (rate / N_FFT)))
    smooth = uniform_filter1d(magnitude, size=width, axis=0, mode="nearest")
    share = np.clip(alpha * p("diffuse", 0.8), 0.0, 1.0) * _ramp(freqs, *DIFFUSE_FROM_HZ)[:, None]
    magnitude = (magnitude + 1e-12) ** (1 - share) * (smooth + 1e-12) ** share

    gain_db = p("boost_db", 10.0) * _band(freqs, p("boost_low_hz", 1500.0), p("boost_high_hz", 4000.0))
    gain_db -= p("cut_db", 22.0) * _ramp(freqs, p("cut_from_hz", 4000.0), p("cut_to_hz", 6000.0))
    y = librosa.istft(
        magnitude * phase * 10 ** (alpha * gain_db / 20)[:, None],
        hop_length=hop,
        length=len(x),
    )

    high = dsp.highpass(y, rate, FLUTTER_FROM_HZ)
    depth = alpha * p("flutter_depth", 0.5)
    y = (y - high) + high * (1 + depth * _flutter(len(y), rate, p("flutter_rate_hz", 25.0), rng))
    y *= dsp.rms(x) / (dsp.rms(y) + 1e-12) * 10 ** (-alpha * p("level_drop_db", 3.0) / 20)
    return _splice(clip.samples, start, end, y, rate)


def whistle(clip: Clip, alpha: float, parameters: PairParameters, rng: np.random.Generator) -> np.ndarray:
    """Whistled sibilant: a narrow resonance and a tone (with slight vibrato) at the hiss's own peak frequency, the tone
    following the hiss's loudness."""
    p = parameters.target
    start, end, x = _span(clip)
    rate = clip.sample_rate
    freqs, power = landmarks.power_spectrum(x, rate)
    search = (freqs >= p("search_low_hz", 3500.0)) & (freqs <= p("search_high_hz", 6500.0))
    if not search.any():
        return clip.samples
    peak_hz = float(freqs[search][np.argmax(power[search])])

    grid = _gain_grid(rate)
    resonance = p("resonance_db", 10.0) * np.exp(-0.5 * ((grid - peak_hz) / p("resonance_width_hz", 150.0)) ** 2)
    y = _stft_gain(x, rate, grid, alpha * resonance)

    time = np.arange(len(x)) / rate
    vibrato = 1 + p("vibrato", 0.01) * np.sin(2 * np.pi * p("vibrato_hz", 5.0) * time + 2 * np.pi * rng.random())
    tone = np.sqrt(2) * np.sin(2 * np.pi * np.cumsum(peak_hz * vibrato) / rate)
    hiss = _envelope(dsp.highpass(x, rate, 2000.0), rate)
    y = y + alpha * 10 ** (p("whistle_db", 0.0) / 20) * tone * hiss
    return _splice(clip.samples, start, end, y, rate)


def nasalize(clip: Clip, alpha: float, parameters: PairParameters, rng: np.random.Generator) -> np.ndarray:
    """Nasal emission: weaken the oral hiss above a few kHz and add low, snorting noise that follows its loudness."""
    p = parameters.target
    start, end, x = _span(clip)
    rate = clip.sample_rate
    grid = _gain_grid(rate)
    cut = -p("oral_cut_db", 18.0) * _ramp(grid, p("oral_cut_from_hz", 2000.0), p("oral_cut_to_hz", 3500.0))
    oral = _stft_gain(x, rate, grid, alpha * cut)

    noise = dsp.lowpass(
        dsp.highpass(rng.standard_normal(len(x)), rate, p("nasal_low_hz", 250.0), order=4),
        rate,
        p("nasal_high_hz", 2000.0),
        order=4,
    )
    noise = noise / (dsp.rms(noise) + 1e-12) * _envelope(x, rate)
    noise *= 1 + p("snort_depth", 0.6) * _flutter(len(x), rate, p("snort_rate_hz", 12.0), rng)
    y = oral + alpha * 10 ** (p("nasal_db", -2.0) / 20) * noise
    return _splice(clip.samples, start, end, y, rate)


def palatalize(clip: Clip, alpha: float, parameters: PairParameters) -> np.ndarray:
    """Palatal lisp: ``recipes.reshape_fricative`` (the settings' hiss shape, here sh-to-s run backwards) over the whole
    sound."""
    return reshape_fricative(whole_sound(clip), alpha, parameters)


def vowel_like(clip: Clip, alpha: float, parameters: PairParameters) -> np.ndarray:
    """Vowel-like (derhotacized) r: move F1 to F3 toward a neutral vowel's (``target_value`` f1_hz to f3_hz)."""
    targets = {number: parameters.target(f"f{number}_hz", np.nan) for number in (1, 2, 3)}
    targets = {number: value for number, value in targets.items() if np.isfinite(value)}
    return dsp.shift_formants(whole_sound(clip), 0, targets, alpha=alpha).samples
