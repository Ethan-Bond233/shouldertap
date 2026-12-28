"""Make fake two-microphone recordings with a known direction."""

import numpy as np

from direction.delay import SPEED_OF_SOUND


def two_mic_recording(angle, mic_spacing, sample_rate, noise=0.0, seed=0):
    """Return (mic_a, mic_b) for a sound at `angle` degrees.

    `noise` is the background level relative to the sound: 1.0 is equally loud.
    """
    rng = np.random.default_rng(seed)
    n = sample_rate // 10
    burst = rng.normal(size=n) * np.hanning(n)
    delay = mic_spacing * np.sin(np.radians(angle)) / SPEED_OF_SOUND

    freqs = np.fft.rfftfreq(n, 1 / sample_rate)
    delayed = np.fft.irfft(np.fft.rfft(burst) * np.exp(-2j * np.pi * freqs * delay), n)

    level = noise * burst.std()
    return burst + rng.normal(size=n) * level, delayed + rng.normal(size=n) * level
