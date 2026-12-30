"""Make fake recordings from four microphones around a neckband."""

import numpy as np

from direction.delay import SPEED_OF_SOUND


def four_mic_recording(angle, width, sample_rate, noise=0.0, seed=0):
    """Return (front, right, back, left) recordings of a sound at `angle`.

    `width` is the distance in meters between opposite microphones.
    `noise` is the background level relative to the sound: 1.0 is equally loud.
    """
    rng = np.random.default_rng(seed)
    n = sample_rate // 10
    burst = rng.normal(size=n) * np.hanning(n)
    freqs = np.fft.rfftfreq(n, 1 / sample_rate)
    level = noise * burst.std()

    recordings = []
    for mic_angle in (0, 90, 180, 270):
        # Mics that face the sound hear it sooner, so their delay is negative.
        delay = -width / 2 * np.cos(np.radians(angle - mic_angle)) / SPEED_OF_SOUND
        shift = np.exp(-2j * np.pi * freqs * delay)
        heard = np.fft.irfft(np.fft.rfft(burst) * shift, n)
        recordings.append(heard + rng.normal(size=n) * level)
    return tuple(recordings)
