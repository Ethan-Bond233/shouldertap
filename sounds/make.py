"""Make simple pretend sounds to practice on.

Real sounds are messier. We will test on real recordings later.
"""

import numpy as np


def tone(pitch, seconds, sample_rate, volume=1.0):
    """Return a steady beep at `pitch` Hz."""
    time = np.arange(int(seconds * sample_rate)) / sample_rate
    return volume * np.sin(2 * np.pi * pitch * time)


def room_noise(seconds, sample_rate, volume=0.01, seed=0):
    """Return quiet, random background noise."""
    rng = np.random.default_rng(seed)
    return volume * rng.normal(size=int(seconds * sample_rate))


def example_sounds(sample_rate):
    """Return a dictionary that maps each sound's name to its recording."""
    seconds = 0.5
    time = np.arange(int(seconds * sample_rate)) / sample_rate
    noise = room_noise(seconds, sample_rate)
    return {
        "quiet room": noise,
        "door knock": noise + tone(150, seconds, sample_rate) * np.exp(-30 * time),
        "car horn": noise + tone(420, seconds, sample_rate, 0.6)
                          + tone(500, seconds, sample_rate, 0.4),
        "smoke alarm": noise + tone(3100, seconds, sample_rate, 0.5),
    }
