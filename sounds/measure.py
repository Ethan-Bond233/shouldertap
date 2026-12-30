"""Measure what a sound is like, so we can tell sounds apart."""

import numpy as np


def loudness(recording):
    """Return how loud a recording is. Silence is 0, and louder is bigger.

    This is the RMS (root mean square) level you know from circuits.
    """
    # Read "root mean square" backwards: square every sample, take the mean,
    # then take the square root.
    # Useful: recording ** 2, np.mean(...) and np.sqrt(...)
    # Think about: a sound wave goes above and below 0. What would its plain
    # mean be, and why do we square first?
    raise NotImplementedError("Your turn")


def strongest_pitch(recording, sample_rate):
    """Return the frequency, in Hz, that is strongest in the recording."""
    # The Fourier transform from Signals & Systems splits a sound into its
    # frequencies. These two lines give you matching lists:
    #   strengths[0] is how strong frequencies[0] is, and so on.
    strengths = np.abs(np.fft.rfft(recording))
    frequencies = np.fft.rfftfreq(len(recording), 1 / sample_rate)

    # Useful: np.argmax, and square brackets: my_list[3] gets item number 3
    # Think about: np.argmax gives a position. How do you turn that into Hz?
    raise NotImplementedError("Your turn")
