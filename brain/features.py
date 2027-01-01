"""Describe a sound with 32 numbers, for the neural network."""

import numpy as np

SAMPLE_RATE = 16_000
FRAME = 512  # samples in each short slice, about 1/30 of a second
BANDS = 16


def band_filters():
    """Return how much each frequency counts toward each pitch band."""
    frequencies = np.fft.rfftfreq(FRAME, 1 / SAMPLE_RATE)
    edges = np.geomspace(100, 8000, BANDS + 1)
    filters = []
    for low, high in zip(edges[:-1], edges[1:]):
        triangle = [low * 0.8, np.sqrt(low * high), high * 1.25]
        filters.append(np.interp(frequencies, triangle, [0, 1, 0]))
    return np.stack(filters, axis=1)


def make_features(recording):
    """Return 32 numbers for a 16 kHz recording.

    The first 16 say how strong each pitch band is on average. The last 16 say
    how much each band changes, which helps tell a knock from a steady horn.
    """
    slices = np.lib.stride_tricks.sliding_window_view(recording, FRAME)[::FRAME // 2]
    energy = np.abs(np.fft.rfft(slices * np.hanning(FRAME), axis=1)) ** 2
    levels = np.log10(energy @ band_filters() + 1e-9)
    levels = np.maximum(levels, levels.max() - 6)  # ignore near-silence
    return np.concatenate([levels.mean(axis=0) - levels.mean(), levels.std(axis=0)])
