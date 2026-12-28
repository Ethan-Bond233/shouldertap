"""Find a sound's direction from two microphones."""

import numpy as np

SPEED_OF_SOUND = 343.0  # meters per second


def estimate_delay(mic_a, mic_b, sample_rate):
    """Return how many seconds later the sound reached mic_b than mic_a.

    Positive means mic_a heard it first. Negative means mic_b did.
    Both inputs are 1-D arrays of the same length.
    """
    # Slide one recording past the other and find the shift where they line up
    # best. That is cross-correlation, from Signals & Systems.
    mic_a = np.asarray(mic_a)
    mic_b = np.asarray(mic_b)

    if mic_a.ndim != 1 or mic_b.ndim != 1:
        raise ValueError("mic_a and mic_b must be 1-D arrays")
    if mic_a.size != mic_b.size:
        raise ValueError("mic_a and mic_b must have the same length")
    if mic_a.size == 0:
        raise ValueError("microphone recordings must not be empty")
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")

    correlation = np.correlate(mic_a, mic_b, mode="full")
    best_position = int(np.argmax(correlation))
    no_shift = mic_a.size - 1
    shift = no_shift - best_position
    return shift / float(sample_rate)


def delay_to_angle(delay, mic_spacing):
    """Return the sound's angle in degrees, from -90 to 90.

    0 is straight ahead, positive is toward mic_a. mic_spacing is in meters.
    The sound is far enough away to arrive as a straight wavefront.
    """
    # Draw it: two mics, a slanted wavefront, and the extra distance the sound
    # travels to reach the farther mic. That makes a right triangle.
    # Think about: what if noise makes the delay larger than is possible?
    extra_distance = SPEED_OF_SOUND * delay
    ratio = extra_distance / mic_spacing
    ratio = np.clip(ratio, -1, 1)
    return np.degrees(np.arcsin(ratio))