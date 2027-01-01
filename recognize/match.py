"""Recognize a sound by finding the known example it is most like."""

import numpy as np


def distance(a, b):
    """Return how different two fingerprints are. Identical ones give 0.
    A fingerprint is an array of 8 numbers that describes a sound.
    """
    # On a map, the distance between two points is sqrt(dx**2 + dy**2).
    # This is the same idea with 8 numbers instead of 2.
    # Useful: a - b subtracts every pair at once, and np.sum(...) adds up
    return np.sqrt(np.sum((a - b) ** 2))


def closest_sound(fingerprint, examples):
    """Return the name of the example that is most like the fingerprint.
    examples is a list of pairs, such as ("siren", siren_fingerprint).
    """
    best_name = None
    best_distance = np.inf  # infinity, so the first example always beats it

    for name, example in examples:
        # These indented lines run once for each example.
        # 1. How far is `fingerprint` from this `example`? Use your function.
        # 2. If that is smaller than best_distance, we have a new best.
        #    Which two labels need to move?
        dist = distance(fingerprint, example)
        if dist < best_distance:
            best_distance = dist
            best_name = name

    return best_name
