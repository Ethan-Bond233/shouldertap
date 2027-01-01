"""The pieces of a small neural network."""

import numpy as np


def layer(inputs, weights, biases):
    """Multiply the inputs by the weights, then add the biases.

    This is y = m * x + b from algebra, but with matrices, so many inputs are
    combined into many outputs at once.
    """
    # Useful: @ multiplies matrices, like in Linear Algebra. * does not: it
    # multiplies matching items one by one.
    # Think about: for matrices, does inputs @ weights equal weights @ inputs?
    raise NotImplementedError("Your turn")


def relu(values):
    """Turn every negative number into 0 and leave the rest alone."""
    # This tiny step lets a network learn curves instead of only straight lines.
    # Useful: np.maximum(a, b) keeps the larger of the two, for every item
    raise NotImplementedError("Your turn")


def step_downhill(value, gradient, learning_rate):
    """Return `value` after one small step that makes the error smaller.

    The gradient is the slope of the error. It points uphill, toward more
    error. learning_rate sets how big the step is.
    """
    # Picture standing on a hill in fog. You can feel the slope under your feet
    # and you want to get down.
    # Think about: if the slope is positive, should value go up or down?
    raise NotImplementedError("Your turn")
