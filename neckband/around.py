import numpy as np


def full_angle(right_delay, front_delay):
    """right_delay is positive when the right mic heard the sound before the left.
    front_delay is positive when the front mic heard it before the back.
    Both pairs of mics are the same distance apart.
    """
    # Think about: how do the two delays relate to the angle?
    # Hint: np.arctan2(y, x) gives the angle of the vector
    return np.degrees(np.arctan2(right_delay, front_delay)) % 360


def pick_motor(angle):
    """Return the number of the motor closest to the angle, from 0 to 7.

    Motor 0 is in front, and the rest follow clockwise, evenly spaced.
    """
    # Useful: round(...) gives the nearest whole number
    # Think about: how many degrees apart are 8 motors around a circle?
    # And which motor should 350 degrees use?
    raise NotImplementedError("Your turn")
