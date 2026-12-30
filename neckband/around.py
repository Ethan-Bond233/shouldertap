import numpy as np


def full_angle(right_delay, front_delay):
    """right_delay is positive when the right mic heard the sound before the left.
    front_delay is positive when the front mic heard it before the back.
    Both pairs of mics are the same distance apart.
    """

    return np.degrees(np.arctan2(right_delay, front_delay)) % 360


def pick_motor(angle):
    """Return the number of the motor closest to the angle, from 0 to 7.
    Motor 0 is in front, and the rest follow clockwise, evenly spaced.
    """
    
    gap = 45
    return round(angle / gap) % 8
