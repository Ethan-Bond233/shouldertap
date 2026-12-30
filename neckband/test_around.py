import numpy as np
import pytest

from direction.delay import estimate_delay
from neckband.around import full_angle, pick_motor
from neckband.simulate import four_mic_recording

RATE = 48_000
WIDTH = 0.15


@pytest.mark.parametrize(
    "right, front, expected",
    [(0, 1, 0), (1, 1, 45), (1, 0, 90), (0, -1, 180), (-1, 0, 270), (-1, 1, 315)],
)
def test_full_angle(right, front, expected):
    assert full_angle(right * 0.0002, front * 0.0002) == pytest.approx(expected)


@pytest.mark.parametrize(
    "angle, motor",
    [(0, 0), (45, 1), (90, 2), (180, 4), (270, 6), (315, 7), (50, 1), (100, 2)],
)
def test_pick_motor(angle, motor):
    assert pick_motor(angle) == motor


def test_motor_wraps_back_to_the_front():
    assert pick_motor(350) == 0


@pytest.mark.parametrize("motor", range(8))
def test_taps_the_right_side_in_noise(motor):
    front, right, back, left = four_mic_recording(motor * 45, WIDTH, RATE, noise=0.5)
    right_delay = estimate_delay(right, left, RATE)
    front_delay = estimate_delay(front, back, RATE)
    assert pick_motor(full_angle(right_delay, front_delay)) == motor
