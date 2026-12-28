import numpy as np
import pytest

from direction.delay import SPEED_OF_SOUND, delay_to_angle, estimate_delay
from direction.simulate import two_mic_recording

RATE = 48_000
SPACING = 0.15


@pytest.mark.parametrize("shift", [0, 1, 7, 20])
def test_delay_when_mic_a_hears_first(shift):
    sound = np.random.default_rng(1).normal(size=2000)
    mic_a = np.concatenate([sound, np.zeros(50)])
    mic_b = np.concatenate([np.zeros(shift), sound, np.zeros(50 - shift)])
    assert estimate_delay(mic_a, mic_b, RATE) == pytest.approx(shift / RATE)


def test_delay_is_negative_when_mic_b_hears_first():
    sound = np.random.default_rng(1).normal(size=2000)
    mic_a = np.concatenate([np.zeros(12), sound])
    mic_b = np.concatenate([sound, np.zeros(12)])
    assert estimate_delay(mic_a, mic_b, RATE) == pytest.approx(-12 / RATE)


def test_no_delay_is_straight_ahead():
    assert delay_to_angle(0.0, SPACING) == pytest.approx(0.0)


@pytest.mark.parametrize("angle", [-60, -30, 30, 60])
def test_angle_from_exact_delay(angle):
    delay = SPACING * np.sin(np.radians(angle)) / SPEED_OF_SOUND
    assert delay_to_angle(delay, SPACING) == pytest.approx(angle)


@pytest.mark.parametrize("delay, expected", [(1.0, 90), (-1.0, -90)])
def test_impossible_delay_is_limited(delay, expected):
    assert delay_to_angle(delay, SPACING) == pytest.approx(expected)


@pytest.mark.parametrize("angle", [-60, -20, 0, 35, 60])
def test_finds_direction_in_noise(angle):
    mic_a, mic_b = two_mic_recording(angle, SPACING, RATE, noise=0.5)
    found = delay_to_angle(estimate_delay(mic_a, mic_b, RATE), SPACING)
    assert found == pytest.approx(angle, abs=5)
