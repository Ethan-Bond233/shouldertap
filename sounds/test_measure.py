import numpy as np
import pytest

from sounds.make import room_noise, tone
from sounds.measure import loudness, strongest_pitch

RATE = 16_000


def test_loudness_of_silence_is_zero():
    assert loudness(np.zeros(100)) == 0


def test_loudness_ignores_the_sign():
    assert loudness(np.array([0.5, -0.5, 0.5, -0.5])) == pytest.approx(0.5)


def test_loudness_of_a_sine_wave():
    assert loudness(tone(100, 1, RATE)) == pytest.approx(1 / np.sqrt(2))


def test_loudness_doubles_with_volume():
    quiet = tone(440, 1, RATE, volume=0.2)
    assert loudness(quiet * 2) == pytest.approx(2 * loudness(quiet))


@pytest.mark.parametrize("pitch", [150, 440, 1000, 3100])
def test_pitch_of_a_tone(pitch):
    assert strongest_pitch(tone(pitch, 1, RATE), RATE) == pytest.approx(pitch)


def test_pitch_of_a_short_recording():
    assert strongest_pitch(tone(1000, 0.25, RATE), RATE) == pytest.approx(1000)


def test_pitch_picks_the_stronger_of_two_tones():
    mix = tone(500, 1, RATE, volume=0.3) + tone(2000, 1, RATE, volume=0.8)
    assert strongest_pitch(mix, RATE) == pytest.approx(2000)


def test_pitch_in_noise():
    noisy = tone(3100, 1, RATE, volume=0.5) + room_noise(1, RATE, volume=0.5)
    assert strongest_pitch(noisy, RATE) == pytest.approx(3100, abs=5)
