import numpy as np
import pytest

from recognize.fingerprint import load_fingerprints
from recognize.match import closest_sound, distance


def test_distance_to_itself_is_zero():
    a = np.array([0.1, 0.5, 0.9])
    assert distance(a, a) == 0


def test_distance_works_like_a_map():
    assert distance(np.array([0, 0]), np.array([3, 4])) == pytest.approx(5)


def test_distance_is_the_same_both_ways():
    a, b = np.array([1.0, 2.0, 3.0]), np.array([2.0, 0.0, 5.0])
    assert distance(a, b) == pytest.approx(3)
    assert distance(b, a) == pytest.approx(3)


LOW, MIDDLE, HIGH = np.eye(3)


@pytest.mark.parametrize("position", [0, 1, 2])
def test_closest_wherever_it_is_in_the_list(position):
    examples = [("knock", LOW), ("horn", MIDDLE), ("alarm", HIGH)]
    name, example = examples[position]
    assert closest_sound(example + 0.1, examples) == name


def test_closest_with_two_examples_of_one_sound():
    examples = [("horn", LOW), ("alarm", HIGH), ("horn", MIDDLE)]
    assert closest_sound(np.array([0.1, 0.9, 0.0]), examples) == "horn"


def test_closest_finds_every_real_example_again():
    examples = load_fingerprints("examples")
    assert len(examples) == 15
    for name, fingerprint in examples:
        assert closest_sound(fingerprint, examples) == name


def test_closest_beats_guessing_on_new_sounds():
    examples = load_fingerprints("examples")
    new = load_fingerprints("new")
    correct = sum(closest_sound(heard, examples) == name for name, heard in new)
    assert correct / len(new) > 0.4  # guessing among 5 sounds gets 0.2
