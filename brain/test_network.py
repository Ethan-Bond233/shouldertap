import numpy as np
import pytest

from brain.network import layer, relu, step_downhill
from brain.train import guess, load_data, train


def test_layer_with_one_input():
    inputs = np.array([[2.0]])
    assert layer(inputs, np.array([[3.0]]), np.array([1.0])) == pytest.approx(7)


def test_layer_combines_inputs():
    inputs = np.array([[1.0, 2.0]])
    weights = np.array([[1.0, 0.0, 10.0], [0.0, 1.0, 10.0]])
    biases = np.array([0.0, 5.0, 0.0])
    assert layer(inputs, weights, biases) == pytest.approx(np.array([[1, 7, 30]]))


def test_layer_handles_many_sounds_at_once():
    result = layer(np.ones((4, 2)), np.ones((2, 3)), np.zeros(3))
    assert result.shape == (4, 3)
    assert np.all(result == 2)


def test_relu():
    assert list(relu(np.array([-3.0, 0.0, 2.5]))) == [0, 0, 2.5]


def test_relu_on_a_grid():
    grid = np.array([[-1.0, 2.0], [3.0, -4.0]])
    assert np.array_equal(relu(grid), np.array([[0, 2], [3, 0]]))


@pytest.mark.parametrize("gradient, expected", [(2.0, 9.8), (-2.0, 10.2), (0.0, 10.0)])
def test_step_goes_against_the_slope(gradient, expected):
    assert step_downhill(10.0, gradient, 0.1) == pytest.approx(expected)


def test_many_steps_reach_the_bottom():
    # The error is (x - 3) ** 2, so its slope is 2 * (x - 3).
    x = 10.0
    for _ in range(100):
        x = step_downhill(x, 2 * (x - 3), 0.1)
    assert x == pytest.approx(3)


def test_network_learns_to_recognize_new_sounds():
    data = load_data()
    network = train(data["train_features"], data["train_answers"])
    correct = guess(data["test_features"], network) == data["test_answers"]
    assert np.mean(correct) > 0.7
