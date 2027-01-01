"""Train the network: guess, measure the error, step downhill, repeat.

You don't need to change this file, but every step uses your functions.
"""

from pathlib import Path

import numpy as np

from brain.network import layer, relu, step_downhill

HIDDEN = 32
LEARNING_RATE = 0.1
WEIGHT_DECAY = 0.001  # keeps weights small, so it memorizes less


def load_data():
    """Return the sounds, already turned into numbers and put on one scale."""
    data = dict(np.load(Path(__file__).parent / "data.npz"))
    mean = data["train_features"].mean(axis=0)
    spread = data["train_features"].std(axis=0)
    data["train_features"] = (data["train_features"] - mean) / spread
    data["test_features"] = (data["test_features"] - mean) / spread
    return data


def scores(features, network):
    """Return one score per known sound. The highest score is the guess."""
    hidden = relu(layer(features, network["weights_1"], network["biases_1"]))
    return layer(hidden, network["weights_2"], network["biases_2"])


def guess(features, network):
    return np.argmax(scores(features, network), axis=1)


def to_chances(raw):
    """Turn scores into chances that add up to 1 (called softmax)."""
    powers = np.exp(raw - raw.max(axis=1, keepdims=True))
    return powers / powers.sum(axis=1, keepdims=True)


def find_gradients(features, answers, network):
    """Return (error, gradients), using the chain rule from calculus."""
    hidden = relu(layer(features, network["weights_1"], network["biases_1"]))
    chances = to_chances(layer(hidden, network["weights_2"], network["biases_2"]))

    # Count rare sounds more, so every kind of sound matters equally.
    importance = (1 / np.bincount(answers))[answers]
    importance = importance / importance.sum()
    rows = np.arange(len(answers))
    error = -np.sum(importance * np.log(chances[rows, answers] + 1e-12))

    slope_2 = chances.copy()
    slope_2[rows, answers] -= 1
    slope_2 *= importance[:, None]
    slope_1 = (slope_2 @ network["weights_2"].T) * (hidden > 0)
    return error, {
        "weights_1": features.T @ slope_1 + WEIGHT_DECAY * network["weights_1"],
        "biases_1": slope_1.sum(axis=0),
        "weights_2": hidden.T @ slope_2 + WEIGHT_DECAY * network["weights_2"],
        "biases_2": slope_2.sum(axis=0),
    }


def train(features, answers, rounds=600, seed=0, show=False):
    """Return a trained network. It starts with random weights."""
    rng = np.random.default_rng(seed)
    inputs, outputs = features.shape[1], answers.max() + 1
    network = {
        "weights_1": rng.normal(size=(inputs, HIDDEN)) * np.sqrt(2 / inputs),
        "biases_1": np.zeros(HIDDEN),
        "weights_2": rng.normal(size=(HIDDEN, outputs)) * 0.1,
        "biases_2": np.zeros(outputs),
    }
    for round_number in range(rounds + 1):
        error, gradients = find_gradients(features, answers, network)
        if show and round_number % 100 == 0:
            print(f"round {round_number:3}: error {error:.3f}")
        for name in network:
            network[name] = step_downhill(network[name], gradients[name], LEARNING_RATE)
    return network
