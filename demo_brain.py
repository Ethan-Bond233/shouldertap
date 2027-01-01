"""Train your neural network, then test it on sounds it has never heard."""

import numpy as np

from brain.train import guess, load_data, train

data = load_data()
print(f"Training on {len(data['train_answers'])} one-second pieces of sound...")
network = train(data["train_features"], data["train_answers"], show=True)

guesses = guess(data["test_features"], network)
answers = data["test_answers"]

print()
for number, name in enumerate(data["names"]):
    mine = guesses[answers == number]
    print(f"{name:12} {np.sum(mine == number):2} of {len(mine)} correct")

print()
print(f"Neural network:            {np.sum(guesses == answers)} of {len(answers)} correct")
print(f"Exercise 4, same sounds:   35 of {len(answers)} correct")
