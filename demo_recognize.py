"""Try to recognize real recordings your code has never heard before."""

from recognize.fingerprint import load_fingerprints
from recognize.match import closest_sound

examples = load_fingerprints("examples")
new_sounds = load_fingerprints("new")

correct = 0
for name, fingerprint in new_sounds:
    guess = closest_sound(fingerprint, examples)
    if guess == name:
        correct = correct + 1
        mark = "yes"
    else:
        mark = "NO"
    print(f"{name:12} sounded like: {guess:12} {mark}")

print(f"{correct} of {len(new_sounds)} correct")
