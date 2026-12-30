"""Measure four pretend sounds. Could you tell them apart from the numbers?"""

from sounds.make import example_sounds
from sounds.measure import loudness, strongest_pitch

RATE = 16_000

for name, recording in example_sounds(RATE).items():
    level = loudness(recording)
    pitch = strongest_pitch(recording, RATE)
    print(f"{name:12} loudness {level:.2f}   strongest pitch {pitch:5.0f} Hz")
