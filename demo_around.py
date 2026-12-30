"""Move a sound around the wearer and show which motor taps."""

from direction.delay import estimate_delay
from neckband.around import full_angle, pick_motor
from neckband.simulate import four_mic_recording

RATE = 48_000
WIDTH = 0.15
PLACES = ["front", "front right", "right", "back right",
          "back", "back left", "left", "front left"]

for angle in range(0, 360, 30):
    front, right, back, left = four_mic_recording(angle, WIDTH, RATE, noise=0.5)
    found = full_angle(estimate_delay(right, left, RATE),
                       estimate_delay(front, back, RATE))
    motor = pick_motor(found)
    print(f"sound at {angle:3}°, heard at {found:3.0f}°: tap motor {motor} ({PLACES[motor]})")
