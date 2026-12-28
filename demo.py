"""Move a sound from one side to the other and show where your code thinks it is."""

from direction.delay import delay_to_angle, estimate_delay
from direction.simulate import two_mic_recording

RATE = 48_000
SPACING = 0.15

print("mic B" + " " * 31 + "ahead" + " " * 31 + "mic A")
for angle in range(-80, 81, 20):
    mic_a, mic_b = two_mic_recording(angle, SPACING, RATE, noise=0.5)
    found = delay_to_angle(estimate_delay(mic_a, mic_b, RATE), SPACING)
    column = round((found + 90) / 180 * 72)
    print(" " * column + "*" + f"  true {angle}°, found {found:.0f}°")
