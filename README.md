# ShoulderTap

A neckband for deaf and hard of hearing people. It recognizes important sounds, such as sirens and car horns, and taps the wearer on the side the sound came from.

**Status:** early software prototype. It is not a safety device.

## Set up

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Exercise 1: which side did the sound come from?

Sound reaches the nearer microphone first. If you know how much later it reaches the other one, you can work out the direction.

1. Open `direction/delay.py` and write `estimate_delay`, then `delay_to_angle`.
2. Run `python -m pytest` until all the tests pass.
3. Run `python demo.py` to see your code find some moving sounds.
