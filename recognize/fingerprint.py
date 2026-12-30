"""Load sound clips and turn each one into a short list of numbers."""

import wave
from pathlib import Path

import numpy as np

CLIPS = Path(__file__).parent / "clips"
BAND_EDGES = np.geomspace(100, 8000, 9)  # 8 bands, from low to high pitch


def load_clip(path):
    """Return (recording, sample_rate) from a 16-bit mono WAV file."""
    with wave.open(str(path), "rb") as file:
        samples = np.frombuffer(file.readframes(file.getnframes()), dtype=np.int16)
        return samples / 32768, file.getframerate()


def make_fingerprint(recording, sample_rate):
    """Return 8 numbers: how much of the sound is in each pitch band."""
    energy = np.abs(np.fft.rfft(recording)) ** 2
    frequencies = np.fft.rfftfreq(len(recording), 1 / sample_rate)
    bands = np.array([
        energy[(frequencies >= low) & (frequencies < high)].sum()
        for low, high in zip(BAND_EDGES[:-1], BAND_EDGES[1:])
    ])
    return np.sqrt(bands / bands.sum())


def load_fingerprints(folder):
    """Return a list of (name, fingerprint) pairs for "examples" or "new"."""
    pairs = []
    for path in sorted((CLIPS / folder).glob("*.wav")):
        name = path.stem.rsplit("_", 1)[0].replace("_", " ")
        pairs.append((name, make_fingerprint(*load_clip(path))))
    return pairs
