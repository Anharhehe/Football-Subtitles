import wave
from pathlib import Path

import numpy as np


def main():
    path = Path("data/clips/test_tone.wav")
    path.parent.mkdir(parents=True, exist_ok=True)
    sample_rate = 16000
    duration = 10
    samples = (0.25 * np.sin(2 * np.pi * 440 * np.arange(sample_rate * duration) / sample_rate))
    pcm = np.clip(samples * 32767, -32768, 32767).astype("<i2")

    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(pcm.tobytes())
    print(path)


if __name__ == "__main__":
    main()
