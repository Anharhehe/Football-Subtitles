import shutil
import subprocess

import numpy as np

from .config import SAMPLE_RATE


def check_ffmpeg() -> None:
    if shutil.which("ffmpeg") is None:
        raise RuntimeError(
            "ffmpeg not found. Install it (e.g. 'sudo apt install ffmpeg' or 'brew install ffmpeg') and try again."
        )


def load_audio(
    path: str,
    audio_track: int = 0,
    normalize: bool = False,
    voice_filter: bool = False,
    channel: str = "mix",
) -> np.ndarray:
    if not __import__("os").path.exists(path):
        raise FileNotFoundError(path)
    if audio_track < 0:
        raise ValueError("audio_track must be zero or greater")
    if channel not in {"mix", "left", "right"}:
        raise ValueError("channel must be one of: mix, left, right")

    check_ffmpeg()
    filters = []
    if channel != "mix":
        filters.append(f"pan=mono|c0={'FL' if channel == 'left' else 'FR'}")
    if normalize:
        filters.append("dynaudnorm")
    if voice_filter:
        filters.extend(("highpass=f=150", "lowpass=f=3800"))
    cmd = [
        "ffmpeg", "-nostdin", "-v", "error", "-i", path,
        "-map", f"0:a:{audio_track}", "-vn",
    ]
    if filters:
        cmd.extend(["-af", ",".join(filters)])
    cmd.extend(["-f", "f32le", "-ac", "1", "-ar", "16000", "-"])
    out = subprocess.run(cmd, capture_output=True, check=False)
    if out.returncode != 0:
        raise RuntimeError(
            f"ffmpeg failed: {out.stderr.decode(errors='ignore')}"
        )
    audio = np.frombuffer(out.stdout, dtype=np.float32).copy()
    if audio.size == 0:
        raise ValueError("No audio decoded from file")
    return audio


def audio_duration_s(audio) -> float:
    return len(audio) / SAMPLE_RATE
