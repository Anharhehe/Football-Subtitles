import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from fbsubs import audio
from fbsubs.audio import load_audio


TONE_PATH = Path("data/clips/test_tone.wav")


def test_make_tone_and_load():
    subprocess.run(
        [sys.executable, "scripts/make_test_tone.py"],
        check=True,
    )
    audio = load_audio(str(TONE_PATH))
    assert isinstance(audio, np.ndarray)
    assert audio.dtype == np.float32
    assert audio.ndim == 1
    assert abs(len(audio) - 160000) < 160


def test_missing_file():
    with pytest.raises(FileNotFoundError):
        load_audio("data/clips/does-not-exist.wav")


def test_ffmpeg_arguments_select_track_and_combine_audio_filters(tmp_path, monkeypatch):
    source = tmp_path / "multitrack.wav"
    source.touch()
    commands = []

    def fake_run(command, **kwargs):
        commands.append(command)
        return subprocess.CompletedProcess(
            command,
            0,
            stdout=np.zeros(1, dtype=np.float32).tobytes(),
            stderr=b"",
        )

    monkeypatch.setattr(audio, "check_ffmpeg", lambda: None)
    monkeypatch.setattr(audio.subprocess, "run", fake_run)

    load_audio(
        str(source),
        audio_track=2,
        normalize=True,
        voice_filter=True,
        channel="left",
    )

    command = commands[0]
    assert command[command.index("-map") + 1] == "0:a:2"
    assert command[command.index("-af") + 1] == (
        "pan=mono|c0=FL,dynaudnorm,highpass=f=150,lowpass=f=3800"
    )


def test_ffmpeg_defaults_map_first_audio_track_without_filters(tmp_path, monkeypatch):
    source = tmp_path / "audio.wav"
    source.touch()
    commands = []

    def fake_run(command, **kwargs):
        commands.append(command)
        return subprocess.CompletedProcess(
            command,
            0,
            stdout=np.zeros(1, dtype=np.float32).tobytes(),
            stderr=b"",
        )

    monkeypatch.setattr(audio, "check_ffmpeg", lambda: None)
    monkeypatch.setattr(audio.subprocess, "run", fake_run)

    load_audio(str(source))

    assert commands[0][commands[0].index("-map") + 1] == "0:a:0"
    assert "-af" not in commands[0]
