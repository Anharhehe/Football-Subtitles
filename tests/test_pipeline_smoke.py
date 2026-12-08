import subprocess
import sys
from pathlib import Path

import pytest

from fbsubs.pipeline import run_pipeline


@pytest.mark.slow
def test_pipeline_smoke():
    Path("data/clips").mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, "scripts/make_test_tone.py"], check=True)
    results = run_pipeline(
        "data/clips/test_tone.wav",
        "es",
        whisper_model="base",
        chunk_seconds=5.0,
    )
    assert len(results) == 2
    assert all(result.asr_ms >= 0 for result in results)
