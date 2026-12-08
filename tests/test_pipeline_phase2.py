import subprocess
import sys

import pytest

from fbsubs.pipeline import run_pipeline_file


@pytest.mark.slow
def test_phase2_pipeline_and_disabled_correction():
    subprocess.run([sys.executable, "scripts/make_test_tone.py"], check=True)
    common = {
        "whisper_model": "base",
        "chunk_seconds": 5.0,
        "max_seconds": 5.0,
        "match_path": "data/demo_lineups/demo.json",
    }
    corrected = run_pipeline_file(
        "data/clips/test_tone.wav", "es", **common
    )
    assert corrected
    assert isinstance(corrected[0].name_matches, list)
    assert isinstance(corrected[0].corrected_text, str)

    raw = run_pipeline_file(
        "data/clips/test_tone.wav", "es", correct=False, **common
    )
    assert raw
    assert raw[0].corrected_text == raw[0].original_text
    assert raw[0].correction_enabled is False
