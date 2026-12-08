import numpy as np
from types import SimpleNamespace

from fbsubs.timing import summarize


def test_summarize():
    results = [
        SimpleNamespace(asr_ms=10, correction_ms=2, translate_ms=3,
                        processing_ms=15, delay_ms=20, rtf=0.5),
        SimpleNamespace(asr_ms=20, correction_ms=4, translate_ms=6,
                        processing_ms=30, delay_ms=40, rtf=1.0),
        SimpleNamespace(asr_ms=30, correction_ms=6, translate_ms=9,
                        processing_ms=45, delay_ms=60, rtf=1.5),
    ]
    summary = summarize(results)
    assert summary["n_chunks"] == 3
    assert summary["n_skipped"] == 0
    assert summary["asr_ms"]["mean"] == 20
    assert summary["asr_ms"]["median"] == 20
    assert summary["asr_ms"]["max"] == 30
    assert summary["mean_rtf"] == 1.0


def test_empty_summarize():
    summary = summarize([])
    assert summary["n_chunks"] == 0
    assert summary["n_skipped"] == 0
    assert summary["mean_rtf"] == 0.0
    assert summary["asr_ms"]["mean"] == 0.0
