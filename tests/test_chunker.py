import numpy as np

import pytest

from fbsubs.chunker import iter_chunks
from fbsubs.config import SAMPLE_RATE


def test_fixed_chunks():
    audio = np.zeros(int(12.3 * SAMPLE_RATE), dtype=np.float32)
    chunks = list(iter_chunks(audio, 5.0))
    assert len(chunks) == 3
    assert [(c.start_s, c.end_s) for c in chunks] == [
        (0.0, 5.0),
        (5.0, 10.0),
        (10.0, 12.3),
    ]


def test_drops_short_last_chunk():
    audio = np.zeros(int(10.3 * SAMPLE_RATE), dtype=np.float32)
    chunks = list(iter_chunks(audio, 5.0))
    assert len(chunks) == 2


def test_max_seconds():
    audio = np.zeros(int(12.3 * SAMPLE_RATE), dtype=np.float32)
    chunks = list(iter_chunks(audio, 5.0, max_seconds=6))
    assert [(c.start_s, c.end_s) for c in chunks] == [(0.0, 5.0), (5.0, 6.0)]


def test_invalid_chunk_seconds():
    with pytest.raises(ValueError):
        list(iter_chunks(np.zeros(16000, dtype=np.float32), 0))
