from types import SimpleNamespace

import numpy as np

from fbsubs import pipeline
from fbsubs.models import AudioChunk


class FakeSource:
    stream_start = 1.0
    realtime = False

    def __init__(self):
        self.closed = False

    def __iter__(self):
        for index in range(2):
            yield AudioChunk(
                index=index,
                start_s=float(index),
                end_s=float(index + 1),
                audio=np.zeros(16000, dtype=np.float32),
            )

    def close(self):
        self.closed = True


def test_run_pipeline_uses_preloaded_models_and_stops_before_next_chunk(monkeypatch):
    source = FakeSource()

    class PreloadedASR:
        def warmup(self):
            raise AssertionError("preloaded ASR must not be warmed up twice")

    class PreloadedTranslator:
        def load(self, _lang):
            raise AssertionError("preloaded translator must not be loaded twice")

    asr = PreloadedASR()
    translator = PreloadedTranslator()
    processed = []
    emitted = []
    stop_checks = 0

    def stop_requested():
        nonlocal stop_checks
        stop_checks += 1
        return stop_checks == 2

    def process_chunk(*args):
        processed.append((args[2], args[3]))
        return SimpleNamespace(rtf=0.0)

    monkeypatch.setattr(pipeline, "process_chunk", process_chunk)
    results = pipeline.run_pipeline(
        source,
        "es",
        ctx=object(),
        asr=asr,
        translator=translator,
        should_stop=stop_requested,
        on_result=emitted.append,
    )

    assert results == emitted
    assert len(results) == 1
    assert processed == [(asr, translator)]
    assert source.closed is True
