import threading

import pytest

from fbsubs.server.fake import FakePipeline


def test_fake_pipeline_replays_scripted_subtitle_results():
    pipeline = FakePipeline(
        [{
            "start_s": 0,
            "end_s": 4,
            "original": "Gol de Salah",
            "english": "Salah scores",
        }],
        realtime=False,
    )
    results = []

    returned = pipeline.run(results.append)

    assert returned == results
    assert len(results) == 1
    assert results[0].lang == "es"
    assert results[0].start_s == 0
    assert results[0].end_s == 4
    assert results[0].original_text == "Gol de Salah"
    assert results[0].english_text == "Salah scores"
    assert results[0].source == "demo"


def test_default_fake_script_spans_nearly_three_minutes():
    pipeline = FakePipeline(realtime=False)
    results = pipeline.run(lambda _result: None)

    assert len(results) >= 10
    assert results[-1].end_s >= 165
    assert any("scores" in result.english_text for result in results)
    assert any("red card" in result.english_text for result in results)
    assert any("substitution" in result.english_text for result in results)


def test_fake_pipeline_stops_while_waiting_for_real_time_schedule():
    pipeline = FakePipeline(
        [{"start_s": 30, "end_s": 35, "original": "Gol", "english": "Goal"}],
        realtime=True,
    )
    results = []
    worker = threading.Thread(target=lambda: pipeline.run(results.append))
    worker.start()
    pipeline.close()
    worker.join(timeout=1)

    assert not worker.is_alive()
    assert results == []


@pytest.mark.parametrize(
    "items",
    [
        [{"start_s": 2, "end_s": 1, "original": "x", "english": "x"}],
        [
            {"start_s": 3, "end_s": 4, "original": "x", "english": "x"},
            {"start_s": 2, "end_s": 5, "original": "y", "english": "y"},
        ],
    ],
)
def test_fake_pipeline_rejects_invalid_timestamps(items):
    with pytest.raises(ValueError, match="timestamps"):
        FakePipeline(items, realtime=False)
