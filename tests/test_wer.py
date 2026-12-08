import pytest

from fbsubs.eval.metrics import hyp_text, pool, score_clip


def test_hyp_text_supports_results_and_field_selection():
    class Result:
        def __init__(self, text):
            self.original_text = text
            self.corrected_text = "corrected " + text

    assert hyp_text([Result("hello"), {"original_text": "world"}]) == ["hello", "world"]
    assert hyp_text([Result("hello"), Result("world")], "corrected_text") == [
        "corrected hello",
        "corrected world",
    ]


def test_score_clip_normalizes_and_has_hand_calculated_counts():
    score = score_clip(
        "Hello, WORLD!",
        [{"original_text": "hello"}, {"original_text": "weird"}],
        "en",
    )

    assert score["ref_words"] == 2
    assert score["substitutions"] == 1
    assert score["deletions"] == 0
    assert score["insertions"] == 0
    assert score["hits"] == 1
    assert score["wer"] == 0.5


def test_empty_reference_errors_and_empty_hypothesis_is_one_wer():
    with pytest.raises(ValueError, match="empty normalized reference"):
        score_clip("!!!", ["hello"], "en")

    score = score_clip("one two", [], "en")
    assert score["wer"] == 1.0
    assert score["deletions"] == 2
    assert score["ref_words"] == 2


def test_wer_above_one_is_not_clamped():
    score = score_clip("one", ["one two three"], "en")
    assert score["wer"] == 2.0
    assert score["insertions"] == 2


def test_pool_with_no_reference_words_keeps_metrics_missing():
    pooled = pool([])
    assert pooled["wer"] is None
    assert pooled["cer"] is None


def test_pooled_wer_uses_totals_not_mean_of_clip_percentages():
    short = score_clip("bad", ["wrong"], "en")
    long_ref = "one two three four five six seven eight nine"
    long = score_clip(long_ref, [long_ref], "en")

    pooled = pool([short, long])
    mean = (short["wer"] + long["wer"]) / 2
    assert pooled["wer"] == pytest.approx(1 / 10)
    assert mean == pytest.approx(0.5)
    assert pooled["wer"] != mean


def test_evaluate_run_pools_before_and_after_outputs(tmp_path):
    import json

    from fbsubs.eval.metrics import evaluate_run

    run = tmp_path / "run"
    (run / "es").mkdir(parents=True)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({
        "clips": [{
            "id": "sample",
            "lang": "es",
            "audio": "unused.mp4",
            "ref": "one two three four",
            "duration_s": 12,
            "license": "permission",
        }]
    }), encoding="utf-8")
    (run / "es" / "sample.before.jsonl").write_text(
        json.dumps({"chunk_index": 0, "start_s": 0, "end_s": 5, "original_text": "one two"}) + "\n",
        encoding="utf-8",
    )
    (run / "es" / "sample.after.jsonl").write_text(
        json.dumps({
            "chunk_index": 0,
            "start_s": 0,
            "end_s": 5,
            "original_text": "one two",
            "corrected_text": "one two three",
            "english_text": "one two three",
        }) + "\n",
        encoding="utf-8",
    )

    result = evaluate_run(run, manifest)

    assert result["languages"]["es"]["wer_raw"] == 0.5
    assert result["languages"]["es"]["wer_corrected"] == 0.25
    assert result["languages"]["ALL"]["n_clips"] == 1
    assert (run / "worst_chunks.md").is_file()

