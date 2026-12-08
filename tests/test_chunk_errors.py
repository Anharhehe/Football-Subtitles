from fbsubs.eval.metrics import chunk_errors, score_clip


def test_chunk_errors_attribution_includes_substitutions_and_insertions():
    chunks = [
        {"chunk_index": 0, "original_text": "hello"},
        {"chunk_index": 1, "original_text": "extra"},
    ]
    result = chunk_errors("hello world", chunks, "en")
    score = score_clip("hello world", chunks, "en")

    assert result[0]["substitutions"] == 0
    assert result[0]["insertions"] == 0
    assert sum(item["substitutions"] for item in result) == 1
    assert sum(item["substitutions"] + item["deletions"] + item["insertions"] for item in result) == (
        score["substitutions"] + score["deletions"] + score["insertions"]
    )

    inserted = chunk_errors(
        "hello world",
        [
            {"chunk_index": 3, "original_text": "extra"},
            {"chunk_index": 4, "original_text": "hello world"},
        ],
        "en",
    )
    assert inserted[0]["insertions"] == 1


def test_deletion_goes_to_previous_hypothesis_word_or_first_chunk():
    with_previous = chunk_errors(
        "alpha beta gamma",
        [
            {"chunk_index": 0, "original_text": "alpha"},
            {"chunk_index": 1, "original_text": "gamma"},
        ],
        "en",
    )
    assert sum(item["deletions"] for item in with_previous) == 1
    assert with_previous[0]["deletions"] == 1

    at_start = chunk_errors(
        "alpha beta",
        [{"chunk_index": 7, "original_text": "beta"}],
        "en",
    )
    assert at_start[0]["chunk_index"] == 7
    assert at_start[0]["deletions"] == 1

