from fbsubs.eval.names import (
    contains_name,
    count_name_mentions,
    evaluate_clip_names,
    match_name_mentions,
)


def test_hand_made_name_precision_recall_and_duplicates():
    result = match_name_mentions(
        "Benzema passed. Benzema scored.",
        "Benzema Benzema Mbappe",
        ["Benzema", "Mbappe"],
        "fr",
    )
    assert result["true_positives"] == 2
    assert result["reference_mentions"] == 2
    assert result["hypothesis_mentions"] == 3
    assert result["precision"] == 2 / 3
    assert result["recall"] == 1.0


def test_duplicate_mentions_are_not_double_matched():
    result = match_name_mentions("Tomas Tomas", "Tomas", ["Tomas"], "es")
    assert result["tp"] == 1
    assert result["fn"] == 1
    assert result["fp"] == 0


def test_clip_name_counts_and_whole_word_matching():
    assert contains_name("Vinicius Junior", "Junior", "es")
    assert not contains_name("Garnacho", "Nacho", "es")
    assert count_name_mentions("Salah, Salah!", "Salah", "ar") == 2
    result = evaluate_clip_names(
        "Salah scored",
        [{"corrected_text": "Salah scored; Salah scored"}],
        ["Salah"],
        "ar",
    )
    assert result["true_positives"] == 1
    assert result["false_positives"] == 1
