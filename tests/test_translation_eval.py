import csv

from fbsubs.eval.translation import (
    corpus_scores,
    manual_rating_sample,
    rating_summary,
)


def test_corpus_chrf_bleu_identical_and_different():
    identical = corpus_scores(["hello world"], ["hello world"])
    different = corpus_scores(["hello world"], ["goodbye"])

    assert identical["chrf"] > 99
    assert identical["bleu"] > 99
    assert different["chrf"] >= 0
    assert different["bleu"] >= 0


def test_manual_rating_sample_spreads_seeded_and_skips_empty(tmp_path):
    source = tmp_path / "ratings.csv"
    with source.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["clip_id", "text"])
        writer.writeheader()
        for clip in ("a", "b"):
            for index in range(3):
                writer.writerow({"clip_id": clip, "text": f"{clip}-{index}"})
        writer.writerow({"clip_id": "a", "text": ""})

    first = manual_rating_sample(source, 4, seed=42)
    second = manual_rating_sample(source, 4, seed=42)
    assert first == second
    assert len({row["clip_id"] for row in first}) == 2
    assert all(row["text"].strip() for row in first)
    assert len(first) == 4


def test_rating_summary_ignores_and_counts_blank_ratings(tmp_path):
    source = tmp_path / "rated.csv"
    source.write_text(
        "clip_id,rating\none,4\ntwo,\nthree,2\nfour,   \n",
        encoding="utf-8",
    )
    summary = rating_summary(source)

    assert summary["count"] == 4
    assert summary["rated_count"] == 2
    assert summary["blank_count"] == 2
    assert summary["mean"] == 3.0
