import csv
import json

from fbsubs.eval.report import generate_report


def test_report_writes_tables_figures_and_keeps_missing_cells_empty(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    (run / "metrics.json").write_text(
        json.dumps({
            "languages": {
                "es": {
                    "wer_raw": 0.25,
                    "wer_corrected": 0.2,
                    "cer_raw": 0.1,
                    "n_clips": 2,
                    "n_ref_words": 200,
                    "n_chunks": 30,
                    "seconds": 300,
                }
            }
        }),
        encoding="utf-8",
    )
    latest = tmp_path / "latest"

    result = generate_report(run, latest)

    assert len(result["missing"]) > 0
    assert (run / "results.md").is_file()
    assert (run / "results.json").is_file()
    with (run / "results.csv").open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    spanish = next(row for row in rows if row["language"] == "es")
    assert spanish["wer_raw"] == "0.25"
    assert spanish["chrf"] == ""
    for name in (
        "wer_by_language.png",
        "delay_by_stage.png",
        "name_recall_before_after.png",
        "wer_vs_snr.png",
        "arabic_vs_others.png",
    ):
        assert (run / "figures" / name).is_file()
        assert (latest / "figures" / name).is_file()
