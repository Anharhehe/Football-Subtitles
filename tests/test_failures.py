import json

from fbsubs.eval.failures import scan_jsonl, scan_records


def test_scan_records_counts_categories_and_limits_examples():
    records = [
        {"category": "timeout", "message": "request timed out"},
        {"category": "timeout", "message": "second timeout"},
        {"category": "timeout", "message": "third timeout"},
        {"category": "timeout", "message": "fourth timeout"},
        {"category": "json_error", "message": "invalid json"},
    ]
    summary = scan_records(records)
    assert summary["counts"]["timeout"] == 4
    assert len(summary["examples"]["timeout"]) == 3
    assert summary["counts"]["json_error"] == 1


def test_scan_jsonl_handles_invalid_and_small_logs(tmp_path):
    path = tmp_path / "events.jsonl"
    path.write_text(
        "\n".join([
            json.dumps({"status": "failed", "error": "model load failed"}),
            "{bad json",
            json.dumps({"english_text": "", "skipped_reason": "empty output"}),
        ]),
        encoding="utf-8",
    )
    summary = scan_jsonl(path)
    assert summary["counts"]["model_load"] == 1
    assert summary["counts"]["json_error"] == 1
    assert summary["counts"]["empty_output"] == 1
