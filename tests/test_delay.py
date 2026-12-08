import json
import sqlite3
from datetime import datetime, timedelta, timezone

from fbsubs.eval.delay import display_lag, summarize_jsonl


def test_delay_summary_excludes_silent_and_groups_languages(tmp_path):
    path = tmp_path / "run.jsonl"
    rows = [
        {
            "lang": "es", "source": "file", "original_text": "gol",
            "asr_ms": 100, "correction_ms": 20, "translate_ms": 30,
            "restore_ms": 5, "processing_ms": 155, "delay_ms": 200,
            "true_delay_ms": 100, "rtf": 0.5, "audio_duration_s": 2,
        },
        {
            "lang": "es", "source": "file", "skipped_reason": "silence",
            "original_text": "", "asr_ms": 900, "delay_ms": 900,
            "true_delay_ms": 800, "rtf": 9.0,
        },
        {
            "lang": "fr", "source": "live", "original_text": "but",
            "asr_ms": 300, "correction_ms": 40, "translate_ms": 60,
            "restore_ms": 10, "processing_ms": 410, "delay_ms": 500,
            "true_delay_ms": 300, "rtf": 1.0, "audio_duration_s": 4,
        },
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    summary = summarize_jsonl(path)
    assert summary["n_chunks"] == 3
    assert summary["n_silent"] == 1
    assert summary["silent_share"] == 1 / 3
    assert summary["source_counts"] == {"file": 2, "live": 1}
    assert summary["by_language"]["es"]["n_chunks"] == 1
    assert summary["by_language"]["es"]["asr_ms"]["mean"] == 100
    assert summary["overall"]["rtf"]["mean"] == 0.75


def test_display_lag_from_temporary_store(tmp_path):
    database = tmp_path / "evaluation.sqlite"
    wall = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
    shown = wall + timedelta(seconds=2)
    with sqlite3.connect(database) as connection:
        connection.executescript(
            """
            CREATE TABLE subtitles (
                id INTEGER PRIMARY KEY,
                session_id TEXT,
                wall_time TEXT
            );
            CREATE TABLE cues (
                id INTEGER PRIMARY KEY,
                subtitle_id INTEGER,
                session_id TEXT,
                shown_at TEXT
            );
            """
        )
        connection.execute(
            "INSERT INTO subtitles (id, session_id, wall_time) VALUES (1, 's1', ?)",
            (wall.isoformat(),),
        )
        connection.execute(
            "INSERT INTO cues (subtitle_id, session_id, shown_at) VALUES (1, 's1', ?)",
            (shown.isoformat(),),
        )

    lag = display_lag(database, "s1")
    assert lag["count"] == 1
    assert lag["mean"] == 2000
