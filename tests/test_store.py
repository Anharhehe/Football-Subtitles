from concurrent.futures import ThreadPoolExecutor
import sqlite3
from datetime import datetime
from types import SimpleNamespace

import pytest

from fbsubs.server.store import TranscriptStore, TranscriptWriter


def _create_store(tmp_path):
    store = TranscriptStore(tmp_path / "transcript.sqlite")
    match_id = store.create_match({
        "home_team": "Liverpool",
        "away_team": "Real Madrid",
        "players": [{
            "name": "Mohamed Salah",
            "team": "Liverpool",
            "number": 11,
            "position": "RW",
        }],
    })
    session_id = store.create_session(match_id, "es", "file", "match.mp4")
    return store, match_id, session_id


def _record(index=0):
    return SimpleNamespace(
        chunk_index=index,
        lang="es",
        start_s=float(index * 2),
        end_s=float(index * 2 + 2),
        original_text="Vinícius marca gol",
        corrected_text="Vinícius marca gol",
        english_text="Vinícius scores a goal",
        wall_time=None,
    )


def test_store_roundtrip_fts_tags_and_session_stats(tmp_path):
    store, match_id, session_id = _create_store(tmp_path)
    match = store.get_match(match_id)
    assert match["name"] == "Liverpool vs Real Madrid"
    assert match["setup"]["away_team"] == "Real Madrid"
    assert store.search_facts(match_id, "number 11")[0]["text"] == (
        "Player: Mohamed Salah, number 11, forward, team Liverpool."
    )

    subtitle_id = store.add_subtitle(
        session_id,
        _record(),
        [SimpleNamespace(text_lines=["Vinícius scores"], start_s=0.0, end_s=2.0)],
    )
    rows = store.get_subtitles(session_id)
    assert rows[0]["id"] == subtitle_id
    assert "goal" in rows[0]["tags"].split()
    assert store.get_cues(session_id)[0]["text"] == "Vinícius scores"
    assert store.search(session_id, "Vinicius")
    assert store.search(session_id, "marca")
    assert store.get_tagged(session_id, ["goal"])[0]["id"] == subtitle_id
    assert store.coverage_s(session_id) == 2.0
    assert store.list_sessions()[0]["subtitle_count"] == 1

    store.end_session(session_id, "complete", {"chunks": 1})
    session = store.list_sessions()[0]
    assert session["status"] == "complete"
    assert session["stats"] == {"chunks": 1}
    qa_id = store.log_qa(
        session_id,
        "Who scored?",
        "Vinícius scored.",
        found=True,
        mode="extractive",
        citations=[{"id": subtitle_id}],
        latency_ms=3.0,
    )
    with store._connection() as connection:
        qa_log = connection.execute(
            "SELECT id, found, mode FROM qa_log WHERE id = ?", (qa_id,)
        ).fetchone()
    assert tuple(qa_log) == (qa_id, 1, "extractive")


def test_fts_triggers_follow_subtitle_update_and_delete(tmp_path):
    store, _, session_id = _create_store(tmp_path)
    subtitle_id = store.add_subtitle(session_id, _record())
    assert store.search(session_id, "Vinicius")

    with sqlite3.connect(store.db_path) as connection:
        connection.execute(
            """
            UPDATE subtitles
            SET original_text = 'updated source',
                corrected_text = 'updated phrase',
                english_text = 'updated english'
            WHERE id = ?
            """,
            (subtitle_id,),
        )
    assert store.search(session_id, "updated")
    assert not store.search(session_id, "Vinicius")

    with sqlite3.connect(store.db_path) as connection:
        connection.execute("DELETE FROM subtitles WHERE id = ?", (subtitle_id,))
    assert not store.search(session_id, "updated")


def test_facts_fts_and_required_timestamps(tmp_path):
    store, match_id, session_id = _create_store(tmp_path)
    fact_ids = store.add_facts(
        match_id,
        [{"text": "Benzema scored twice", "source": "match report", "tag": "goal"}],
    )
    assert len(fact_ids) == 1
    assert store.search_facts(match_id, "Benzema")[0]["text"] == "Benzema scored twice"

    connection = store._connect()
    try:
        assert connection.execute("PRAGMA foreign_keys").fetchone()[0] == 1
        assert connection.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"
        with pytest.raises(sqlite3.IntegrityError):
            connection.execute(
                "INSERT INTO subtitles (session_id, chunk_index) VALUES (?, ?)",
                (session_id, 0),
            )
    finally:
        connection.close()


def test_cue_display_timestamp_and_legacy_migration(tmp_path):
    database = tmp_path / "legacy.sqlite"
    with sqlite3.connect(database) as connection:
        connection.execute(
            """
            CREATE TABLE cues (
                id INTEGER PRIMARY KEY,
                subtitle_id INTEGER NOT NULL,
                session_id TEXT NOT NULL,
                cue_index INTEGER NOT NULL,
                start_s REAL NOT NULL,
                end_s REAL NOT NULL,
                text TEXT NOT NULL
            )
            """
        )
        connection.execute(
            """
            INSERT INTO cues
                (subtitle_id, session_id, cue_index, start_s, end_s, text)
            VALUES (1, 'old-session', 0, 0.0, 2.0, 'saved cue')
            """
        )

    store = TranscriptStore(database)
    with store._connection() as connection:
        columns = {
            row["name"] for row in connection.execute("PRAGMA table_info(cues)")
        }
    assert "shown_at" in columns
    assert store.get_cues("old-session")[0]["text"] == "saved cue"

    store.mark_cues_shown("old-session", 0.0, 2.0)
    cue = store.get_cues("old-session")[0]
    assert cue["shown_at"] is not None
    assert "." in cue["shown_at"]
    assert datetime.fromisoformat(cue["shown_at"]).microsecond >= 0
    assert len(cue["shown_at"].split(".", 1)[1].split("+", 1)[0]) == 6


def test_writer_queues_cue_display_timestamp(tmp_path):
    store, _, session_id = _create_store(tmp_path)
    cues = [SimpleNamespace(text_lines=["Visible"], start_s=0.0, end_s=2.0)]
    with TranscriptWriter(store) as writer:
        writer.submit(session_id, _record(), cues)
        writer.mark_cues_shown(session_id, 0.0, 2.0)
        writer.flush()

    assert store.get_cues(session_id)[0]["shown_at"] is not None


def test_writer_commits_asynchronously_and_reports_failures(tmp_path):
    store, _, session_id = _create_store(tmp_path)
    written = []
    with TranscriptWriter(store) as writer:
        writer.submit(session_id, _record(), on_written=written.append)
        writer.flush()
    assert len(store.get_subtitles(session_id)) == 1
    assert written == [store.get_subtitles(session_id)[0]["id"]]

    writer = TranscriptWriter(store)
    writer.submit("missing-session", _record())
    with pytest.raises(RuntimeError, match="writer failed"):
        writer.flush()
    writer.close()


def test_writer_and_readers_share_wal_database_without_locks(tmp_path):
    store, _, session_id = _create_store(tmp_path)
    writer = TranscriptWriter(store)
    with ThreadPoolExecutor(max_workers=2) as pool:
        submit_future = pool.submit(
            lambda: [writer.submit(session_id, _record(index)) for index in range(25)]
        )
        read_future = pool.submit(
            lambda: [store.get_subtitles(session_id) for _ in range(25)]
        )
        submit_future.result()
        read_future.result()
    writer.flush()
    writer.close()
    assert len(store.get_subtitles(session_id)) == 25
