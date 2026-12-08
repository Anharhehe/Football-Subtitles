from contextlib import contextmanager
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import queue
import sqlite3
import threading
import uuid

from ..config import DB_PATH
from ..glossary import Glossary
from .tagger import tag_text


_SCHEMA = """
CREATE TABLE IF NOT EXISTS matches (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    setup_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    match_id TEXT NOT NULL REFERENCES matches(id),
    lang TEXT NOT NULL,
    source_type TEXT NOT NULL,
    source_name TEXT,
    status TEXT NOT NULL,
    started_at TEXT NOT NULL,
    ended_at TEXT,
    options_json TEXT NOT NULL DEFAULT '{}',
    stats_json TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS subtitles (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL,
    start_s REAL NOT NULL,
    end_s REAL NOT NULL,
    wall_time TEXT NOT NULL,
    original_text TEXT NOT NULL,
    corrected_text TEXT NOT NULL,
    english_text TEXT NOT NULL,
    tags TEXT NOT NULL DEFAULT '',
    asr_ms REAL,
    correction_ms REAL,
    translate_ms REAL,
    delay_ms REAL,
    true_delay_ms REAL
);

CREATE TABLE IF NOT EXISTS cues (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    subtitle_id INTEGER NOT NULL REFERENCES subtitles(id) ON DELETE CASCADE,
    session_id TEXT NOT NULL,
    cue_index INTEGER NOT NULL,
    start_s REAL NOT NULL,
    end_s REAL NOT NULL,
    text TEXT NOT NULL,
    shown_at TEXT
);

CREATE TABLE IF NOT EXISTS facts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    match_id TEXT NOT NULL,
    text TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS qa_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    asked_at TEXT NOT NULL,
    question TEXT NOT NULL,
    answer TEXT NOT NULL,
    found INTEGER NOT NULL,
    mode TEXT NOT NULL,
    citations_json TEXT,
    latency_ms REAL
);

CREATE VIRTUAL TABLE IF NOT EXISTS subtitles_fts USING fts5(
    english_text,
    corrected_text,
    tags,
    content='subtitles',
    content_rowid='id',
    tokenize='unicode61 remove_diacritics 2'
);

CREATE TRIGGER IF NOT EXISTS subtitles_ai AFTER INSERT ON subtitles BEGIN
    INSERT INTO subtitles_fts(rowid, english_text, corrected_text, tags)
    VALUES (new.id, new.english_text, new.corrected_text, new.tags);
END;

CREATE TRIGGER IF NOT EXISTS subtitles_ad AFTER DELETE ON subtitles BEGIN
    INSERT INTO subtitles_fts(subtitles_fts, rowid, english_text, corrected_text, tags)
    VALUES ('delete', old.id, old.english_text, old.corrected_text, old.tags);
END;

CREATE TRIGGER IF NOT EXISTS subtitles_au AFTER UPDATE ON subtitles BEGIN
    INSERT INTO subtitles_fts(subtitles_fts, rowid, english_text, corrected_text, tags)
    VALUES ('delete', old.id, old.english_text, old.corrected_text, old.tags);
    INSERT INTO subtitles_fts(rowid, english_text, corrected_text, tags)
    VALUES (new.id, new.english_text, new.corrected_text, new.tags);
END;

CREATE VIRTUAL TABLE IF NOT EXISTS facts_fts USING fts5(
    text,
    content='facts',
    content_rowid='id',
    tokenize='unicode61 remove_diacritics 2'
);

CREATE TRIGGER IF NOT EXISTS facts_ai AFTER INSERT ON facts BEGIN
    INSERT INTO facts_fts(rowid, text)
    VALUES (new.id, new.text);
END;

CREATE TRIGGER IF NOT EXISTS facts_ad AFTER DELETE ON facts BEGIN
    INSERT INTO facts_fts(facts_fts, rowid, text)
    VALUES ('delete', old.id, old.text);
END;

CREATE TRIGGER IF NOT EXISTS facts_au AFTER UPDATE ON facts BEGIN
    INSERT INTO facts_fts(facts_fts, rowid, text)
    VALUES ('delete', old.id, old.text);
    INSERT INTO facts_fts(rowid, text)
    VALUES (new.id, new.text);
END;

CREATE INDEX IF NOT EXISTS idx_sub_time ON subtitles(session_id, start_s);
"""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _field(value, name, default=None):
    if isinstance(value, dict):
        return value.get(name, default)
    return getattr(value, name, default)


def _match_facts(setup: dict) -> list[str]:
    facts = []
    home = setup.get("home_team")
    away = setup.get("away_team")
    if home:
        facts.append(f"Home team: {home}.")
    if away:
        facts.append(f"Away team: {away}.")

    positions = {
        "gk": "goalkeeper",
        "rb": "defender",
        "cb": "defender",
        "lb": "defender",
        "rwb": "defender",
        "lwb": "defender",
        "dm": "midfielder",
        "cm": "midfielder",
        "am": "midfielder",
        "rm": "midfielder",
        "lm": "midfielder",
        "rw": "forward",
        "lw": "forward",
        "fw": "forward",
        "st": "striker",
    }
    for player in setup.get("players", []):
        if not player.get("name"):
            continue
        details = []
        number = player.get("number")
        if number is not None:
            details.append(f"number {number}")
        position = player.get("position")
        if position:
            details.append(positions.get(str(position).lower(), str(position)))
        team = player.get("team")
        if team:
            details.append(f"team {team}")
        suffix = f", {', '.join(details)}" if details else ""
        facts.append(f"Player: {player['name']}{suffix}.")

    referee = setup.get("referee")
    if referee:
        facts.append(f"Referee: {referee}.")
    for staff_member in setup.get("staff", []):
        if staff_member:
            facts.append(f"Staff member: {staff_member}.")
    return facts


class TranscriptStore:
    """SQLite persistence; every operation owns and closes its connection."""

    def __init__(self, db_path=DB_PATH, glossary=None):
        self.db_path = str(db_path)
        self.glossary = glossary if glossary is not None else Glossary.load()
        self._uri = False
        self._anchor = None

        if self.db_path == ":memory:":
            self.db_path = f"file:fbsubs-{uuid.uuid4().hex}?mode=memory&cache=shared"
            self._uri = True
            self._anchor = self._connect()
            self._initialize(self._anchor)
        else:
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
            connection = self._connect()
            try:
                self._initialize(connection)
            finally:
                connection.close()

    def _connect(self):
        connection = sqlite3.connect(
            self.db_path,
            timeout=5.0,
            uri=self._uri,
        )
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 5000")
        return connection

    def _initialize(self, connection):
        connection.execute("PRAGMA journal_mode = WAL")
        connection.executescript(_SCHEMA)
        cue_columns = {
            row["name"] for row in connection.execute("PRAGMA table_info(cues)")
        }
        if "shown_at" not in cue_columns:
            connection.execute("ALTER TABLE cues ADD COLUMN shown_at TEXT")
        connection.commit()

    @contextmanager
    def _connection(self):
        connection = self._connect()
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def close(self):
        if self._anchor is not None:
            self._anchor.close()
            self._anchor = None

    def create_match(self, setup) -> str:
        if hasattr(setup, "to_dict"):
            setup_data = setup.to_dict()
        elif isinstance(setup, dict):
            setup_data = setup
        else:
            raise TypeError("setup must be a mapping or provide to_dict()")

        home = setup_data.get("home_team", "")
        away = setup_data.get("away_team", "")
        match_id = uuid.uuid4().hex
        created_at = _utc_now()
        name = " vs ".join(team for team in (home, away) if team)
        with self._connection() as connection:
            connection.execute(
                "INSERT INTO matches (id, name, setup_json, created_at) VALUES (?, ?, ?, ?)",
                (
                    match_id,
                    name,
                    json.dumps(setup_data, ensure_ascii=False),
                    created_at,
                ),
            )
            for fact in _match_facts(setup_data):
                connection.execute(
                    "INSERT INTO facts (match_id, text) VALUES (?, ?)",
                    (match_id, fact),
                )
        return match_id

    def get_match(self, match_id: str) -> dict | None:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT id, name, setup_json, created_at FROM matches WHERE id = ?",
                (match_id,),
            ).fetchone()
        if row is None:
            return None
        return {
            "id": row["id"],
            "name": row["name"],
            "setup": json.loads(row["setup_json"]),
            "created_at": row["created_at"],
        }

    def create_session(
        self,
        match_id: str,
        lang: str,
        source_type: str,
        source_name: str | None = None,
        options: dict | None = None,
        session_id: str | None = None,
    ) -> str:
        session_id = session_id or uuid.uuid4().hex
        with self._connection() as connection:
            connection.execute(
                """
                INSERT INTO sessions (
                    id, match_id, lang, source_type, source_name, status,
                    started_at, options_json
                ) VALUES (?, ?, ?, ?, ?, 'running', ?, ?)
                """,
                (
                    session_id,
                    match_id,
                    lang,
                    source_type,
                    source_name,
                    _utc_now(),
                    json.dumps(options or {}, ensure_ascii=False),
                ),
            )
        return session_id

    def end_session(self, session_id: str, status: str, stats=None) -> None:
        with self._connection() as connection:
            cursor = connection.execute(
                """
                UPDATE sessions
                SET status = ?, ended_at = ?, stats_json = ?
                WHERE id = ?
                """,
                (
                    status,
                    _utc_now(),
                    json.dumps(stats or {}, ensure_ascii=False),
                    session_id,
                ),
            )
            if cursor.rowcount != 1:
                raise KeyError(f"Unknown session: {session_id}")

    def list_sessions(self) -> list[dict]:
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT s.id, s.match_id, m.name AS match_name, s.lang,
                       s.source_type, s.source_name, s.status, s.started_at,
                       s.ended_at, s.options_json, s.stats_json,
                       COUNT(t.id) AS subtitle_count
                FROM sessions AS s
                LEFT JOIN matches AS m ON m.id = s.match_id
                LEFT JOIN subtitles AS t ON t.session_id = s.id
                GROUP BY s.id
                ORDER BY s.started_at DESC
                """
            ).fetchall()
        sessions = []
        for row in rows:
            item = dict(row)
            item["options"] = json.loads(item.pop("options_json"))
            item["stats"] = json.loads(item.pop("stats_json"))
            sessions.append(item)
        return sessions

    def add_subtitle(self, session_id: str, record, cues=None) -> int:
        start_s = _field(record, "start_s")
        end_s = _field(record, "end_s")
        try:
            start_s = float(start_s)
            end_s = float(end_s)
        except (TypeError, ValueError) as error:
            raise ValueError("subtitle start_s and end_s must be numeric") from error
        if not math.isfinite(start_s) or not math.isfinite(end_s) or end_s < start_s:
            raise ValueError("subtitle timestamps must be finite and end_s >= start_s")

        original_text = str(_field(record, "original_text", "") or "")
        corrected_text = str(_field(record, "corrected_text", "") or "")
        english_text = str(_field(record, "english_text", "") or "")
        if not any((original_text, corrected_text, english_text)):
            raise ValueError("cannot store a subtitle without text")
        lang = str(_field(record, "lang", "") or "")
        if not lang:
            raise ValueError("subtitle lang is required")
        chunk_index = int(_field(record, "chunk_index", 0))
        wall_time = _field(record, "wall_time") or _utc_now()
        if isinstance(wall_time, datetime):
            wall_time = wall_time.isoformat()
        tags = " ".join(
            tag_text(english_text, corrected_text or original_text, lang, self.glossary)
        )

        with self._connection() as connection:
            cursor = connection.execute(
                """
                INSERT INTO subtitles (
                    session_id, chunk_index, start_s, end_s, wall_time,
                    original_text, corrected_text, english_text, tags, asr_ms,
                    correction_ms, translate_ms, delay_ms, true_delay_ms
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    chunk_index,
                    start_s,
                    end_s,
                    wall_time,
                    original_text,
                    corrected_text,
                    english_text,
                    tags,
                    _field(record, "asr_ms"),
                    _field(record, "correction_ms"),
                    _field(record, "translate_ms"),
                    _field(record, "delay_ms"),
                    _field(record, "true_delay_ms"),
                ),
            )
            subtitle_id = cursor.lastrowid
            for cue_index, cue in enumerate(cues or []):
                cue_start = float(_field(cue, "start_s"))
                cue_end = float(_field(cue, "end_s"))
                if (
                    not math.isfinite(cue_start)
                    or not math.isfinite(cue_end)
                    or cue_end < cue_start
                ):
                    raise ValueError("cue timestamps must be finite and end_s >= start_s")
                lines = _field(cue, "text_lines", [])
                if isinstance(lines, str):
                    cue_text = lines
                else:
                    cue_text = "\n".join(str(line) for line in lines)
                connection.execute(
                    """
                    INSERT INTO cues (
                        subtitle_id, session_id, cue_index, start_s, end_s, text
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (subtitle_id, session_id, cue_index, cue_start, cue_end, cue_text),
                )
        return subtitle_id

    def get_subtitles(self, session_id: str, since_id: int = 0) -> list[dict]:
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT id, session_id, chunk_index, start_s, end_s, wall_time,
                       original_text, corrected_text, english_text, tags, asr_ms,
                       correction_ms, translate_ms, delay_ms, true_delay_ms
                FROM subtitles
                WHERE session_id = ? AND id > ?
                ORDER BY id
                """,
                (session_id, int(since_id)),
            ).fetchall()
        return [dict(row) for row in rows]

    def get_cues(self, session_id: str) -> list[dict]:
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT id, subtitle_id, session_id, cue_index, start_s, end_s,
                       text, shown_at
                FROM cues
                WHERE session_id = ?
                ORDER BY start_s, id
                """,
                (session_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def mark_cues_shown(self, session_id: str, start_s: float, end_s: float, shown_at=None):
        shown_at = shown_at or datetime.now(timezone.utc).isoformat(timespec="microseconds")
        with self._connection() as connection:
            connection.execute(
                """
                UPDATE cues
                SET shown_at = ?
                WHERE session_id = ? AND start_s < ? AND end_s > ?
                """,
                (shown_at, session_id, float(end_s), float(start_s)),
            )

    def search(self, session_id: str, fts_query: str, limit: int = 12) -> list[dict]:
        if not fts_query or not fts_query.strip():
            return []
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT s.*, bm25(subtitles_fts) AS score
                FROM subtitles_fts
                JOIN subtitles AS s ON s.id = subtitles_fts.rowid
                WHERE subtitles_fts MATCH ? AND s.session_id = ?
                ORDER BY score
                LIMIT ?
                """,
                (fts_query, session_id, max(1, int(limit))),
            ).fetchall()
        return [dict(row) for row in rows]

    def get_tagged(
        self,
        session_id: str,
        tags: list[str] | tuple[str, ...],
        order: str = "asc",
        limit: int = 200,
    ) -> list[dict]:
        normalized_tags = [str(tag).strip().lower() for tag in tags if str(tag).strip()]
        if not normalized_tags:
            return []
        order_sql = order.upper()
        if order_sql not in {"ASC", "DESC"}:
            raise ValueError("order must be 'asc' or 'desc'")
        predicates = " OR ".join(
            "instr(' ' || tags || ' ', ' ' || ? || ' ') > 0"
            for _ in normalized_tags
        )
        parameters = [session_id, *normalized_tags, max(1, int(limit))]
        with self._connection() as connection:
            rows = connection.execute(
                f"""
                SELECT id, session_id, chunk_index, start_s, end_s, wall_time,
                       original_text, corrected_text, english_text, tags, asr_ms,
                       correction_ms, translate_ms, delay_ms, true_delay_ms
                FROM subtitles
                WHERE session_id = ? AND ({predicates})
                ORDER BY start_s {order_sql}, id {order_sql}
                LIMIT ?
                """,
                parameters,
            ).fetchall()
        return [dict(row) for row in rows]

    def coverage_s(self, session_id: str) -> float:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT COALESCE(MAX(end_s), 0.0) AS coverage FROM subtitles WHERE session_id = ?",
                (session_id,),
            ).fetchone()
        return float(row["coverage"])

    def add_facts(self, match_id: str, facts) -> list[int]:
        if isinstance(facts, (str, dict)):
            facts = [facts]
        inserted_ids = []
        with self._connection() as connection:
            for fact in facts:
                text = fact if isinstance(fact, str) else str(_field(fact, "text", "") or "")
                if not text.strip():
                    continue
                cursor = connection.execute(
                    "INSERT INTO facts (match_id, text) VALUES (?, ?)",
                    (match_id, text),
                )
                inserted_ids.append(cursor.lastrowid)
        return inserted_ids

    def search_facts(self, match_id: str, fts_query: str, limit: int = 6) -> list[dict]:
        if not fts_query or not fts_query.strip():
            return []
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT f.*, bm25(facts_fts) AS score
                FROM facts_fts
                JOIN facts AS f ON f.id = facts_fts.rowid
                WHERE facts_fts MATCH ? AND f.match_id = ?
                ORDER BY score
                LIMIT ?
                """,
                (fts_query, match_id, max(1, int(limit))),
            ).fetchall()
        return [dict(row) for row in rows]

    def log_qa(
        self,
        session_id: str,
        question: str,
        answer: str,
        found: bool = False,
        mode: str = "gate",
        citations=None,
        latency_ms: float | None = None,
    ) -> int:
        with self._connection() as connection:
            cursor = connection.execute(
                """
                INSERT INTO qa_log (
                    session_id, asked_at, question, answer, found, mode,
                    citations_json, latency_ms
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    _utc_now(),
                    question,
                    answer,
                    int(found),
                    mode,
                    json.dumps(citations, ensure_ascii=False) if citations is not None else None,
                    latency_ms,
                ),
            )
        return cursor.lastrowid


class TranscriptWriter:
    """A single asynchronous writer keeps SQLite work off the subtitle path."""

    _STOP = object()

    def __init__(self, store: TranscriptStore):
        self.store = store
        self._queue = queue.Queue()
        self._errors = queue.Queue()
        self._closing = False
        self._thread = threading.Thread(
            target=self._run, name="fbsubs-transcript-writer", daemon=True
        )
        self._thread.start()

    def submit(self, session_id: str, record, cues=None, on_written=None) -> None:
        if self._closing:
            raise RuntimeError("transcript writer is closed")
        self._raise_error()
        self._queue.put_nowait(("subtitle", session_id, record, cues, on_written))

    def mark_cues_shown(self, session_id: str, start_s: float, end_s: float) -> None:
        if self._closing:
            raise RuntimeError("transcript writer is closed")
        self._raise_error()
        shown_at = datetime.now(timezone.utc).isoformat(timespec="microseconds")
        self._queue.put_nowait(
            ("shown_at", session_id, start_s, end_s, shown_at)
        )

    enqueue = submit

    def flush(self) -> None:
        self._queue.join()
        self._raise_error()

    def close(self, timeout: float | None = 5.0) -> None:
        if not self._closing:
            self._closing = True
            self._queue.put_nowait(self._STOP)
        self._thread.join(timeout)
        if self._thread.is_alive():
            raise TimeoutError("transcript writer did not stop before timeout")
        self._raise_error()

    def _raise_error(self):
        try:
            error = self._errors.get_nowait()
        except queue.Empty:
            return
        raise RuntimeError("transcript writer failed") from error

    def _run(self):
        while True:
            item = self._queue.get()
            try:
                if item is self._STOP:
                    return
                action, *payload = item
                if action == "subtitle":
                    session_id, record, cues, on_written = payload
                    subtitle_id = self.store.add_subtitle(session_id, record, cues)
                    if on_written is not None:
                        on_written(subtitle_id)
                elif action == "shown_at":
                    self.store.mark_cues_shown(*payload)
            except Exception as error:
                self._errors.put(error)
            finally:
                self._queue.task_done()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
