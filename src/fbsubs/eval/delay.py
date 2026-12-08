import json
import sqlite3
import statistics
from datetime import datetime
from pathlib import Path
from typing import Iterable, Mapping


METRIC_FIELDS = (
    "asr_ms", "correction_ms", "translate_ms", "restore_ms",
    "processing_ms", "delay_ms", "true_delay_ms",
)


def _number(row: Mapping, name: str, default: float = 0.0) -> float:
    try:
        value = row.get(name, default)
        return float(value) if value is not None else default
    except (TypeError, ValueError):
        return default


def _stats(values: Iterable[float]) -> dict:
    data = [float(value) for value in values]
    if not data:
        return {"mean": 0.0, "median": 0.0, "p95": 0.0, "max": 0.0}
    return {
        "mean": float(statistics.mean(data)),
        "median": float(statistics.median(data)),
        "p95": float(_percentile(data, 95)),
        "max": float(max(data)),
    }


def _percentile(values: list[float], percentile: float) -> float:
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * percentile / 100.0
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def read_jsonl(path: str | Path) -> list[dict]:
    rows = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(value, Mapping):
                rows.append(dict(value))
    return rows


load_jsonl = read_jsonl


def _is_silent(row: Mapping) -> bool:
    reason = str(row.get("skipped_reason", "")).strip().lower()
    text = " ".join(str(row.get(field, "") or "") for field in ("original_text", "corrected_text", "english_text")).strip()
    return reason == "silence" or bool(row.get("silent", False)) or not text


def viewer_delay_ms(row: Mapping) -> float:
    """Viewer-facing delay: true processing delay plus the chunk buffering midpoint."""
    true_delay = _number(row, "true_delay_ms")
    duration = _number(row, "audio_duration_s")
    if "viewer_delay_ms" in row:
        try:
            return max(0.0, float(row["viewer_delay_ms"]))
        except (TypeError, ValueError):
            pass
    return max(0.0, true_delay + duration * 500.0)


def summarize_jsonl(path: str | Path) -> dict:
    rows = read_jsonl(path)
    by_language: dict[str, list[dict]] = {}
    sources: dict[str, int] = {}
    silent = 0
    non_silent: list[dict] = []

    for row in rows:
        lang = str(row.get("lang", row.get("language", "unknown")) or "unknown").lower()
        source = str(row.get("source", "unknown") or "unknown").lower()
        sources[source] = sources.get(source, 0) + 1
        by_language.setdefault(lang, [])
        by_language[lang].append(row)
        if _is_silent(row):
            silent += 1
        else:
            non_silent.append(row)

    def summarize(rows_for_metrics: list[dict]) -> dict:
        summary = {"n_chunks": len(rows_for_metrics), "n_silent": sum(_is_silent(r) for r in rows_for_metrics)}
        summary["silent_share"] = summary["n_silent"] / len(rows_for_metrics) if rows_for_metrics else 0.0
        for field in METRIC_FIELDS:
            summary[field] = _stats([_number(row, field) for row in rows_for_metrics])
        rtfs = [_number(row, "rtf") for row in rows_for_metrics if "rtf" in row]
        summary["rtf"] = _stats(rtfs) if rtfs else _stats([])
        summary["mean_rtf"] = summary["rtf"]["mean"]
        summary["viewer_delay_ms"] = _stats([viewer_delay_ms(row) for row in rows_for_metrics])
        return summary

    # Silence rows must not contaminate stage/delay/RTF distributions.
    result = {
        "n_chunks": len(rows),
        "n_non_silent": len(non_silent),
        "n_silent": silent,
        "silent_share": silent / len(rows) if rows else 0.0,
        "sources": dict(sorted(sources.items())),
        "source_counts": dict(sorted(sources.items())),
        "overall": summarize(non_silent),
        "by_language": {
            lang: summarize([row for row in group if not _is_silent(row)])
            for lang, group in sorted(by_language.items())
        },
    }
    result["languages"] = result["by_language"]
    return result


summarize_delay = summarize_jsonl
analyze_delay = summarize_jsonl
summarize_delay_jsonl = summarize_jsonl


def _parse_time(value: str) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        if parsed.tzinfo is not None:
            from datetime import timezone
            parsed = parsed.astimezone(timezone.utc).replace(tzinfo=None)
        return parsed
    except (TypeError, ValueError):
        return None


def display_lag(db_path: str | Path, session_id: str | None = None) -> dict:
    """Calculate shown cue minus subtitle wall time from the TranscriptStore schema."""
    database = Path(db_path)
    if not database.is_file():
        return {"n": 0, "count": 0, "mean": 0.0, "median": 0.0, "p95": 0.0, "max": 0.0}
    lags = []
    with sqlite3.connect(database) as connection:
        connection.row_factory = sqlite3.Row
        has_shown = "shown_at" in {row["name"] for row in connection.execute("PRAGMA table_info(cues)").fetchall()}
        if not has_shown:
            return {"n": 0, "count": 0, "mean": 0.0, "median": 0.0, "p95": 0.0, "max": 0.0}
        query = """
            SELECT s.wall_time, c.shown_at
            FROM cues c JOIN subtitles s ON s.id = c.subtitle_id
            WHERE c.shown_at IS NOT NULL
        """
        params = ()
        if session_id:
            query += " AND c.session_id = ?"
            params = (session_id,)
        for row in connection.execute(query, params):
            shown = _parse_time(row["shown_at"])
            wall = _parse_time(row["wall_time"])
            if shown and wall:
                lag = (shown - wall).total_seconds() * 1000.0
                if lag >= 0:
                    lags.append(lag)
    stats = _stats(lags)
    stats["n"] = len(lags)
    stats["count"] = len(lags)
    return stats


calculate_display_lag = display_lag
