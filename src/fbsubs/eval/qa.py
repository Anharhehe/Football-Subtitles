"""Evaluate transcript-grounded questions against timestamped subtitles."""

from __future__ import annotations

import json
import math
import statistics
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .normalize import normalize
from ..server.rag import answer_question
from ..server.store import TranscriptStore


def load_test_cases(path: str | Path) -> list[dict[str, Any]]:
    """Read one question case per JSONL line; malformed lines are reported."""
    cases = []
    with Path(path).expanduser().open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                case = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"invalid QA JSONL at line {line_number}: {error}") from error
            if not isinstance(case, Mapping):
                raise ValueError(f"QA case at line {line_number} must be a JSON object")
            cases.append(dict(case))
    if not cases:
        raise ValueError(f"no QA cases found in {path}")
    return cases


def _read_transcript(source: Any) -> list[dict[str, Any]]:
    if isinstance(source, (str, Path)):
        path = Path(source).expanduser()
        if path.suffix.lower() == ".jsonl":
            records = []
            with path.open("r", encoding="utf-8") as handle:
                for line_number, line in enumerate(handle, 1):
                    if not line.strip():
                        continue
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError as error:
                        raise ValueError(
                            f"invalid transcript JSONL at line {line_number}: {error}"
                        ) from error
                    if isinstance(record, Mapping):
                        records.append(dict(record))
            return _transcript_records(records)
        with path.open("r", encoding="utf-8") as handle:
            return _transcript_records(json.load(handle))
    if isinstance(source, Mapping):
        return _transcript_records(source)
    if isinstance(source, Sequence) and not isinstance(source, (str, bytes)):
        return _transcript_records(source)
    subtitles = getattr(source, "subtitles", None)
    if subtitles is not None:
        return _transcript_records(subtitles)
    raise TypeError("transcript must be a JSON/JSONL path, mapping, or sequence of subtitle rows")


def _transcript_records(value: Any) -> list[dict[str, Any]]:
    if isinstance(value, Mapping):
        for key in ("subtitles", "transcript", "rows", "records"):
            candidate = value.get(key)
            if isinstance(candidate, (Mapping, list, tuple)):
                return _transcript_records(candidate)
        if value.get("record_type") in {"summary", "error"}:
            return []
        return [dict(value)]
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        rows = []
        for item in value:
            if isinstance(item, Mapping):
                if item.get("record_type") not in {"summary", "error"}:
                    rows.append(dict(item))
            elif hasattr(item, "__dict__"):
                rows.append(dict(vars(item)))
        return rows
    raise ValueError("transcript JSON must contain a subtitle object or list of subtitle objects")


def _case_value(case: Mapping[str, Any], names: Sequence[str], default=None):
    for name in names:
        if name in case:
            return case[name]
    return default


def _prepare_case(case: Mapping[str, Any], index: int) -> dict[str, Any]:
    question = _case_value(case, ("question", "query"))
    if not isinstance(question, str) or not question.strip():
        raise ValueError(f"QA case {index} has no non-empty question")
    ask_at = _case_value(case, ("ask_at_s", "at_s", "timestamp_s"))
    try:
        ask_at_s = float(ask_at)
    except (TypeError, ValueError) as error:
        raise ValueError(f"QA case {index} must include numeric ask_at_s") from error
    if not math.isfinite(ask_at_s) or ask_at_s < 0:
        raise ValueError(f"QA case {index} ask_at_s must be finite and non-negative")
    expected_found = _case_value(case, ("expected_found", "should_find", "found"))
    if not isinstance(expected_found, bool):
        raise ValueError(f"QA case {index} must include boolean expected_found")
    expected_answer = _case_value(
        case, ("expected_answer", "reference_answer", "answer_text")
    )
    return {
        "question": question.strip(),
        "ask_at_s": ask_at_s,
        "expected_found": expected_found,
        "expected_answer": str(expected_answer).strip() if expected_answer is not None else None,
    }


def _answer_dict(answer: Any) -> dict[str, Any]:
    if hasattr(answer, "to_dict"):
        return answer.to_dict()
    if isinstance(answer, Mapping):
        return dict(answer)
    return {
        "answer": str(getattr(answer, "answer", "")),
        "found": bool(getattr(answer, "found", False)),
        "mode": str(getattr(answer, "mode", "unknown")),
        "citations": list(getattr(answer, "citations", []) or []),
        "latency_ms": float(getattr(answer, "latency_ms", 0.0)),
        "covers_s": float(getattr(answer, "covers_s", 0.0)),
    }


def _citation_checks(
    citations: Sequence[Any],
    stored_by_id: Mapping[int, Mapping[str, Any]],
    ask_at_s: float,
) -> tuple[bool, bool]:
    valid = True
    time_valid = True
    for citation in citations:
        if not isinstance(citation, Mapping):
            valid = time_valid = False
            continue
        try:
            stored = stored_by_id.get(int(citation.get("id")))
            start_s = float(citation.get("start_s"))
            end_s = float(citation.get("end_s"))
        except (TypeError, ValueError):
            stored = None
            start_s = end_s = float("nan")
        if stored is None or not (
            math.isfinite(start_s)
            and math.isfinite(end_s)
            and math.isclose(start_s, float(stored["start_s"]), abs_tol=1e-6)
            and math.isclose(end_s, float(stored["end_s"]), abs_tol=1e-6)
        ):
            valid = False
        if not (math.isfinite(start_s) and math.isfinite(end_s)
                and 0 <= start_s <= end_s <= ask_at_s):
            time_valid = False
    return valid, time_valid


def _evaluate_variant(
    store: TranscriptStore,
    session_id: str,
    llm: Any,
    case: Mapping[str, Any],
    stored_by_id: Mapping[int, Mapping[str, Any]],
) -> dict[str, Any]:
    answer = answer_question(store, llm, session_id, case["question"])
    result = _answer_dict(answer)
    found = bool(result.get("found", False))
    citations = result.get("citations") or []
    citation_valid, citation_time_valid = _citation_checks(
        citations, stored_by_id, case["ask_at_s"]
    )
    expected_answer = case.get("expected_answer")
    normalized_expected = normalize(expected_answer) if expected_answer else ""
    normalized_actual = normalize(str(result.get("answer", "")))
    answer_correct = (
        normalized_expected in normalized_actual if normalized_expected else None
    )
    result.update({
        "found_correct": found == case["expected_found"],
        "answer_correct": answer_correct,
        "false_answer": not case["expected_found"] and found,
        "missed": case["expected_found"] and not found,
        "citation_valid": citation_valid if found else None,
        "citation_time_valid": citation_time_valid if found else None,
    })
    return result


def _variant_metrics(results: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    count = len(results)
    found_correct = sum(bool(row["found_correct"]) for row in results)
    false_answers = sum(bool(row["false_answer"]) for row in results)
    misses = sum(bool(row["missed"]) for row in results)
    answer_scored = [row for row in results if row.get("answer_correct") is not None]
    citation_scored = [row for row in results if row.get("citation_valid") is not None]
    time_scored = [row for row in results if row.get("citation_time_valid") is not None]
    latencies = [float(row.get("latency_ms", 0.0) or 0.0) for row in results]
    mode_counts = Counter(str(row.get("mode", "unknown")) for row in results)
    return {
        "n_cases": count,
        "found_accuracy": found_correct / count if count else 0.0,
        "found_correct": found_correct,
        "false_answer_count": false_answers,
        "false_answer_rate": false_answers / count if count else 0.0,
        "missed_count": misses,
        "missed_rate": misses / count if count else 0.0,
        "correct_answer_count": sum(bool(row["answer_correct"]) for row in answer_scored),
        "correct_answer_accuracy": (
            sum(bool(row["answer_correct"]) for row in answer_scored) / len(answer_scored)
            if answer_scored else 0.0
        ),
        "answer_scored": len(answer_scored),
        "citation_validity": (
            sum(bool(row["citation_valid"]) for row in citation_scored) / len(citation_scored)
            if citation_scored else 0.0
        ),
        "citation_validity_scored": len(citation_scored),
        "citation_time_validity": (
            sum(bool(row["citation_time_valid"]) for row in time_scored) / len(time_scored)
            if time_scored else 0.0
        ),
        "citation_time_scored": len(time_scored),
        "mode_counts": dict(sorted(mode_counts.items())),
        "mode_shares": {
            mode: count_for_mode / count if count else 0.0
            for mode, count_for_mode in sorted(mode_counts.items())
        },
        "latency_ms": {
            "mean": statistics.mean(latencies) if latencies else 0.0,
            "median": statistics.median(latencies) if latencies else 0.0,
            "max": max(latencies) if latencies else 0.0,
        },
    }


def evaluate_qa(
    test_cases: str | Path | Sequence[Mapping[str, Any]],
    transcript: Any,
    *,
    llm: Any = None,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """Compare configured-LLM and extractive answers using per-question cutoffs."""
    from ..server.llm import get_llm

    configured_llm = get_llm() if llm is None else llm
    if getattr(configured_llm, "available", True) is False:
        reason = getattr(configured_llm, "reason", "configured LLM is unavailable")
        raise RuntimeError(f"cannot run configured-LLM QA evaluation: {reason}")
    raw_cases = (
        load_test_cases(test_cases)
        if isinstance(test_cases, (str, Path))
        else list(test_cases)
    )
    if not raw_cases:
        raise ValueError("no QA test cases supplied")
    transcript_rows = _read_transcript(transcript)
    prepared = [_prepare_case(case, index + 1) for index, case in enumerate(raw_cases)]
    per_variant: dict[str, list[dict[str, Any]]] = {
        "configured_llm": [],
        "extractive": [],
    }
    results_by_case = []

    for index, case in enumerate(prepared, 1):
        lang = str(raw_cases[index - 1].get("lang", raw_cases[index - 1].get("language", "en")) or "en")
        store = TranscriptStore(":memory:")
        try:
            match_id = store.create_match({})
            session_id = store.create_session(match_id, lang, "eval", source_name="qa-eval")
            stored_by_id: dict[int, Mapping[str, Any]] = {}
            for row in transcript_rows:
                try:
                    end_s = float(row.get("end_s"))
                    start_s = float(row.get("start_s"))
                except (TypeError, ValueError):
                    continue
                if not math.isfinite(start_s) or not math.isfinite(end_s) or end_s < start_s:
                    continue
                if end_s > case["ask_at_s"]:
                    continue
                if not any(str(row.get(field, "") or "").strip() for field in (
                    "original_text", "corrected_text", "english_text"
                )):
                    continue
                row_lang = str(row.get("lang", row.get("language", lang)) or lang)
                row_to_add = dict(row)
                row_to_add.update({"start_s": start_s, "end_s": end_s, "lang": row_lang})
                stored_id = store.add_subtitle(session_id, row_to_add)
                stored_by_id[stored_id] = row_to_add

            llm_result = _evaluate_variant(
                store, session_id, configured_llm, case, stored_by_id
            )
            extractive_result = _evaluate_variant(
                store, session_id, None, case, stored_by_id
            )
            per_variant["configured_llm"].append(llm_result)
            per_variant["extractive"].append(extractive_result)
            results_by_case.append({
                "case_index": index,
                "question": case["question"],
                "ask_at_s": case["ask_at_s"],
                "expected_found": case["expected_found"],
                "expected_answer": case["expected_answer"],
                "available_subtitles": len(stored_by_id),
                "configured_llm": llm_result,
                "extractive": extractive_result,
            })
        finally:
            store.close()

    report = {
        "n_cases": len(prepared),
        "transcript_rows": len(transcript_rows),
        "metrics": {
            name: _variant_metrics(results) for name, results in per_variant.items()
        },
        "cases": results_by_case,
    }
    if output_path is not None:
        destination = Path(output_path).expanduser()
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        report["output_path"] = str(destination)
    return report


run_qa_evaluation = evaluate_qa
