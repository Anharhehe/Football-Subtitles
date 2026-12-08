import json
import re
from collections import defaultdict
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any


PATTERN_CATEGORIES = {
    "timeout": r"\b(timeout|timed out|deadline exceeded)\b",
    "model_load": r"\b(model load|model_load|failed to load|could not load model|from_pretrained)\b",
    "translation_error": r"\b(translation (failed|error)|translate.*(exception|error)|mt error)\b",
    "asr_error": r"\b(asr (failed|error)|transcription (failed|error)|whisper.*(error|exception))\b",
    "correction_error": r"\b(correction (failed|error)|corrector.*(error|exception))\b",
    "json_error": r"\b(jsondecode|invalid json|malformed json|json error)\b",
    "placeholder_leftover": r"\bZZ\s*\d+\s*ZZ\b",
    "empty_output": r"\b(empty (output|translation|result)|no output|zero (text|words))\b",
    "missing_file": r"\b(file not found|missing file|no such file)\b",
    "connection_error": r"\b(connection refused|network error|connection error)\b",
    "hallucination": r"\b(hallucinat[a-z]*|unsupported output|made.?up content)\b",
    "out_of_memory": r"\b(out of memory|oom|cuda oom|memory error)\b",
    "fallback": r"\b(fallback|fell back)\b",
    "crash": r"\b(crash|segmentation fault|process terminated)\b",
}


def _value(record: Mapping[str, Any], *names: str, default: Any = None) -> Any:
    for name in names:
        if name in record:
            return record[name]
    return default


def _categories(record: Mapping[str, Any]) -> set[str]:
    explicit = _value(record, "category", "failure_category", "error_category", "type")
    found = set()
    if explicit:
        normalized = re.sub(r"[^a-z0-9]+", "_", str(explicit).lower()).strip("_")
        found.add(normalized)

    status = str(_value(record, "status", "state", default="")).lower()
    if status in {"failed", "failure", "error"}:
        found.add("failure")
    if bool(_value(record, "success", default=True)) is False:
        found.add("failure")
    if bool(_value(record, "failed", default=False)):
        found.add("failure")

    skipped = _value(record, "skipped_reason", "skip_reason")
    if skipped:
        found.add("skipped")
        text = str(skipped)
    else:
        text = " ".join(
            str(_value(record, name, default="") or "")
            for name in ("error", "error_message", "message", "exception", "log", "reason")
        )
    for category, pattern in PATTERN_CATEGORIES.items():
        if re.search(pattern, text, re.IGNORECASE):
            found.add(category)

    if not str(_value(record, "english_text", "translated", "output", default="")).strip():
        for field in ("english_text", "translated", "output"):
            if field in record:
                found.add("empty_output")
                break
    return found


def scan_records(records: Iterable[Mapping[str, Any]], categories: Iterable[str] | None = None,
                 max_examples: int = 3) -> dict:
    wanted = None
    if categories is not None:
        wanted = {re.sub(r"[^a-z0-9]+", "_", str(category).lower()).strip("_") for category in categories}
    counts = defaultdict(int)
    examples = defaultdict(list)
    for record in records:
        if not isinstance(record, Mapping):
            record = {"message": str(record)}
        for category in _categories(record):
            if wanted is not None and category not in wanted:
                continue
            counts[category] += 1
            if len(examples[category]) < max_examples:
                examples[category].append(dict(record))
    return {
        "counts": dict(sorted(counts.items())),
        "category_counts": dict(sorted(counts.items())),
        "examples": {name: values for name, values in sorted(examples.items())},
        "total": sum(counts.values()),
    }


def scan_jsonl(path: str | Path, categories: Iterable[str] | None = None,
               max_examples: int = 3) -> dict:
    records = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                record = {"category": "json_error", "message": str(exc), "raw": line.rstrip()}
            records.append(record)
    return scan_records(records, categories, max_examples)


def scan_logs(paths: Iterable[str | Path] | str | Path,
              categories: Iterable[str] | None = None, max_examples: int = 3) -> dict:
    if isinstance(paths, (str, Path)):
        paths = [paths]
    records = []
    for path in paths:
        for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
            if line.strip():
                records.append({"message": line, "path": str(path)})
    return scan_records(records, categories, max_examples)


summarize_failures = scan_records
scan_jsonl_outputs = scan_jsonl
count_failures = scan_records
scan_jsonl_failures = scan_jsonl
failure_summary = scan_records
