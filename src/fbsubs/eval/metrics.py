from collections.abc import Iterable, Mapping
import json
from pathlib import Path
from typing import Any

import jiwer


def _eval_normalize(text: str, lang: str | None = None) -> str:
    try:
        from .normalize import normalize as eval_normalize
        return eval_normalize(text, lang)
    except ImportError:
        return " ".join(str(text or "").split())


def _field(value: Any, name: str, default: Any = None) -> Any:
    if isinstance(value, Mapping):
        return value.get(name, default)
    return getattr(value, name, default)


def hyp_text(results: Iterable[Any] | None, field: str = "original_text") -> list[str]:
    """Return chunk hypothesis texts in order."""
    if results is None:
        return []
    if isinstance(results, (str, bytes)):
        return [str(results)]
    if isinstance(results, Mapping):
        results = [results]

    parts = []
    for result in results:
        if isinstance(result, (str, bytes)):
            text = str(result).strip()
        else:
            text = _field(result, field, "")
        if text is None:
            continue
        text = str(text).strip()
        parts.append(text)
    return parts


def score_clip(ref: Any, hyp_chunks: Any, lang: str) -> dict:
    ref_normalized = _eval_normalize("" if ref is None else str(ref), lang)
    if not ref_normalized:
        raise ValueError("empty normalized reference")

    if isinstance(hyp_chunks, Mapping) or isinstance(hyp_chunks, (str, bytes)):
        chunk_count = 1 if hyp_chunks else 0
    else:
        hyp_chunks = list(hyp_chunks) if hyp_chunks is not None else []
        chunk_count = len(hyp_chunks)
    hyp_normalized = _eval_normalize(" ".join(hyp_text(hyp_chunks)), lang)
    ref_words = ref_normalized.split()
    hyp_words = hyp_normalized.split()

    word_output = jiwer.process_words(ref_normalized, hyp_normalized)
    substitutions = word_output.substitutions
    deletions = word_output.deletions
    insertions = word_output.insertions
    hits = word_output.hits
    word_errors = substitutions + deletions + insertions
    wer = word_output.wer

    char_output = jiwer.process_characters(ref_normalized, hyp_normalized)
    char_substitutions = char_output.substitutions
    char_deletions = char_output.deletions
    char_insertions = char_output.insertions
    char_hits = char_output.hits
    char_errors = char_substitutions + char_deletions + char_insertions
    cer = char_output.cer

    return {
        "wer": wer,
        "cer": cer,
        "substitutions": substitutions,
        "deletions": deletions,
        "insertions": insertions,
        "hits": hits,
        "ref_words": len(ref_words),
        "ref_chars": len(ref_normalized),
        "hyp_words": len(hyp_words),
        "hyp_chars": len(hyp_normalized),
        "word_errors": word_errors,
        "char_errors": char_errors,
        "cer_errors": char_errors,
        "char_substitutions": char_substitutions,
        "char_deletions": char_deletions,
        "char_insertions": char_insertions,
        "char_hits": char_hits,
        "n_clips": 1,
        "n_chunks": chunk_count,
        "substitution_rate": substitutions / len(ref_words),
        "deletion_rate": deletions / len(ref_words),
        "insertion_rate": insertions / len(ref_words),
    }


def pool(scores: Iterable[Mapping[str, Any]]) -> dict:
    """Pool clip totals; word and character denominators are never averaged."""
    substitutions = deletions = insertions = hits = 0
    ref_words = ref_chars = hyp_words = hyp_chars = 0
    char_substitutions = char_deletions = char_insertions = char_hits = 0
    word_errors = char_errors = 0
    n_clips = n_chunks = 0

    for score in scores:
        substitutions += int(score.get("substitutions", 0))
        deletions += int(score.get("deletions", 0))
        insertions += int(score.get("insertions", 0))
        hits += int(score.get("hits", 0))
        ref_words += int(score.get("ref_words", 0))
        ref_chars += int(score.get("ref_chars", 0))
        hyp_words += int(score.get("hyp_words", 0))
        hyp_chars += int(score.get("hyp_chars", 0))
        char_substitutions += int(score.get("char_substitutions", 0))
        char_deletions += int(score.get("char_deletions", 0))
        char_insertions += int(score.get("char_insertions", 0))
        char_hits += int(score.get("char_hits", 0))
        n_clips += int(score.get("n_clips", 1))
        n_chunks += int(score.get("n_chunks", 0))

        word_errors += int(
            score.get(
                "word_errors",
                int(score.get("substitutions", 0))
                + int(score.get("deletions", 0))
                + int(score.get("insertions", 0)),
            )
        )
        char_errors += int(score.get("char_errors", score.get("cer_errors", 0)))

    if not word_errors:
        word_errors = substitutions + deletions + insertions
    wer = word_errors / ref_words if ref_words else None
    cer = char_errors / ref_chars if ref_chars else None

    return {
        "wer": wer,
        "cer": cer,
        "substitutions": substitutions,
        "deletions": deletions,
        "insertions": insertions,
        "hits": hits,
        "ref_words": ref_words,
        "ref_chars": ref_chars,
        "hyp_words": hyp_words,
        "hyp_chars": hyp_chars,
        "word_errors": word_errors,
        "char_errors": char_errors,
        "cer_errors": char_errors,
        "n_clips": n_clips,
        "n_chunks": n_chunks,
        "substitution_rate": substitutions / ref_words if ref_words else None,
        "deletion_rate": deletions / ref_words if ref_words else None,
        "insertion_rate": insertions / ref_words if ref_words else None,
    }


def chunk_errors(ref: Any, hyp_chunks: Any, lang: str) -> list[dict]:
    ref_normalized = _eval_normalize("" if ref is None else str(ref), lang)
    if not ref_normalized:
        raise ValueError("empty normalized reference")

    if isinstance(hyp_chunks, Mapping):
        chunks = [hyp_chunks]
    elif isinstance(hyp_chunks, (str, bytes)):
        chunks = [hyp_chunks]
    else:
        chunks = list(hyp_chunks) if hyp_chunks is not None else []
    if not chunks:
        return []
    totals = []
    hyp_word_chunks = []

    for position, chunk in enumerate(chunks):
        text = _field(chunk, "original_text", "")
        if isinstance(chunk, str):
            text = chunk
        elif text is None:
            text = ""
        normalized = _eval_normalize(str(text), lang)
        words = normalized.split()
        chunk_index = _field(chunk, "chunk_index", position)
        try:
            chunk_index = int(chunk_index)
        except (TypeError, ValueError):
            chunk_index = position
        totals.append(
            {
                "chunk_index": chunk_index,
                "index": chunk_index,
                "errors": 0,
                "substitutions": 0,
                "deletions": 0,
                "insertions": 0,
                "hits": 0,
            }
        )
        hyp_word_chunks.extend([position] * len(words))

    hyp_normalized = _eval_normalize(" ".join(hyp_text(chunks)), lang)
    first_chunk = 0
    previous_hyp_chunk = None
    alignment = jiwer.process_words(ref_normalized, hyp_normalized).alignments[0]
    for operation in alignment:
        operation_type = operation.type
        hyp_start, hyp_end = operation.hyp_start_idx, operation.hyp_end_idx
        if operation_type == "delete":
            target_chunk = (
                previous_hyp_chunk
                if previous_hyp_chunk is not None
                else first_chunk
            )
            count = operation.ref_end_idx - operation.ref_start_idx
            totals[target_chunk]["deletions"] += count
            totals[target_chunk]["errors"] += count
            continue

        chunk_positions = hyp_word_chunks[hyp_start:hyp_end]
        if not chunk_positions:
            continue
        if operation_type == "equal":
            for chunk_position in chunk_positions:
                totals[chunk_position]["hits"] += 1
        elif operation_type == "substitute":
            for chunk_position in chunk_positions:
                totals[chunk_position]["substitutions"] += 1
                totals[chunk_position]["errors"] += 1
        elif operation_type == "insert":
            for chunk_position in chunk_positions:
                totals[chunk_position]["insertions"] += 1
                totals[chunk_position]["errors"] += 1
        previous_hyp_chunk = chunk_positions[-1]

    return totals


pool_scores = pool
clip_score = score_clip


def _read_jsonl(path: Path) -> list[dict]:
    records = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{line_number}: invalid JSON") from error
            if not isinstance(record, dict):
                raise ValueError(f"{path}:{line_number}: expected a JSON object")
            records.append(record)
    return records


def _load_reference(manifest_path: Path, clip: Mapping) -> str:
    from .manifest import _reference_file_missing, _reference_text

    if _reference_file_missing(
        manifest_path,
        clip,
        ("reference", "ref", "ref_text", "reference_text", "text"),
    ):
        return ""
    return _reference_text(manifest_path, clip)


def _manifest_clips(manifest_path: Path):
    from .manifest import _extract_clips

    with manifest_path.open(encoding="utf-8") as handle:
        data = json.load(handle)
    return _extract_clips(data)


def _log_path(run_dir: Path, lang: str, clip_id: str, setting: str) -> Path:
    safe_id = Path(str(clip_id)).name
    return run_dir / lang / f"{safe_id}.{setting}.jsonl"


def _worst_chunk_examples(reference: str, records: list[dict], lang: str, clip_id: str):
    normalized_reference = _eval_normalize(reference, lang)
    reference_words = normalized_reference.split()
    hypothesis = " ".join(
        str(record.get("original_text", "") or "")
        for record in records
    )
    normalized_hypothesis = _eval_normalize(hypothesis, lang)
    word_chunks = []
    for position, record in enumerate(records):
        chunk_text = _eval_normalize(str(record.get("original_text", "") or ""), lang)
        word_chunks.extend([position] * len(chunk_text.split()))
    if not reference_words:
        return []

    alignments = jiwer.process_words(
        normalized_reference, normalized_hypothesis
    ).alignments[0]
    previous_chunk = None
    examples = []
    for alignment in alignments:
        if alignment.type == "equal":
            if alignment.hyp_end_idx > alignment.hyp_start_idx:
                previous_chunk = word_chunks[alignment.hyp_end_idx - 1]
            continue
        if alignment.type == "delete":
            positions = [
                previous_chunk if previous_chunk is not None else 0
            ] * (alignment.ref_end_idx - alignment.ref_start_idx)
        else:
            positions = word_chunks[alignment.hyp_start_idx:alignment.hyp_end_idx]
            if not positions:
                positions = [previous_chunk if previous_chunk is not None else 0]
            previous_chunk = positions[-1]
        start = max(0, alignment.ref_start_idx - 3)
        end = min(len(reference_words), alignment.ref_end_idx + 3)
        context = " ".join(reference_words[start:end])
        for position in positions:
            if not 0 <= position < len(records):
                continue
            record = records[position]
            examples.append({
                "clip_id": clip_id,
                "chunk_index": record.get("chunk_index", position),
                "start_s": record.get("start_s"),
                "end_s": record.get("end_s"),
                "reference_context": context,
                "original_text": record.get("original_text", ""),
                "corrected_text": record.get("corrected_text", ""),
                "english_text": record.get("english_text", ""),
            })
    return examples


def evaluate_run(run: str | Path, manifest: str | Path | None = None) -> dict:
    """Pool raw/corrected WER and CER over the clip references in a run."""
    run_dir = Path(run).expanduser().resolve()
    if manifest is None:
        metadata_path = run_dir / "run_meta.json"
        metadata = {}
        if metadata_path.is_file():
            with metadata_path.open(encoding="utf-8") as handle:
                metadata = json.load(handle)
        manifest = (
            metadata.get("manifest")
            or metadata.get("manifest_path")
            or run_dir / "manifest.json"
        )
    manifest_path = Path(manifest).expanduser().resolve()
    if not manifest_path.is_file():
        raise FileNotFoundError(f"evaluation manifest not found: {manifest_path}")

    by_language = {}
    missing = []
    for lang, clip in _manifest_clips(manifest_path):
        clip = dict(clip)
        clip["lang"] = lang
        clip_id = str(clip.get("id", ""))
        if not clip_id:
            missing.append(f"{lang}: manifest clip has no id")
            continue
        reference = _load_reference(manifest_path, clip)
        if not _eval_normalize(reference, lang):
            missing.append(f"{lang}/{clip_id}: reference is empty or missing")
            continue
        raw_path = _log_path(run_dir, lang, clip_id, "before")
        after_path = _log_path(run_dir, lang, clip_id, "after")
        if not raw_path.is_file():
            missing.append(f"{lang}/{clip_id}: missing before log")
            continue
        if not after_path.is_file():
            missing.append(f"{lang}/{clip_id}: missing after log")
            continue

        raw_records = _read_jsonl(raw_path)
        after_records = _read_jsonl(after_path)
        corrected_records = [
            {"original_text": record.get("corrected_text", "")}
            for record in after_records
        ]
        raw_score = score_clip(reference, raw_records, lang)
        corrected_score = score_clip(reference, corrected_records, lang)
        language_scores = by_language.setdefault(lang, {
            "raw": [], "corrected": [], "clips": 0, "chunks": 0,
            "seconds": 0.0, "duration_count": 0, "errors": [],
        })
        language_scores["raw"].append(raw_score)
        language_scores["corrected"].append(corrected_score)
        language_scores["clips"] += 1
        language_scores["chunks"] += len(raw_records)
        try:
            duration = float(clip["duration_s"])
        except (KeyError, TypeError, ValueError):
            duration = None
        if duration is not None:
            language_scores["seconds"] += duration
            language_scores["duration_count"] += 1
        language_scores["errors"].extend(
            _worst_chunk_examples(reference, raw_records, lang, clip_id)
        )

    language_results = {}
    all_raw = []
    all_corrected = []
    for lang in sorted(by_language):
        scores = by_language[lang]
        raw = pool(scores["raw"])
        corrected = pool(scores["corrected"])
        all_raw.extend(scores["raw"])
        all_corrected.extend(scores["corrected"])
        language_results[lang] = {
            "wer_raw": raw["wer"],
            "wer_corrected": corrected["wer"],
            "cer_raw": raw["cer"],
            "cer_corrected": corrected["cer"],
            "substitutions": raw["substitutions"],
            "deletions": raw["deletions"],
            "insertions": raw["insertions"],
            "substitution_rate": raw["substitution_rate"],
            "deletion_rate": raw["deletion_rate"],
            "insertion_rate": raw["insertion_rate"],
            "n_clips": scores["clips"],
            "n_ref_words": raw["ref_words"],
            "n_chunks": scores["chunks"],
            "seconds": scores["seconds"] if scores["duration_count"] else None,
        }
        grouped_errors = {}
        for item in scores["errors"]:
            key = (item["clip_id"], item["chunk_index"])
            if key not in grouped_errors:
                grouped_errors[key] = {**item, "error_count": 0}
            grouped_errors[key]["error_count"] += 1
        scores["errors"] = sorted(
            grouped_errors.values(),
            key=lambda item: (
                -item["error_count"],
                str(item["clip_id"]),
                int(item["chunk_index"]),
            ),
        )

    all_raw_score = pool(all_raw)
    all_corrected_score = pool(all_corrected)
    if all_raw:
        language_results["ALL"] = {
            "wer_raw": all_raw_score["wer"],
            "wer_corrected": all_corrected_score["wer"],
            "cer_raw": all_raw_score["cer"],
            "cer_corrected": all_corrected_score["cer"],
            "substitutions": all_raw_score["substitutions"],
            "deletions": all_raw_score["deletions"],
            "insertions": all_raw_score["insertions"],
            "substitution_rate": all_raw_score["substitution_rate"],
            "deletion_rate": all_raw_score["deletion_rate"],
            "insertion_rate": all_raw_score["insertion_rate"],
            "n_clips": all_raw_score["n_clips"],
            "n_ref_words": all_raw_score["ref_words"],
            "n_chunks": all_raw_score["n_chunks"],
            "seconds": (
                sum(item["seconds"] for item in by_language.values())
                if any(item["duration_count"] for item in by_language.values())
                else None
            ),
        }

    result = {
        "languages": language_results,
        "missing_data": missing,
        "manifest": str(manifest_path),
    }
    (run_dir / "metrics.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    lines = ["# Worst ASR chunks", ""]
    for lang in sorted(by_language):
        examples = by_language[lang]["errors"][:10]
        lines.extend([f"## {lang}", ""])
        for item in examples:
            lines.extend([
                f"- {item['clip_id']} chunk {item['chunk_index']} "
                f"({item['start_s']}-{item['end_s']} s): "
                f"reference context: \"{item['reference_context']}\"; "
                f"raw: \"{item['original_text']}\"; "
                f"corrected: \"{item['corrected_text']}\"; "
                f"English: \"{item['english_text']}\""
            ])
        if not examples:
            lines.append("- No aligned errors in the evaluated clips.")
        lines.append("")
    (run_dir / "worst_chunks.md").write_text("\n".join(lines), encoding="utf-8")
    return result
