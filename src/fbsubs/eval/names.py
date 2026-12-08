import re
from collections.abc import Iterable, Mapping
from typing import Any

from .normalize import normalize


def _text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, Mapping):
        value = value.get("corrected_text", value.get("text", value.get("original_text", "")))
    return str(value or "")


def contains_name(text: str, name: str, lang: str | None = None) -> bool:
    """Return whether a name occurs as a complete normalized name phrase."""
    haystack = normalize(text, lang)
    needle = normalize(name, lang)
    if not needle:
        return False
    return re.search(r"(?<!\w)" + re.escape(needle) + r"(?!\w)", haystack) is not None


def count_name_mentions(text: str, name: str, lang: str | None = None) -> int:
    haystack = normalize(text, lang)
    needle = normalize(name, lang)
    if not needle:
        return 0
    return sum(1 for _ in re.finditer(r"(?<!\w)" + re.escape(needle) + r"(?!\w)", haystack))


def mention_counts(text: str, names: Iterable[str], lang: str | None = None) -> dict[str, int]:
    counts = {}
    for name in names:
        name = str(name)
        counts[name] = count_name_mentions(text, name, lang)
    return counts


def match_name_mentions(reference: str, hypothesis: str, names: Iterable[str],
                        lang: str | None = None) -> dict:
    """One-to-one mention matching; repeated names cannot inflate true positives."""
    matched = 0
    ref_total = hyp_total = 0
    matched_names = {}
    spurious_names = {}
    for name in dict.fromkeys(str(item) for item in names if str(item)):
        reference_count = count_name_mentions(reference, name, lang)
        hypothesis_count = count_name_mentions(hypothesis, name, lang)
        pair_count = min(reference_count, hypothesis_count)
        matched += pair_count
        matched_names[name] = pair_count
        spurious_names[name] = max(0, hypothesis_count - pair_count)
        ref_total += reference_count
        hyp_total += hypothesis_count
    false_positives = sum(max(0, count) for count in spurious_names.values())
    false_negatives = max(0, ref_total - matched)
    precision = matched / hyp_total if hyp_total else 0.0
    recall = matched / ref_total if ref_total else 0.0
    return {
        "tp": matched,
        "true_positives": matched,
        "fp": false_positives,
        "false_positives": false_positives,
        "fn": false_negatives,
        "false_negatives": false_negatives,
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "matched_names": matched_names,
        "spurious_names": spurious_names,
        "reference_mentions": ref_total,
        "hypothesis_mentions": hyp_total,
    }


def evaluate_sentence(sentence: str, expected_names: Iterable[str], corrector,
                      lang: str) -> dict:
    result = corrector.correct(sentence, lang)
    return match_name_mentions(sentence, result.text, expected_names, lang)


def evaluate_names(samples: Iterable[Mapping[str, Any]], corrector, lang: str) -> dict:
    totals = {"tp": 0, "fp": 0, "fn": 0}
    remaining_wrong = []
    false_positive_sentences = 0
    for sample in samples:
        raw = str(sample.get("raw", sample.get("original_text", "")))
        expected = sample.get("expected_names", sample.get("names", [])) or []
        result = corrector.correct(raw, lang)
        corrected = result.text
        counts = match_name_mentions(raw, corrected, expected, lang)
        totals["tp"] += counts["tp"]
        totals["fp"] += counts["fp"]
        totals["fn"] += counts["fn"]
        missing = [name for name in expected if not contains_name(corrected, name, lang)]
        if missing:
            remaining_wrong.append({"id": sample.get("id"), "names": missing})
        if getattr(result, "matches", None):
            false_positive_sentences += 1
    precision = totals["tp"] / (totals["tp"] + totals["fp"]) if totals["tp"] + totals["fp"] else 0.0
    recall = totals["tp"] / (totals["tp"] + totals["fn"]) if totals["tp"] + totals["fn"] else 0.0
    return {
        **totals,
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "false_positive_sentences": false_positive_sentences,
        "remaining_wrong": remaining_wrong,
    }


def evaluate_clip_names(reference: str, hypothesis_chunks: Any, names: Iterable[str],
                        lang: str) -> dict:
    if isinstance(hypothesis_chunks, Mapping):
        chunks = [hypothesis_chunks]
    elif isinstance(hypothesis_chunks, (str, bytes)):
        chunks = [str(hypothesis_chunks)]
    else:
        chunks = list(hypothesis_chunks or [])
    hypothesis = " ".join(
        _text(chunk) if not isinstance(chunk, str) else chunk
        for chunk in chunks
    )
    counts = match_name_mentions(reference, hypothesis, names, lang)
    counts["reference_mentions"] = sum(count_name_mentions(reference, name, lang) for name in names)
    counts["hypothesis_mentions"] = sum(count_name_mentions(hypothesis, name, lang) for name in names)
    return counts


# Descriptive aliases for callers.
name_precision_recall = match_name_mentions
evaluate_name_samples = evaluate_names
evaluate_clip = evaluate_clip_names
evaluate_name_recall_precision = match_name_mentions
precision_recall = match_name_mentions
