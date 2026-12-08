import csv
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any, Callable

from .metrics import pool, score_clip
from .normalize import normalize


def load_dialect_pairs(path: str | Path) -> list[dict]:
    result = []
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            source = (
                row.get("dialect_form") or row.get("source") or row.get("text")
                or row.get("arabic") or ""
            )
            target = (
                row.get("msa_form") or row.get("target") or row.get("msa")
                or row.get("reference") or ""
            )
            result.append({
                "dialect": row.get("dialect_name") or row.get("dialect") or "",
                "source": source.strip(),
                "target": target.strip(),
                **{
                    key: value for key, value in row.items()
                    if key not in {"dialect", "source", "target", "dialect_form", "msa_form"}
                },
            })
    return result


def evaluate_dialect_pairs(pairs: Iterable[Mapping[str, Any]],
                           translator: Callable[[str], str] | None = None) -> dict:
    scores = []
    rows = []
    for pair in pairs:
        source = str(pair.get("source", pair.get("text", "")))
        target = str(pair.get("target", pair.get("reference", pair.get("msa", ""))))
        hypothesis = translator(source) if translator is not None else str(pair.get("hypothesis", ""))
        normalized_reference = normalize(target, "ar")
        normalized_hypothesis = normalize(hypothesis, "ar")
        score = score_clip(normalized_reference, normalized_hypothesis, "ar")
        rows.append({
            "dialect": pair.get("dialect", ""),
            "source": source,
            "target": target,
            "hypothesis": hypothesis,
            **score,
        })
        scores.append(score)
    return {"rows": rows, "summary": pool(scores), "total": len(rows)}


def summarize_normalized_errors(rows: Iterable[Mapping[str, Any]]) -> dict:
    scores = []
    by_dialect = {}
    for row in rows:
        reference = row.get("target", row.get("reference", row.get("ref", "")))
        hypothesis = row.get("hypothesis", row.get("hyp", row.get("output", "")))
        dialect = str(row.get("dialect", "unknown") or "unknown")
        score = score_clip(reference, hypothesis, "ar")
        scores.append(score)
        by_dialect.setdefault(dialect, []).append(score)
    summary = pool(scores)
    summary["by_dialect"] = {name: pool(values) for name, values in sorted(by_dialect.items())}
    summary["total"] = len(scores)
    return summary


summarize_arabic_errors = summarize_normalized_errors
arabic_summary = summarize_normalized_errors
read_dialect_pairs = load_dialect_pairs
evaluate_arabic_pairs = evaluate_dialect_pairs
summarize_errors = summarize_normalized_errors
def compare_models(pairs: Iterable[Mapping[str, Any]], model_factories: Mapping[str, Callable]) -> dict:
    """Call each model factory only when this function is invoked."""
    results = {}
    pair_list = list(pairs)
    for name, factory in model_factories.items():
        model = factory()
        rows = []
        for pair in pair_list:
            source = str(pair.get("source", pair.get("text", "")))
            if hasattr(model, "translate"):
                hypothesis = str(model.translate(source, "ar"))
            elif callable(model):
                hypothesis = str(model(source))
            else:
                hypothesis = str(getattr(model, "output", ""))
            rows.append({**pair, "hypothesis": hypothesis})
        results[name] = evaluate_dialect_pairs(rows)
    return results


model_comparison = compare_models
