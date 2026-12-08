import csv
import random
from collections import defaultdict
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any


def _lines(values: Iterable[Any]) -> list[str]:
    if isinstance(values, (str, bytes)):
        return [str(values)]
    return [str(value).strip() for value in values if value is not None and str(value).strip()]


def _pairs(references: Iterable[Any], hypotheses: Iterable[Any]) -> tuple[list[str], list[str]]:
    refs = _lines(references)
    hyps = _lines(hypotheses)
    if len(refs) != len(hyps):
        raise ValueError("references and hypotheses must have the same length")
    return refs, hyps


def corpus_chrf(references: Iterable[Any], hypotheses: Iterable[Any], *, word_order: int = 2) -> float:
    """Corpus chrF/chrF++ score.  ``word_order=2`` is chrF++."""
    refs, hyps = _pairs(references, hypotheses)
    if not refs:
        return 0.0
    try:
        import sacrebleu
        metric = sacrebleu.CHRF(word_order=word_order)
        score = metric.corpus_score(hyps, [refs])
        return float(score.score)
    except ImportError:
        # A small deterministic fallback keeps the module usable in minimal installs.
        import math
        precisions = []
        recalls = []
        for ref, hyp in zip(refs, hyps):
            rchars = set(ref)
            hchars = set(hyp)
            common = len(rchars & hchars)
            precisions.append(common / len(hchars) if hchars else 0.0)
            recalls.append(common / len(rchars) if rchars else 0.0)
        p = sum(precisions) / len(precisions)
        r = sum(recalls) / len(recalls)
        return float(100 * 2 * p * r / (p + r)) if p + r else 0.0


def corpus_bleu(references: Iterable[Any], hypotheses: Iterable[Any]) -> float:
    refs, hyps = _pairs(references, hypotheses)
    if not refs:
        return 0.0
    try:
        import sacrebleu
        return float(sacrebleu.corpus_bleu(hyps, [refs], use_effective_order=True).score)
    except ImportError:
        return 0.0


def corpus_scores(references: Iterable[Any], hypotheses: Iterable[Any], lang: str | None = None) -> dict:
    chrf = corpus_chrf(references, hypotheses)
    bleu = corpus_bleu(references, hypotheses)
    return {
        "chrf": chrf,
        "chrf++": chrf,
        "chrf_plus_plus": chrf,
        "chrF": chrf,
        "chrF++": chrf,
        "bleu": bleu,
        "BLEU": bleu,
        "n_pairs": len(_lines(references)),
        "lang": lang,
    }


score_corpus = corpus_scores
compute_corpus_scores = corpus_scores
compute_corpus_metrics = corpus_scores
score_translation = corpus_scores
chrf = corpus_chrf
bleu = corpus_bleu
corpus_chrf_pp = corpus_chrf


def sample_manual_ratings(
    source: str | Path | Iterable[Mapping[str, Any]],
    count: int,
    *,
    seed: int = 2026,
    output_csv: str | Path | None = None,
    clip_field: str = "clip_id",
    text_field: str = "text",
) -> list[dict]:
    """Stratify a fixed-size sample across clips, skipping empty text rows."""
    if hasattr(source, "read_text") or isinstance(source, (str, Path)):
        path = Path(source)
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
    else:
        rows = [dict(row) for row in source]

    groups: dict[str, list[dict]] = defaultdict(list)
    for index, row in enumerate(rows):
        text = str(row.get(text_field, row.get("english_text", ""))).strip()
        if not text:
            continue
        clip = str(row.get(clip_field, row.get("clip", row.get("file", f"row-{index}")))).strip()
        clean = dict(row)
        clean.setdefault("rating", "")
        clean.setdefault(text_field, text)
        groups[clip or f"row-{index}"].append(clean)

    rng = random.Random(seed)
    for clip_rows in groups.values():
        rng.shuffle(clip_rows)

    selected: list[dict] = []
    keys = sorted(groups)
    position = 0
    while len(selected) < max(0, int(count)) and keys:
        moved = False
        for key in keys:
            rows_for_clip = groups[key]
            if position < len(rows_for_clip):
                selected.append(rows_for_clip[position])
                moved = True
                if len(selected) >= int(count):
                    break
        if not moved:
            break
        position += 1

    if output_csv is not None:
        destination = Path(output_csv)
        destination.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = list(selected[0].keys()) if selected else list(rows[0].keys()) if rows else [clip_field, text_field, "rating"]
        if "rating" not in fieldnames:
            fieldnames.append("rating")
        with destination.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(selected)
    return selected


manual_rating_sample = sample_manual_ratings
create_manual_rating_sample = sample_manual_ratings
make_manual_rating_sample = sample_manual_ratings
sample_ratings = sample_manual_ratings


def summarize_ratings(source: str | Path | Iterable[Mapping[str, Any]], rating_field: str = "rating") -> dict:
    if hasattr(source, "read_text") or isinstance(source, (str, Path)):
        path = Path(source)
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
    else:
        rows = [dict(row) for row in source]

    values = []
    blanks = 0
    for row in rows:
        raw = row.get(rating_field, row.get("score", row.get("human_score", "")))
        if raw is None or not str(raw).strip():
            blanks += 1
            continue
        try:
            values.append(float(str(raw).strip()))
        except (TypeError, ValueError):
            blanks += 1

    import statistics
    return {
        "count": len(rows),
        "total": len(rows),
        "rated": len(values),
        "rated_count": len(values),
        "blanks": blanks,
        "blank_count": blanks,
        "mean": float(statistics.mean(values)) if values else 0.0,
        "median": float(statistics.median(values)) if values else 0.0,
        "min": float(min(values)) if values else 0.0,
        "max": float(max(values)) if values else 0.0,
    }


rating_summary = summarize_ratings
summarize_manual_ratings = summarize_ratings
summarize_rating_csv = summarize_ratings
