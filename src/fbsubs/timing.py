import time

import numpy as np


class Stopwatch:
    def __init__(self):
        self.ms = 0.0

    def __enter__(self):
        self.start = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.ms = (time.perf_counter() - self.start) * 1000.0


def summarize(results):
    if not results:
        return {
            "n_chunks": 0,
            "n_skipped": 0,
            "mean_rtf": 0.0,
            "asr_ms": {"mean": 0.0, "median": 0.0, "p95": 0.0, "max": 0.0},
            "correction_ms": {"mean": 0.0, "median": 0.0, "p95": 0.0, "max": 0.0},
            "translate_ms": {"mean": 0.0, "median": 0.0, "p95": 0.0, "max": 0.0},
            "restore_ms": {"mean": 0.0, "median": 0.0, "p95": 0.0, "max": 0.0},
            "processing_ms": {"mean": 0.0, "median": 0.0, "p95": 0.0, "max": 0.0},
            "delay_ms": {"mean": 0.0, "median": 0.0, "p95": 0.0, "max": 0.0},
            "true_delay_ms": {"mean": 0.0, "median": 0.0, "p95": 0.0, "max": 0.0},
            "total_name_matches": 0,
            "total_glossary_hits": 0,
            "placeholder_fallbacks": 0,
        }

    summary = {
        "n_chunks": len(results),
        "n_skipped": sum(bool(getattr(result, "skipped_reason", "")) for result in results),
        "mean_rtf": float(np.mean([result.rtf for result in results])) if results else 0.0,
        "total_name_matches": sum(len(getattr(result, "name_matches", [])) for result in results),
        "total_glossary_hits": sum(len(getattr(result, "glossary_hits", [])) for result in results),
        "placeholder_fallbacks": sum(bool(getattr(result, "placeholder_fallback", False)) for result in results),
    }
    for field in (
        "asr_ms", "correction_ms", "translate_ms", "restore_ms",
        "processing_ms", "delay_ms", "true_delay_ms",
    ):
        values = np.asarray([getattr(result, field, 0.0) for result in results], dtype=np.float64)
        summary[field] = {
            "mean": float(np.mean(values)),
            "median": float(np.median(values)),
            "p95": float(np.percentile(values, 95)),
            "max": float(np.max(values)),
        }
    return summary
