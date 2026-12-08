import csv
import json
from pathlib import Path
import shutil

from .manifest import SUPPORTED_LANGUAGES


_LANGUAGES = tuple(sorted(SUPPORTED_LANGUAGES))

_COLUMNS = [
    "language",
    "clips",
    "seconds",
    "reference_words",
    "chunks",
    "wer_raw",
    "wer_corrected",
    "cer_raw",
    "chrf",
    "bleu",
    "chrf_mt_only",
    "manual_adequacy",
    "manual_fluency",
    "asr_ms_mean",
    "correction_ms_mean",
    "translate_ms_mean",
    "processing_ms_mean",
    "true_delay_ms_mean",
    "true_delay_ms_p95",
    "viewer_delay_mean_s",
    "name_recall_before",
    "name_recall_after",
    "name_precision_before",
    "name_precision_after",
    "slang_acc_off",
    "slang_acc_on",
]

_METRIC_FILES = {
    "metrics": "metrics.json",
    "translation": "translation.json",
    "delay": "delay.json",
    "names": "names.json",
    "slang": "slang.json",
}


def _read_json(path: Path):
    try:
        with path.open(encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, json.JSONDecodeError):
        return None


def _language_rows(value):
    if not isinstance(value, dict):
        return {}
    languages = value.get("languages", value)
    return languages if isinstance(languages, dict) else {}


def _as_number(value):
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return None


def _base_rows(run_dir: Path):
    rows = {
        lang: {column: None for column in _COLUMNS}
        for lang in (*_LANGUAGES, "ALL")
    }
    for lang, row in rows.items():
        row["language"] = lang

    for section, filename in _METRIC_FILES.items():
        payload = _read_json(run_dir / filename)
        if payload is None:
            continue
        for lang, values in _language_rows(payload).items():
            if lang not in rows or not isinstance(values, dict):
                continue
            for key, value in values.items():
                if key in rows[lang]:
                    rows[lang][key] = value
            if section == "metrics":
                mapping = {
                    "wer_raw": "wer_raw",
                    "wer_corrected": "wer_corrected",
                    "cer_raw": "cer_raw",
                    "clips": "n_clips",
                    "reference_words": "n_ref_words",
                    "chunks": "n_chunks",
                    "seconds": "seconds",
                }
                for destination, source in mapping.items():
                    if rows[lang].get(destination) is None and source in values:
                        rows[lang][destination] = values[source]
            elif section == "delay":
                mapping = {
                    "asr_ms_mean": ("asr_ms", "mean"),
                    "correction_ms_mean": ("correction_ms", "mean"),
                    "translate_ms_mean": ("translate_ms", "mean"),
                    "processing_ms_mean": ("processing_ms", "mean"),
                    "true_delay_ms_mean": ("true_delay_ms", "mean"),
                    "true_delay_ms_p95": ("true_delay_ms", "p95"),
                    "viewer_delay_mean_s": ("viewer_delay", "mean_s"),
                }
                for destination, (source, statistic) in mapping.items():
                    if rows[lang].get(destination) is not None:
                        continue
                    stats = values.get(source)
                    if isinstance(stats, dict) and statistic in stats:
                        rows[lang][destination] = stats[statistic]
            elif section == "translation":
                mapping = {
                    "chrf": "chrf",
                    "bleu": "bleu",
                    "chrf_mt_only": "chrf_mt_only",
                    "manual_adequacy": "manual_adequacy",
                    "manual_fluency": "manual_fluency",
                }
                for destination, source in mapping.items():
                    if destination in values:
                        rows[lang][destination] = values[destination]
            elif section == "names":
                mapping = {
                    "name_recall_before": "recall_before",
                    "name_recall_after": "recall_after",
                    "name_precision_before": "precision_before",
                    "name_precision_after": "precision_after",
                }
                for destination, source in mapping.items():
                    if source in values:
                        rows[lang][destination] = values[source]
            elif section == "slang":
                if "accuracy_off" in values:
                    rows[lang]["slang_acc_off"] = values["accuracy_off"]
                if "accuracy_on" in values:
                    rows[lang]["slang_acc_on"] = values["accuracy_on"]

    return rows


def _figure(path, title, ylabel, series, rows):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = [
        f"{lang} (n={rows[lang].get('clips') or '?'}, "
        f"{rows[lang].get('reference_words') or '?'} words)"
        for lang in _LANGUAGES
    ]
    figure, axis = plt.subplots(figsize=(8, 4.5))
    available = False
    for label, values in series:
        if any(value is not None for value in values):
            axis.plot(
                labels,
                [float("nan") if value is None else value for value in values],
                marker="o",
                label=label,
            )
            available = True
    axis.set_title(title)
    axis.set_xlabel("Language")
    axis.set_ylabel(ylabel)
    if available:
        axis.legend()
    else:
        axis.text(0.5, 0.5, "No data available", ha="center", va="center", transform=axis.transAxes)
    axis.grid(True, alpha=0.25)
    figure.tight_layout()
    figure.savefig(path, dpi=140)
    plt.close(figure)


def _write_figures(run_dir: Path, rows: dict):
    figure_dir = run_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    pairs = [
        ("wer_by_language.png", "WER by language", "WER", [
            ("Raw", "wer_raw"), ("Corrected", "wer_corrected")
        ]),
        ("delay_by_stage.png", "Mean delay by stage", "Milliseconds", [
            ("ASR", "asr_ms_mean"), ("Correction", "correction_ms_mean"),
            ("Translation", "translate_ms_mean"), ("Total processing", "processing_ms_mean"),
        ]),
        ("name_recall_before_after.png", "Name recall", "Recall", [
            ("Before", "name_recall_before"), ("After", "name_recall_after")
        ]),
        ("wer_vs_snr.png", "WER by signal-to-noise ratio", "WER", []),
        ("arabic_vs_others.png", "Arabic and other languages", "WER", [
            ("WER", "wer_raw")
        ]),
    ]
    for filename, title, ylabel, fields in pairs:
        series = [
            (label, [_as_number(rows[lang].get(field)) for lang in _LANGUAGES])
            for label, field in fields
        ]
        _figure(figure_dir / filename, title, ylabel, series, rows)


def _markdown_table(columns, rows):
    output = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for row in rows:
        output.append(
            "| " + " | ".join("" if row.get(column) is None else str(row[column]) for column in columns) + " |"
        )
    return "\n".join(output)


def generate_report(run: str | Path, latest: str | Path | None = None) -> dict:
    """Create reproducible results tables and figures from completed eval outputs."""
    run_dir = Path(run).expanduser().resolve()
    if not run_dir.is_dir():
        raise FileNotFoundError(f"evaluation run directory not found: {run_dir}")
    rows = _base_rows(run_dir)
    observed_langs = {
        lang for lang in _LANGUAGES
        if any(value is not None for key, value in rows[lang].items() if key != "language")
    }
    all_row = rows["ALL"]
    all_row["language"] = "ALL"
    for column in ("clips", "seconds", "reference_words", "chunks"):
        if all_row.get(column) is not None:
            continue
        values = [_as_number(rows[lang].get(column)) for lang in sorted(observed_langs)]
        values = [value for value in values if value is not None]
        if values:
            all_row[column] = sum(values)
    result_rows = [rows[lang] for lang in _LANGUAGES] + [all_row]
    with (run_dir / "results.json").open("w", encoding="utf-8") as handle:
        json.dump({"rows": result_rows}, handle, ensure_ascii=False, indent=2)
    with (run_dir / "results.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=_COLUMNS)
        writer.writeheader()
        writer.writerows(result_rows)

    missing = [
        f"{lang}.{column}"
        for lang in _LANGUAGES
        for column in _COLUMNS[1:]
        if rows[lang].get(column) is None
    ]
    main_table = _markdown_table(
        ["language", "clips", "seconds", "reference_words", "wer_raw", "wer_corrected", "cer_raw", "chrf", "bleu"],
        result_rows,
    )
    delay_table = _markdown_table(
        ["language", "asr_ms_mean", "correction_ms_mean", "translate_ms_mean", "processing_ms_mean", "true_delay_ms_mean", "true_delay_ms_p95", "viewer_delay_mean_s"],
        result_rows,
    )
    names_table = _markdown_table(
        ["language", "name_recall_before", "name_recall_after", "name_precision_before", "name_precision_after"],
        result_rows,
    )
    content = (
        "# Evaluation results\n\n"
        "## Main results\n\n" + main_table +
        "\n\n## Delay by stage\n\n" + delay_table +
        "\n\nViewer-delay assumption: words are spread evenly inside a chunk; "
        "mean = chunk_seconds * 500 + mean(true_delay_ms + display_lag_ms), "
        "worst = chunk_seconds * 1000 + max(true_delay_ms + display_lag_ms).\n"
        "\n## Name results\n\n" + names_table +
        "\n\n## Arabic comparison\n\n" + _markdown_table(["language", "wer_raw", "cer_raw", "chrf", "manual_adequacy"], result_rows) +
        "\n\n## Failure counts\n\nFailure catalogue has not been generated for this run.\n"
        "\n## Missing data\n\n" + ("\n".join(f"- {item}" for item in missing) if missing else "- None") +
        "\n"
    )
    (run_dir / "results.md").write_text(content, encoding="utf-8")
    _write_figures(run_dir, rows)

    if latest is not None:
        latest_dir = Path(latest).expanduser().resolve()
        if latest_dir != run_dir:
            latest_dir.mkdir(parents=True, exist_ok=True)
            for path in run_dir.iterdir():
                target = latest_dir / path.name
                if path.is_dir():
                    shutil.copytree(path, target, dirs_exist_ok=True)
                elif path.is_file():
                    shutil.copy2(path, target)

    return {"run": str(run_dir), "rows": result_rows, "missing": missing}


build_report = generate_report
