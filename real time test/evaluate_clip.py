"""Transcribe one Spanish match clip and compare it with local references."""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any, Callable

from fbsubs.eval.metrics import score_clip
from fbsubs.eval.normalize import normalize
from fbsubs.eval.translation import corpus_scores


HERE = Path(__file__).resolve().parent
TIMESTAMP = re.compile(r"\((\d{1,2}):(\d{2})(?::(\d{2}))?\)")


def read_reference(path: Path) -> str:
    """Read a transcript and remove timestamps, including embedded timestamps."""
    raw_text = path.read_text(encoding="utf-8-sig")
    text = " ".join(TIMESTAMP.sub(" ", raw_text).split())
    if not normalize(text):
        raise ValueError(f"reference transcript is empty: {path}")
    return text


def _timestamp_seconds(match: re.Match[str]) -> int:
    first = int(match.group(1))
    second = int(match.group(2))
    third = match.group(3)
    if third is not None:
        return first * 3600 + second * 60 + int(third)
    return first * 60 + second


def _reference_end_seconds(path: Path) -> int | None:
    timestamps = [
        _timestamp_seconds(match)
        for match in TIMESTAMP.finditer(path.read_text(encoding="utf-8-sig"))
    ]
    return max(timestamps) if timestamps else None


def _value(result: Any, name: str, default: Any = None) -> Any:
    if isinstance(result, dict):
        return result.get(name, default)
    return getattr(result, name, default)


def _clock(seconds: float) -> str:
    total_ms = max(0, round(float(seconds) * 1000))
    hours, remainder = divmod(total_ms, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    whole_seconds, milliseconds = divmod(remainder, 1000)
    return f"{hours:02}:{minutes:02}:{whole_seconds:02}.{milliseconds:03}"


def _format_score(value: float | None, *, percent: bool = True) -> str:
    if value is None:
        return "n/a"
    return f"{value:.2%}" if percent else f"{value:.2f}"


def _write_transcript(path: Path, results: list[Any], field: str) -> str:
    lines = []
    texts = []
    for result in results:
        text = str(_value(result, field, "") or "").strip()
        if text:
            start = _clock(_value(result, "start_s", 0.0))
            lines.append(f"[{start}] {text}")
            texts.append(text)
    transcript = "\n".join(lines)
    path.write_text(transcript + ("\n" if transcript else ""), encoding="utf-8")
    return " ".join(texts)


def _write_srt(path: Path, results: list[Any]) -> None:
    entries = []
    for result in results:
        text = str(_value(result, "english_text", "") or "").strip()
        if not text:
            continue
        start = float(_value(result, "start_s", 0.0))
        end = float(_value(result, "end_s", start))
        entries.append(
            f"{len(entries) + 1}\n"
            f"{_clock(start).replace('.', ',')} --> {_clock(end).replace('.', ',')}\n"
            f"{text}"
        )
    path.write_text("\n\n".join(entries) + ("\n" if entries else ""), encoding="utf-8")


def _report_text(report: dict[str, Any]) -> str:
    asr = report["scores"]["spanish_asr"]
    translation = report["scores"]["english_translation"]
    reference_limit = report.get("reference_limit_seconds")
    processing_limit = report.get("max_seconds")
    return "\n".join(
        [
            "Single-clip evaluation",
            f"Video: {report['video']}",
            f"Language: {report['language']}",
            f"Chunks processed: {report['chunks']}",
            "Reference coverage end: "
            + (_clock(reference_limit) if reference_limit is not None else "not detected"),
            "Processing cap: "
            + (_clock(processing_limit) if processing_limit is not None else "full input"),
            f"Pipeline elapsed time: {report['elapsed_seconds']:.1f} s",
            "",
            "Spanish ASR vs. original-language reference",
            f"  WER: {_format_score(asr['wer'])} (lower is better)",
            f"  CER: {_format_score(asr['cer'])} (lower is better)",
            f"  Substitutions / deletions / insertions: "
            f"{asr['substitutions']} / {asr['deletions']} / {asr['insertions']}",
            "",
            "English subtitles vs. English reference",
            f"  WER: {_format_score(translation['wer'])} (lower is better)",
            f"  CER: {_format_score(translation['cer'])} (lower is better)",
            f"  BLEU: {_format_score(translation['bleu'], percent=False)} / 100 "
            "(higher is better)",
            f"  chrF++: {_format_score(translation['chrf++'], percent=False)} / 100 "
            "(higher is better)",
            "",
            "These automatic scores compare text similarity; review the transcript "
            "and subtitles for meaning and timing as well.",
            "",
        ]
    )


def run_evaluation(
    video_path: str | Path,
    source_reference_path: str | Path,
    english_reference_path: str | Path,
    output_dir: str | Path,
    *,
    lang: str = "es",
    whisper_model: str = "small",
    chunk_seconds: float = 5.0,
    max_seconds: float | None = None,
    beam_asr: int = 1,
    beam_mt: int = 2,
    device: str = "auto",
    audio_track: int = 0,
    no_vad: bool = False,
    pipeline_runner: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    video = Path(video_path).expanduser().resolve()
    source_reference_file = Path(source_reference_path).expanduser().resolve()
    english_reference_file = Path(english_reference_path).expanduser().resolve()
    destination = Path(output_dir).expanduser().resolve()

    for input_path in (video, source_reference_file, english_reference_file):
        if not input_path.is_file():
            raise FileNotFoundError(f"required evaluation input does not exist: {input_path}")

    source_reference = read_reference(source_reference_file)
    english_reference = read_reference(english_reference_file)
    reference_ends = [
        end
        for end in (
            _reference_end_seconds(source_reference_file),
            _reference_end_seconds(english_reference_file),
        )
        if end is not None and end > 0
    ]
    reference_limit = min(reference_ends) if reference_ends else None
    effective_max_seconds = max_seconds
    if reference_limit is not None:
        effective_max_seconds = (
            min(max_seconds, reference_limit)
            if max_seconds is not None
            else reference_limit
        )

    if pipeline_runner is None:
        from fbsubs.pipeline import run_pipeline_file

        pipeline_runner = run_pipeline_file

    started = time.perf_counter()
    results = pipeline_runner(
        str(video),
        lang,
        whisper_model=whisper_model,
        chunk_seconds=chunk_seconds,
        realtime=False,
        max_seconds=effective_max_seconds,
        beam_asr=beam_asr,
        beam_mt=beam_mt,
        device=device,
        audio_track=audio_track,
        no_vad=no_vad,
    )
    elapsed_seconds = time.perf_counter() - started
    results = list(results or [])

    destination.mkdir(parents=True, exist_ok=True)
    asr_hypothesis = _write_transcript(
        destination / "model_spanish.txt", results, "original_text"
    )
    english_hypothesis = _write_transcript(
        destination / "model_english.txt", results, "english_text"
    )
    _write_srt(destination / "model_subtitles.srt", results)

    asr_scores = score_clip(
        source_reference,
        [{"original_text": asr_hypothesis}],
        lang,
    )
    translation_scores = score_clip(
        english_reference,
        [{"original_text": english_hypothesis}],
        "en",
    )
    translation_scores.update(
        corpus_scores([english_reference], [english_hypothesis], lang="en")
    )

    report = {
        "video": str(video),
        "language": lang,
        "references": {
            "original_language": str(source_reference_file),
            "english": str(english_reference_file),
        },
        "chunks": len(results),
        "elapsed_seconds": elapsed_seconds,
        "reference_limit_seconds": reference_limit,
        "max_seconds": effective_max_seconds,
        "scores": {
            "spanish_asr": asr_scores,
            "english_translation": translation_scores,
        },
        "output_files": {
            "spanish_transcript": str(destination / "model_spanish.txt"),
            "english_transcript": str(destination / "model_english.txt"),
            "subtitles_srt": str(destination / "model_subtitles.srt"),
            "report": str(destination / "evaluation_report.txt"),
        },
    }
    (destination / "evaluation_results.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (destination / "evaluation_report.txt").write_text(
        _report_text(report),
        encoding="utf-8",
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Transcribe the Spanish clip and score ASR and English subtitles."
    )
    parser.add_argument("--video", type=Path, default=HERE / "clip.mp4")
    parser.add_argument(
        "--source-reference",
        type=Path,
        default=HERE / "original language.txt",
    )
    parser.add_argument(
        "--english-reference",
        type=Path,
        default=HERE / "original translation.txt",
    )
    parser.add_argument("--output-dir", type=Path, default=HERE / "evaluation_output")
    parser.add_argument("--lang", default="es")
    parser.add_argument("--whisper-model", default="small")
    parser.add_argument("--chunk-seconds", type=float, default=5.0)
    parser.add_argument("--max-seconds", type=float)
    parser.add_argument("--beam-asr", type=int, default=1)
    parser.add_argument("--beam-mt", type=int, default=2)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--audio-track", type=int, default=0)
    parser.add_argument("--no-vad", action="store_true")
    args = parser.parse_args()

    report = run_evaluation(
        args.video,
        args.source_reference,
        args.english_reference,
        args.output_dir,
        lang=args.lang,
        whisper_model=args.whisper_model,
        chunk_seconds=args.chunk_seconds,
        max_seconds=args.max_seconds,
        beam_asr=args.beam_asr,
        beam_mt=args.beam_mt,
        device=args.device,
        audio_track=args.audio_track,
        no_vad=args.no_vad,
    )
    print(_report_text(report), end="")
    print(f"Detailed results: {report['output_files']['report']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
