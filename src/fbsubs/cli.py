import argparse
import json
import os
from pathlib import Path
import sys

import psutil

from .config import SUPPORTED_LANGS
from .match_setup import (
    get_builtin_team,
    interactive_setup,
    load_match,
    parse_lineup_file,
    parse_lineup_text,
    save_match,
)
from .pipeline import build_context, run_pipeline, run_pipeline_file
from .sources import LiveSource, list_input_devices
from .timing import summarize


def format_stats(summary):
    fields = (
        "asr_ms",
        "correction_ms",
        "translate_ms",
        "restore_ms",
        "processing_ms",
        "delay_ms",
        "true_delay_ms",
    )
    print(
        "n_chunks:", summary["n_chunks"],
        "n_skipped:", summary["n_skipped"],
        "mean_rtf:", f"{summary['mean_rtf']:.3f}",
    )
    print("stage           mean     median   p95      max")
    for field in fields:
        stats = summary[field]
        print(
            f"{field:<16} "
            f"{stats['mean']:>7.1f}  "
            f"{stats['median']:>7.1f}  "
            f"{stats['p95']:>7.1f}  "
            f"{stats['max']:>7.1f}"
        )
    print(
        "total_name_matches:", summary["total_name_matches"],
        "total_glossary_hits:", summary["total_glossary_hits"],
        "placeholder_fallbacks:", summary["placeholder_fallbacks"],
    )


def timestamp(seconds):
    minutes, remainder = divmod(seconds, 60)
    return f"{int(minutes):02d}:{remainder:04.1f}"


def default_output(file_path, lang):
    return str(Path("outputs") / f"{Path(file_path).stem}_{lang}.jsonl")


def add_common_run_options(parser):
    parser.add_argument("--lang", required=True, choices=SUPPORTED_LANGS)
    parser.add_argument("--model", default="small")
    parser.add_argument("--chunk-seconds", type=float, default=5.0)
    parser.add_argument("--beam-asr", type=int, default=1)
    parser.add_argument("--beam-mt", type=int, default=2)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument(
        "--mt-device", choices=("auto", "cpu", "cuda"), default="auto"
    )
    parser.add_argument(
        "--compute-type",
        help="faster-whisper compute type (default: float16 on CUDA, int8 on CPU)",
    )
    parser.add_argument("--match")
    parser.add_argument("--glossary-file")
    parser.add_argument("--no-correct", action="store_true")
    parser.add_argument("--debug-correct", action="store_true")
    parser.add_argument("--use-prompt", action="store_true")
    parser.add_argument("--no-vad", action="store_true")
    parser.add_argument("--vad-threshold", type=float, default=0.5)
    parser.add_argument("--audio-track", type=int, default=0)
    parser.add_argument("--normalize", action="store_true")
    parser.add_argument("--voice-filter", action="store_true")
    parser.add_argument("--channel", choices=("mix", "left", "right"), default="mix")


def add_run_parser(subparsers):
    parser = subparsers.add_parser("run")
    parser.add_argument("--file", required=True)
    add_common_run_options(parser)
    parser.add_argument("--realtime", action="store_true")
    parser.add_argument("--max-seconds", type=float)
    parser.add_argument("--out")


def _append_result(output, result):
    with output.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(result.to_dict(), ensure_ascii=False) + "\n")
        handle.flush()


def _print_result(result):
    print(
        f"[{timestamp(result.start_s)}-{timestamp(result.end_s)}] "
        f"({result.lang}) ASR {result.asr_ms:.0f}ms | "
        f"MT {result.translate_ms:.0f}ms | delay {result.delay_ms:.0f}ms",
        flush=True,
    )
    print(f"  ORIGINAL : {result.original_text}", flush=True)
    if result.corrected_text and result.corrected_text != result.original_text:
        print(f"  CORRECTED: {result.corrected_text}", flush=True)
    for hit in result.glossary_hits:
        print(f"  SLANG    : {hit['term']} -> {hit['english']}", flush=True)
    print(f"  ENGLISH  : {result.english_text}", flush=True)


def write_summary(output_path, summary):
    output = Path(output_path)
    summary_path = output.parent / f"{output.stem}_summary.json"
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    return summary_path


def _print_silence_summary(results):
    silent_chunks = sum(result.skipped_reason == "silence" for result in results)
    print(f"Chunks skipped as silence: {silent_chunks}/{len(results)}", flush=True)
    if results and silent_chunks > len(results) / 2:
        print(
            "WARNING: most chunks are silent; try --no-vad, --normalize, "
            "--voice-filter, --audio-track or --channel",
            flush=True,
        )


def _finish_run(results, output_path):
    summary = summarize(results)
    format_stats(summary)
    _print_silence_summary(results)
    summary_path = write_summary(output_path, summary)
    process = psutil.Process(os.getpid())
    print(f"RSS memory: {process.memory_info().rss / (1024 * 1024):.1f} MB")
    print(f"Log: {output_path}")
    print(f"Summary: {summary_path}")


def run_command(args):
    output_path = args.out or default_output(args.file, args.lang)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("", encoding="utf-8")
    results = []

    def on_result(result):
        results.append(result)
        _print_result(result)
        _append_result(output, result)

    try:
        results = run_pipeline_file(
            args.file,
            args.lang,
            whisper_model=args.model,
            chunk_seconds=args.chunk_seconds,
            realtime=args.realtime,
            max_seconds=args.max_seconds,
            beam_asr=args.beam_asr,
            beam_mt=args.beam_mt,
            device=args.device,
            mt_device=args.mt_device,
            compute_type=args.compute_type,
            on_result=on_result,
            match_path=args.match,
            glossary_extra=args.glossary_file,
            correct=not args.no_correct,
            use_prompt=args.use_prompt,
            debug_correct=args.debug_correct,
            no_vad=args.no_vad,
            vad_threshold=args.vad_threshold,
            audio_track=args.audio_track,
            normalize=args.normalize,
            voice_filter=args.voice_filter,
            channel=args.channel,
        )
    except KeyboardInterrupt:
        print("\nStopped by Ctrl+C", flush=True)
    except FileNotFoundError as exc:
        message = str(exc)
        if "Match file not found" not in message and not message.startswith("File not found:"):
            message = f"File not found: {args.file}"
        print(message, flush=True)
        return 1
    except RuntimeError as exc:
        print(str(exc), flush=True)
        return 1
    except ValueError as exc:
        print(str(exc), flush=True)
        return 1

    _finish_run(results, output_path)
    return 0


def _parse_setup(args, parser):
    selected = sum(bool(value) for value in (args.file, args.text is not None, args.interactive))
    home_builtin = get_builtin_team(args.builtin_home) if args.builtin_home else None
    away_builtin = get_builtin_team(args.builtin_away) if args.builtin_away else None
    if args.builtin_home and not home_builtin:
        parser.error(f"Unknown built-in home team: {args.builtin_home}")
    if args.builtin_away and not away_builtin:
        parser.error(f"Unknown built-in away team: {args.builtin_away}")
    if selected > 1 or (selected == 0 and not (home_builtin or away_builtin)):
        parser.error("Choose exactly one of --file, --text, or --interactive")

    home = home_builtin["name"] if home_builtin else args.home
    away = away_builtin["name"] if away_builtin else args.away
    warnings = []
    if args.file:
        setup, warnings = parse_lineup_file(args.file, home=home, away=away)
    elif args.text is not None:
        setup, warnings = parse_lineup_text(args.text, home=home, away=away)
    elif args.interactive:
        setup = interactive_setup()
        setup.home_team = home or setup.home_team
        setup.away_team = away or setup.away_team
        setup.match_id = (
            f"{setup.home_team.lower().replace(' ', '-')}-vs-"
            f"{setup.away_team.lower().replace(' ', '-')}"
        ).strip("-")
    else:
        setup, warnings = parse_lineup_text(
            f"Home: {home or ''}\nAway: {away or ''}"
        )
    for team in (home_builtin, away_builtin):
        if team:
            aliases = setup.team_aliases.setdefault(team["name"], [])
            aliases.extend(alias for alias in team.get("aliases", []) if alias not in aliases)
    return setup, warnings


def setup_command(args, parser):
    try:
        setup, warnings = _parse_setup(args, parser)
        save_match(setup, args.out)
    except (OSError, ValueError) as exc:
        print(f"Could not read lineup: {exc}")
        return 1
    print(f"Home: {setup.home_team}")
    print(f"Away: {setup.away_team}")
    print(f"Players: {len(setup.players)}")
    for warning in warnings:
        print(f"WARNING: {warning}")
    print(f"Saved match: {args.out}")
    return 0


def setup_show_command(args):
    try:
        setup = load_match(args.match)
    except (FileNotFoundError, ValueError) as exc:
        print(str(exc))
        return 1
    print(f"Match: {setup.match_id}")
    print(f"Home: {setup.home_team}")
    print(f"Away: {setup.away_team}")
    for team in (setup.home_team, setup.away_team):
        print(f"{team}:")
        for player in setup.players:
            if player.team == team:
                number = f"{player.number} " if player.number is not None else ""
                position = f" ({player.position})" if player.position else ""
                aliases = f" | {', '.join(player.aliases)}" if player.aliases else ""
                print(f"  {number}{player.name}{position}{aliases}")
        aliases = setup.team_aliases.get(team, [])
        if aliases:
            print(f"  Team aliases: {', '.join(aliases)}")
    if setup.staff:
        print(f"Staff: {', '.join(setup.staff)}")
    return 0


def add_setup_parser(subparsers):
    parser = subparsers.add_parser("setup")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--file")
    source.add_argument("--text")
    source.add_argument("--interactive", action="store_true")
    parser.add_argument("--home")
    parser.add_argument("--away")
    parser.add_argument("--builtin-home")
    parser.add_argument("--builtin-away")
    parser.add_argument("--out", required=True)
    return parser


def summarize_command(args):
    results = []
    try:
        with Path(args.log).open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    results.append(type("Result", (), json.loads(line)))
    except FileNotFoundError:
        print(f"File not found: {args.log}")
        return 1
    format_stats(summarize(results))
    return 0


def live_command(args):
    if (
        args.audio_track != 0
        or args.normalize
        or args.voice_filter
        or args.channel != "mix"
    ):
        print(
            "Audio track, normalization, voice filtering, and channel selection "
            "are file-only options; use them with 'run'.",
            flush=True,
        )
        return 1
    output_path = args.out or f"outputs/live_{args.lang}.jsonl"
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("", encoding="utf-8")
    results = []
    source = LiveSource(
        device_index=args.device_index,
        chunk_seconds=args.chunk_seconds,
        duration_s=args.duration,
    )

    def on_result(result):
        results.append(result)
        _print_result(result)
        _append_result(output, result)

    try:
        context = build_context(
            match_path=args.match,
            glossary_extra=args.glossary_file,
            use_prompt=args.use_prompt,
            correct=not args.no_correct,
            debug_correct=args.debug_correct,
        )
        results = run_pipeline(
            source,
            args.lang,
            ctx=context,
            whisper_model=args.model,
            chunk_seconds=args.chunk_seconds,
            beam_asr=args.beam_asr,
            beam_mt=args.beam_mt,
            device=args.device,
            mt_device=args.mt_device,
            compute_type=args.compute_type,
            on_result=on_result,
            source="live",
            no_vad=args.no_vad,
            vad_threshold=args.vad_threshold,
        )
    except KeyboardInterrupt:
        print("\nStopped by Ctrl+C", flush=True)
    except (RuntimeError, ValueError, FileNotFoundError) as exc:
        message = str(exc)
        if "Match file not found" not in message and isinstance(exc, FileNotFoundError):
            message = f"File not found: {message}"
        print(message, flush=True)
        return 1
    finally:
        source.close()
    _finish_run(results, output_path)
    return 0


def serve_command(args):
    os.environ["FBSUBS_DEMO"] = "1" if args.demo else "0"
    import uvicorn

    from .server.app import app

    print(f"Serving Football Subtitles at http://{args.host}:{args.port}/", flush=True)
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


def ask_command(args):
    from .server.llm import get_llm
    from .server.rag import answer_question
    from .server.store import TranscriptStore

    store = TranscriptStore()
    try:
        answer = answer_question(store, get_llm(), args.session, args.question)
    except KeyError:
        print(f"Session not found: {args.session}", flush=True)
        return 1
    finally:
        store.close()

    print(answer.answer)
    for citation in answer.citations:
        start_s = citation.get("start_s")
        if start_s is None:
            print(f"  [{citation['id']}] {citation.get('english', '')}")
        else:
            minutes, seconds = divmod(int(start_s), 60)
            print(
                f"  [{citation['id']} @ {minutes:02}:{seconds:02}] "
                f"{citation.get('english', '')}"
            )
    return 0


def export_command(args):
    from .server.export import render_export
    from .server.store import TranscriptStore

    store = TranscriptStore()
    try:
        if not any(item["id"] == args.session for item in store.list_sessions()):
            print(f"Session not found: {args.session}", flush=True)
            return 1
        body, _ = render_export(store, args.session, args.format)
    except ValueError as error:
        print(str(error), flush=True)
        return 1
    finally:
        store.close()

    output = Path(args.out)
    try:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(body, encoding="utf-8")
    except OSError as error:
        print(f"Could not write export: {error}", flush=True)
        return 1
    print(f"Exported session {args.session} to {output}", flush=True)
    return 0


def build_parser():
    parser = argparse.ArgumentParser(prog="python -m fbsubs.cli")
    subparsers = parser.add_subparsers(dest="command")
    add_run_parser(subparsers)
    add_setup_parser(subparsers)
    show = subparsers.add_parser("setup-show")
    show.add_argument("--match", required=True)
    summarize = subparsers.add_parser("summarize")
    summarize.add_argument("--log", required=True)
    download = subparsers.add_parser("download-models")
    download.add_argument("--whisper-model", default="small")
    live = subparsers.add_parser("live")
    add_common_run_options(live)
    live.add_argument("--device-index", type=int)
    live.add_argument("--duration", type=float)
    live.add_argument("--out")
    devices = subparsers.add_parser("list-devices")
    evaluate = subparsers.add_parser("eval-names")
    evaluate.add_argument("--tests")
    evaluate.add_argument("--match", required=True)
    evaluate.add_argument("--all", action="store_true")
    serve = subparsers.add_parser("serve")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--demo", action="store_true")
    ask = subparsers.add_parser("ask")
    ask.add_argument("--session", required=True)
    ask.add_argument("--question", required=True)
    export = subparsers.add_parser("export")
    export.add_argument("--session", required=True)
    export.add_argument("--format", choices=("srt", "txt", "json"), required=True)
    export.add_argument("--out", required=True)
    return parser


def _ensure_utf8_stdout():
    encoding = getattr(sys.stdout, "encoding", None)
    if encoding and encoding.lower().replace("-", "") != "utf8":
        reconfigure = getattr(sys.stdout, "reconfigure", None)
        if reconfigure:
            reconfigure(encoding="utf-8", errors="backslashreplace")


def main():
    _ensure_utf8_stdout()
    parser = build_parser()
    args = parser.parse_args()
    if args.command is None:
        parser.print_help()
        return 0
    if args.command == "run":
        return run_command(args)
    if args.command == "setup":
        return setup_command(args, parser)
    if args.command == "setup-show":
        return setup_show_command(args)
    if args.command == "summarize":
        return summarize_command(args)
    if args.command == "live":
        return live_command(args)
    if args.command == "list-devices":
        for device in list_input_devices():
            print(
                f"{device['index']}: {device['name']} "
                f"(inputs={device['channels']}, rate={device['default_rate']})"
            )
        return 0
    if args.command == "download-models":
        from scripts.download_models import download_models
        return download_models(args.whisper_model)
    if args.command == "eval-names":
        from scripts.eval_names import evaluate
        return evaluate(args.tests, args.match, run_all=args.all)
    if args.command == "serve":
        return serve_command(args)
    if args.command == "ask":
        return ask_command(args)
    if args.command == "export":
        return export_command(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
