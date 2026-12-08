from types import SimpleNamespace

from fbsubs.cli import (
    _print_silence_summary,
    build_parser,
    live_command,
)


def test_run_and_live_parse_audio_and_vad_options():
    parser = build_parser()
    run_args = parser.parse_args(
        [
            "run",
            "--file",
            "match.wav",
            "--lang",
            "es",
            "--no-vad",
            "--vad-threshold",
            "0.25",
            "--audio-track",
            "2",
            "--normalize",
            "--voice-filter",
            "--channel",
            "right",
            "--debug-correct",
            "--device",
            "cpu",
            "--mt-device",
            "cuda",
            "--compute-type",
            "int8_float16",
        ]
    )
    run_defaults = parser.parse_args(["run", "--file", "match.wav", "--lang", "es"])
    live_args = parser.parse_args(
        ["live", "--lang", "es", "--no-vad", "--vad-threshold", "0.3"]
    )
    live_prompt_args = parser.parse_args(
        ["live", "--lang", "es", "--use-prompt"]
    )

    assert run_args.no_vad is True
    assert run_args.vad_threshold == 0.25
    assert run_args.audio_track == 2
    assert run_args.normalize is True
    assert run_args.voice_filter is True
    assert run_args.channel == "right"
    assert run_args.debug_correct is True
    assert run_args.device == "cpu"
    assert run_args.mt_device == "cuda"
    assert run_args.compute_type == "int8_float16"
    assert run_defaults.device == "auto"
    assert run_defaults.mt_device == "auto"
    assert run_defaults.compute_type is None
    assert run_args.use_prompt is False
    assert run_defaults.use_prompt is False
    assert live_args.no_vad is True
    assert live_args.vad_threshold == 0.3
    assert live_args.audio_track == 0
    assert live_args.channel == "mix"
    assert live_args.use_prompt is False
    assert live_args.debug_correct is False
    assert live_prompt_args.use_prompt is True


def test_live_rejects_file_only_audio_options(capsys):
    args = build_parser().parse_args(["live", "--lang", "es", "--normalize"])

    assert live_command(args) == 1
    assert "file-only options" in capsys.readouterr().out


def test_silence_summary_warns_only_when_more_than_half_are_silent(capsys):
    _print_silence_summary(
        [
            SimpleNamespace(skipped_reason="silence"),
            SimpleNamespace(skipped_reason="silence"),
            SimpleNamespace(skipped_reason="suspect"),
        ]
    )
    output = capsys.readouterr().out
    assert "Chunks skipped as silence: 2/3" in output
    assert "WARNING: most chunks are silent; try --no-vad" in output

    _print_silence_summary(
        [
            SimpleNamespace(skipped_reason="silence"),
            SimpleNamespace(skipped_reason="suspect"),
        ]
    )
    output = capsys.readouterr().out
    assert "Chunks skipped as silence: 1/2" in output
    assert "WARNING: most chunks are silent" not in output
