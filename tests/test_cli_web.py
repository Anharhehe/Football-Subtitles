import json
from types import SimpleNamespace

from fbsubs.cli import build_parser, export_command
from fbsubs.server.store import TranscriptStore


def test_web_cli_commands_parse_expected_options():
    parser = build_parser()
    serve = parser.parse_args(["serve", "--host", "0.0.0.0", "--port", "9000", "--demo"])
    ask = parser.parse_args([
        "ask",
        "--session",
        "session-id",
        "--question",
        "Who scored first?",
    ])
    export = parser.parse_args([
        "export",
        "--session",
        "session-id",
        "--format",
        "json",
        "--out",
        "outputs\\transcript.json",
    ])

    assert (serve.host, serve.port, serve.demo) == ("0.0.0.0", 9000, True)
    assert (ask.session, ask.question) == ("session-id", "Who scored first?")
    assert (export.session, export.format, export.out) == (
        "session-id",
        "json",
        "outputs\\transcript.json",
    )


def test_export_command_writes_utf8_export(tmp_path, monkeypatch, capsys):
    store = TranscriptStore(tmp_path / "cli.sqlite")
    match_id = store.create_match({
        "home_team": "Liverpool",
        "away_team": "Real Madrid",
        "players": [],
    })
    session_id = store.create_session(match_id, "es", "file", "clip.mp4")
    monkeypatch.setattr(
        "fbsubs.server.store.TranscriptStore",
        lambda: store,
    )
    output = tmp_path / "nested" / "transcript.json"

    result = export_command(SimpleNamespace(
        session=session_id,
        format="json",
        out=str(output),
    ))

    assert result == 0
    assert json.loads(output.read_text(encoding="utf-8")) == []
    assert "Exported session" in capsys.readouterr().out
    store.close()
