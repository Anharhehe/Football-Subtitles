import json
import os
import subprocess
import sys
from pathlib import Path

from fbsubs.cli import main


def test_builtin_home_and_away_aliases_and_setup_labels(tmp_path, monkeypatch, capsys):
    output = tmp_path / "builtin.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "fbsubs",
            "setup",
            "--builtin-home",
            "Real Madrid",
            "--builtin-away",
            "Barcelona",
            "--out",
            str(output),
        ],
    )

    assert main() == 0

    stdout = capsys.readouterr().out
    assert "Home: Real Madrid" in stdout
    assert "Away: Barcelona" in stdout
    setup = json.loads(output.read_text(encoding="utf-8"))
    assert setup["team_aliases"]["Real Madrid"] == [
        "Real",
        "Los Blancos",
        "Madrid",
        "ريال مدريد",
    ]
    assert setup["team_aliases"]["Barcelona"] == [
        "Barça",
        "FC Barcelona",
        "برشلونة",
    ]


def test_setup_show_prints_both_arabic_and_latin_players_with_legacy_encoding():
    project_root = Path(__file__).resolve().parents[1]
    match_path = project_root / "matches" / "t_ar.json"
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "cp1252"

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "fbsubs.cli",
            "setup-show",
            "--match",
            str(match_path),
        ],
        cwd=project_root,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "Away: Barcelona" in result.stdout
    assert "فينيسيوس جونيور" in result.stdout
    assert "Robert Lewandowski" in result.stdout


def test_setup_show_reports_missing_match_without_traceback(monkeypatch, capsys):
    monkeypatch.setattr(
        sys,
        "argv",
        ["fbsubs", "setup-show", "--match", "matches/not-a-match.json"],
    )

    assert main() == 1

    stdout = capsys.readouterr().out
    assert "Match file not found" in stdout
    assert "Traceback" not in stdout
