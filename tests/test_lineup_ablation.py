import pytest

from fbsubs.eval.stress import (
    build_lineup_ablations,
    parse_settings_matrix,
    run_lineup_ablation,
)
from fbsubs.match_setup import parse_lineup_text


def _setup():
    setup, _ = parse_lineup_text(
        "\n".join(
            ["Home: North", "Away: South"]
            + [f"{number} Home Player{number}" for number in range(1, 12)]
            + [f"{number} Away Player{number}" for number in range(1, 12)]
        )
    )
    return setup


def test_lineup_ablations_are_seeded_and_keep_full_references_without_zero_prompt():
    setup = _setup()
    first = build_lineup_ablations(setup, seed=19)
    second = build_lineup_ablations(setup, seed=19)

    assert [row["completeness"] for row in first] == [100, 50, 25, 0]
    assert [len(row["players"]) for row in first] == [22, 11, 6, 0]
    assert [row["inserted_names"] for row in first] == [
        row["inserted_names"] for row in second
    ]
    assert all(row["reference_names"] == tuple(player.name for player in setup.players)
               for row in first)
    assert first[-1]["prompt"] == ""
    assert first[-1]["inserted_names"] == ()
    assert len(setup.players) == 22


def test_lineup_ablation_runner_passes_full_lineup_reference_to_callback():
    setup = _setup()
    seen = []

    rows = run_lineup_ablation(setup, lambda scenario: seen.append(scenario) or "done")

    assert [row["result"] for row in rows] == ["done"] * 4
    assert all(row["reference_names"] == tuple(p.name for p in setup.players) for row in seen)
    assert seen[-1]["inserted_names"] == ()


def test_settings_matrix_expands_grid_and_guards_large_runs():
    messages = []
    matrix = parse_settings_matrix(
        "small,base", "on,off", "lineup", "3,5",
        printer=messages.append,
    )
    assert len(matrix) == 8
    assert matrix[0] == {"model": "small", "vad": True, "prompt": "lineup", "chunk": 3}
    assert messages == ["Settings matrix: 8 runs"]

    with pytest.raises(ValueError, match="pass yes=True"):
        parse_settings_matrix("a,b,c", "on,off", "x", "3,5,7",
                              printer=messages.append)
    assert len(parse_settings_matrix("a,b,c", "on,off", "x", "3,5,7", yes=True,
                                     printer=messages.append)) == 18
