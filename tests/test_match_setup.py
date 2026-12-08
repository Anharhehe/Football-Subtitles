import json

import pytest

from fbsubs.match_setup import (
    load_match,
    parse_lineup_file,
    parse_lineup_text,
    save_match,
)


def test_demo_csv_txt_json_and_pasted_text_are_equivalent():
    csv_setup, _ = parse_lineup_file("data/demo_lineups/demo.csv")
    txt_setup, _ = parse_lineup_file("data/demo_lineups/demo.txt")
    json_setup, _ = parse_lineup_file("data/demo_lineups/demo.json")
    pasted_setup, _ = parse_lineup_text(
        open("data/demo_lineups/demo.txt", encoding="utf-8").read()
    )
    assert csv_setup == txt_setup == json_setup == pasted_setup


def test_bad_lines_warn_and_empty_input_raises():
    setup, warnings = parse_lineup_text(
        "Home: Northport\nx Unknown Player\n9 Tomas Brenner\n"
    )
    assert setup.home_team == "Northport"
    assert warnings
    with pytest.raises(ValueError):
        parse_lineup_text("")


def test_bom_arabic_and_round_trip(tmp_path):
    csv_file = tmp_path / "lineup.csv"
    csv_file.write_text(
        "\ufeffteam,name,number,position,aliases\n"
        "Al Ahly,محمد صلاح,11,FW,مو صلاح\n",
        encoding="utf-8",
    )
    setup, _ = parse_lineup_file(str(csv_file))
    assert setup.players[0].name == "محمد صلاح"
    saved = tmp_path / "match.json"
    save_match(setup, saved)
    assert load_match(saved) == setup
