from fbsubs.config import PROMPT_MAX_CHARS
from fbsubs.match_setup import build_prompt, parse_lineup_file
from fbsubs.pipeline import build_context


def test_prompt_is_bounded_and_name_only():
    setup, _ = parse_lineup_file("data/demo_lineups/demo.csv")
    prompt = build_prompt(setup, "es")
    assert len(prompt) <= PROMPT_MAX_CHARS
    assert prompt.startswith("FC Northport, Dynamo Valley")
    assert all(char not in prompt for char in ".!?;:")


def test_empty_setup_prompt():
    assert build_prompt(None, "es") == ""


def test_lineup_prompt_is_opt_in():
    setup, _ = parse_lineup_file("data/demo_lineups/demo.json")
    match_path = "data/demo_lineups/demo.json"

    assert build_context(match_path).prompt == ""
    assert build_context(match_path, use_prompt=True).prompt == build_prompt(setup, "")
    assert build_context(match_path, debug_correct=True).corrector.debug is True
