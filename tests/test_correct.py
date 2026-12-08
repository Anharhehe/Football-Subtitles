from fbsubs.correct import Corrector
from fbsubs.glossary import Glossary
from fbsubs.match_setup import MatchSetup, Player, parse_lineup_file


def make_corrector(stopwords=None, terms=None):
    setup, _ = parse_lineup_file("data/demo_lineups/demo.csv")
    return Corrector(
        setup,
        {"es": set(stopwords or [])},
        {"es": set(terms or [])},
    )


def test_fictional_name_correction_exact_and_positions():
    corrector = make_corrector()
    assert corrector.correct("tomas brener", "es").text == "Tomas Brenner"
    assert corrector.correct("kofi mensara", "es").text == "Kofi Mensarah"
    assert corrector.correct("Tomas Brenner", "es").text == "Tomas Brenner"
    result = corrector.correct("¡tomas brener, pasa!", "es")
    assert result.text == "¡Tomas Brenner, pasa!"


def test_corrects_multiple_names_and_keeps_match_offsets():
    result = make_corrector().correct(
        "tomas brener pasa kofi mensara", "es"
    )
    assert result.text == "Tomas Brenner pasa Kofi Mensarah"
    assert len(result.matches) == 2
    assert result.matches[0].start < result.matches[1].start


def test_stopword_glossary_guard_and_empty_input():
    corrector = make_corrector(
        stopwords={"brennr"},
        terms={"golazo"},
    )
    assert corrector.correct("brennr", "es").text == "brennr"
    assert corrector.correct("golazo", "es").text == "golazo"
    assert corrector.correct("", "es").text == ""


def test_ambiguous_names_are_skipped():
    setup = MatchSetup(
        "match",
        "North",
        "South",
        [
            Player("Mara Smit", "North"),
            Player("Mara Smít", "South"),
        ],
        {},
        [],
        "2026-01-01T00:00:00+00:00",
    )
    result = Corrector(setup, {}, {}).correct("mara smit", "es")
    assert result.text == "mara smit"
    assert not result.matches


def test_arabic_script_name_can_match_latin_lineup():
    setup = MatchSetup(
        "match",
        "North",
        "South",
        [Player("Vin\u00edcius J\u00fanior", "North")],
        {},
        [],
        "2026-01-01T00:00:00+00:00",
    )
    result = Corrector(setup, {}, {}).correct("فينيسيوس جونيور", "ar")
    assert result.text == "Vin\u00edcius J\u00fanior"
    assert result.matches[0].method == "phonetic"


def test_language_specific_and_near_skeleton_name_corrections():
    setup = MatchSetup(
        "match",
        "North",
        "South",
        [Player("Karim Benzema", "North"), Player("Arnold", "South")],
        {},
        [],
        "2026-01-01T00:00:00+00:00",
    )
    corrector = Corrector(setup, {}, {})

    assert corrector.correct("venzema", "es").text == "Benzema"
    assert corrector.correct("arnal", "de").text == "arnal"


def test_debug_correction_logs_each_accepted_match(capsys):
    setup = MatchSetup(
        "match",
        "North",
        "South",
        [Player("Karim Benzema", "North")],
        {},
        [],
        "2026-01-01T00:00:00+00:00",
    )
    corrector = Corrector(setup, {}, {}, debug=True)

    assert corrector.correct("venzema", "es").text == "Benzema"

    output = capsys.readouterr().out
    assert "original='venzema'" in output
    assert "replacement='Benzema'" in output
    assert "score=" in output
    assert "method=" in output
