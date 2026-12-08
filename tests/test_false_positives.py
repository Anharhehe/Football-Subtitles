import json

from fbsubs.correct import Corrector, load_stopwords
from fbsubs.glossary import Glossary
from fbsubs.match_setup import load_match, parse_lineup_file


def test_clean_sentences_are_unchanged():
    setup, _ = parse_lineup_file("data/demo_lineups/demo.json")
    glossary = Glossary.load()
    for lang in ("ar", "es", "fr", "de", "it"):
        corrector = Corrector(
            setup,
            {lang: load_stopwords(lang)},
            {lang: glossary.terms(lang)},
        )
        with open(f"data/name_tests/clean_{lang}.jsonl", encoding="utf-8") as handle:
            samples = [json.loads(line) for line in handle if line.strip()]
        assert len(samples) >= 20
        assert all(
            corrector.correct(sample["raw"], lang).text == sample["raw"]
            for sample in samples
        )


def test_match2_commentary_does_not_match_unrelated_players():
    setup = load_match("matches/match2.json")
    glossary = Glossary.load()
    corrector = Corrector(
        setup,
        {"es": load_stopwords("es")},
        {"es": glossary.terms("es")},
    )
    samples = (
        "se descapa la pelota y va Modrić, va! Señora, sí señores, va Modrić",
        "y va, habilita a Vinicius, va Vinicius, vino para Benzema",
    )

    results = [corrector.correct(text, "es").text for text in samples]

    assert all("Harvey Elliott" not in text for text in results)
    assert all("Asensio" not in text for text in results)
    assert results[0] == samples[0]
    assert results[1] == (
        "y va, habilita a Vinícius, va Vinícius, vino para Benzema"
    )
