from fbsubs.glossary import Glossary
from fbsubs.server.tagger import tag_text


def test_english_event_patterns_and_goalkeeper_false_friends():
    glossary = Glossary.load()
    assert "goal" in tag_text("scores!", "", "en", glossary)
    assert "goal" in tag_text("A goal!", "", "en", glossary)
    for text in (
        "The goalkeeper saves it.",
        "A goal kick.",
        "A goal line.",
        "Goal kicks are restarted.",
        "The goal lines are painted.",
    ):
        assert "goal" not in tag_text(text, "", "en", glossary)


def test_english_tags_cover_match_events():
    tags = tag_text(
        "VAR confirms a penalty, then the substitute comes on after a red card.",
        "",
        "en",
        Glossary.load(),
    )

    assert {"var", "penalty", "substitution", "redcard"} <= set(tags)


def test_glossary_event_tags_cover_all_supported_languages():
    glossary = Glossary.load()
    assert "goal" in tag_text("", "gol de Vinicius", "es", glossary)
    examples = {
        "es": ("golazo y tarjeta roja", {"goal", "redcard"}),
        "fr": ("but et carton jaune", {"goal", "yellowcard"}),
        "de": ("Tor und Rote Karte", {"goal", "redcard"}),
        "it": ("rete e fuorigioco", {"goal", "offside"}),
        "ar": ("هدف وبطاقة حمراء", {"goal", "redcard"}),
    }

    for lang, (text, expected) in examples.items():
        assert expected <= set(tag_text("", text, lang, glossary))


def test_glossary_terms_require_whole_word_matches():
    tags = tag_text("", "Agolazo", "es", Glossary.load())
    assert "goal" not in tags
