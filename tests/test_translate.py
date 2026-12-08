import pytest

from fbsubs.translate import MarianTranslator


def test_empty_translation_does_not_load_model():
    translator = MarianTranslator()
    assert translator.translate("", "es") == ""
    assert translator.cache == {}


@pytest.mark.slow
def test_real_translation():
    translator = MarianTranslator()
    result = translator.translate("Hola, buenos días", "es")
    assert isinstance(result, str)
    assert result.strip()
