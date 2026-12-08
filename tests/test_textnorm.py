from fbsubs.textnorm import key, normalize, skeleton


def test_normalization_and_elongation():
    assert normalize("Vinícius") == "vinicius"
    assert key("goooool") == "gol"
    assert normalize("أإآ ى ة") == "ااا ي ه"


def test_latin_and_arabic_skeletons_match():
    assert skeleton("Messi") == skeleton("ميسي") == "ms"
    assert skeleton("Vinícius") == skeleton("فينيسيوس") == "fns"


def test_skeleton_applies_language_specific_consonant_mappings():
    assert skeleton("Venzema", "es") == skeleton("Benzema", "es")
    assert skeleton("Wolff", "de") == skeleton("Folff", "de")
