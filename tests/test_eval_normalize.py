from fbsubs.eval.normalize import normalize, normalize_eval_text, normalize_text


def test_eval_normalize_nfkc_casefold_and_punctuation():
    assert normalize(" ＨＥＬＬＯ, 世界 — Café!") == "hello 世界 café"
    assert normalize("esta está") == "esta está"
    assert normalize("Straße") == "strasse"


def test_eval_normalize_hyphen_and_apostrophe_as_separators():
    assert normalize("name-sake O’Neill") == "name sake o neill"


def test_arabic_normalization_matches_textnorm():
    assert normalize("أإآ ى ة", "ar") == "ااا ي ه"
    assert normalize_eval_text("أإآ ى ة", "ar") == normalize_text("أإآ ى ة", "ar")
