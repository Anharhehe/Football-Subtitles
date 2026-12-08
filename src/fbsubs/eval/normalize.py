import unicodedata

from fbsubs.textnorm import normalize as text_normalize


def normalize(text: str, lang: str | None = None) -> str:
    """Normalize evaluation text consistently for reference and hypothesis text."""
    if text is None:
        return ""

    text = unicodedata.normalize("NFKC", str(text)).casefold()
    if lang is not None and str(lang).lower() == "ar":
        text = text_normalize(text)

    output = []
    for char in text:
        category = unicodedata.category(char)
        if char.isspace():
            output.append(" ")
        elif char.isalnum():
            output.append(char)
        elif category.startswith("P") or category.startswith("S"):
            output.append(" ")
    return " ".join("".join(output).split())


normalize_text = normalize
normalize_eval_text = normalize
eval_normalize = normalize
