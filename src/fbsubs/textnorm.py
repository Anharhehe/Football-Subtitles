import re
import unicodedata


_SPECIAL_LETTERS = str.maketrans({
    "ß": "ss",
    "ø": "o",
    "ł": "l",
    "đ": "d",
    "æ": "ae",
    "œ": "oe",
})
_ARABIC_UNIFY = str.maketrans({
    "أ": "ا", "إ": "ا", "آ": "ا", "ى": "ي", "ة": "ه", "ـ": "",
})
_SPACE_RE = re.compile(r"\s+")
_ELONGATION_RE = re.compile(r"(.)\1{2,}", re.IGNORECASE | re.DOTALL)


def normalize(text: str) -> str:
    text = text.lower().translate(_SPECIAL_LETTERS)
    text = unicodedata.normalize("NFKD", text)
    text = "".join(char for char in text if not unicodedata.combining(char))
    text = text.translate(_ARABIC_UNIFY)
    text = re.sub(r"['’\-]", " ", text)
    return _SPACE_RE.sub(" ", text).strip()


def collapse_elongation(text: str) -> str:
    return _ELONGATION_RE.sub(r"\1", text)


def key(text: str) -> str:
    return collapse_elongation(normalize(text))


def skeleton(word: str, lang: str | None = None) -> str:
    text = normalize(word)
    output = []
    index = 0
    while index < len(text):
        pair = text[index:index + 2]
        if pair in ("ph", "th", "sh", "ch"):
            mapped_pair = {"ph": "f", "th": "t", "sh": "ks", "ch": "ks"}[pair]
            for mapped_char in mapped_pair:
                if not output or output[-1] != mapped_char:
                    output.append(mapped_char)
            index += 2
            continue

        char = text[index]
        if lang == "es" and char == "v":
            mapped = "b"
        elif lang == "de" and char == "w":
            mapped = "f"
        elif char in "bpب":
            mapped = "b"
        elif char in "fvف":
            mapped = "f"
        elif char == "c" and index + 1 < len(text) and text[index + 1] in "eiy":
            mapped = "s"
        elif char in "kqgjcقغجخك":
            mapped = "k"
        elif char in "szسصثذظ":
            mapped = "s"
        elif char in "tdطض":
            mapped = "t"
        elif char == "ش":
            mapped = "x"
        elif char in "lmnr":
            mapped = char
        elif char == "ل":
            mapped = "l"
        elif char == "م":
            mapped = "m"
        elif char == "ن":
            mapped = "n"
        elif char == "ر":
            mapped = "r"
        elif char == "x":
            mapped = "ks"
        elif char in "aeiouwyhاويءئؤعحه":
            mapped = ""
        else:
            mapped = ""
        if mapped:
            for mapped_char in mapped:
                if not output or output[-1] != mapped_char:
                    output.append(mapped_char)
        index += 1
    return "".join(output)
