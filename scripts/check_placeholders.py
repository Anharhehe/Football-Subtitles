import argparse
import re

from fbsubs.config import MARIAN_MODELS, SUPPORTED_LANGS
from fbsubs.glossary import Glossary
from fbsubs.translate import MarianTranslator


FORMATS = ("ZZ{n}ZZ", "QX{n}", "[{n}]", "<{n}>", "XQ{n}X")
SENTENCE_FRAMES = {
    "ar": "يقول المعلق {placeholder} ثم يصف اللعبة: {term}.",
    "es": "El comentarista menciona {placeholder} durante la jugada: {term}.",
    "fr": "Le commentateur mentionne {placeholder} pendant l'action : {term}.",
    "de": "Der Kommentator erwähnt {placeholder} während des Spiels: {term}.",
    "it": "Il commentatore cita {placeholder} durante l'azione: {term}.",
}


def _survived(text, placeholder):
    template = re.sub(r"\d+", "{n}", placeholder, count=1)
    prefix, suffix = template.split("{n}")
    pattern = (
        r"\s*".join(re.escape(char) for char in prefix)
        + r"\s*\d+\s*"
        + r"\s*".join(re.escape(char) for char in suffix)
    )
    return re.search(pattern, text, re.IGNORECASE) is not None


def check(langs=None, device="auto"):
    glossary = Glossary.load()
    translator = MarianTranslator(device=device)
    all_scores = {}
    for lang in langs or SUPPORTED_LANGS:
        entries = glossary.entries_by_lang.get(lang, [])[:20]
        if len(entries) < 20:
            raise ValueError(f"Need 20 glossary samples for {lang}")
        translator.load(lang)
        scores = {}
        for format_string in FORMATS:
            survived = 0
            for index, entry in enumerate(entries, 1):
                placeholder = format_string.format(n=index)
                output = translator.translate(
                    SENTENCE_FRAMES[lang].format(
                        placeholder=placeholder,
                        term=entry["term"],
                    ),
                    lang,
                )
                survived += _survived(output, placeholder)
            scores[format_string] = survived
        best = max(scores, key=scores.get)
        all_scores[lang] = scores
        print(f"{lang} (model {MARIAN_MODELS[lang]}): {scores}; best={best}")
    totals = {
        format_string: sum(scores[format_string] for scores in all_scores.values())
        for format_string in FORMATS
    }
    best = max(totals, key=totals.get)
    print(f"Overall placeholder survival: {totals}; best={best}")
    return best, all_scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--langs", nargs="+", choices=SUPPORTED_LANGS)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    check(args.langs, args.device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
