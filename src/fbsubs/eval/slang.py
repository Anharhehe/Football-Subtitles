import re
from collections.abc import Iterable, Mapping
from typing import Any, Callable

from fbsubs.config import PLACEHOLDER_FORMAT
from fbsubs.pipeline import build_context, translate_text

from .normalize import normalize


PLACEHOLDER_RE = re.compile(r"ZZ\s*(\d+)\s*ZZ", re.IGNORECASE)


def whole_word(text: str, lang: str | None = None) -> str:
    return normalize(text, lang)


def expect_any(text: str, alternatives: Iterable[str], lang: str | None = None) -> bool:
    haystack = " " + whole_word(text, lang) + " "
    for alternative in alternatives:
        needle = whole_word(str(alternative), lang)
        if needle and re.search(r"(?<!\w)" + re.escape(needle) + r"(?!\w)", haystack):
            return True
    return False


def placeholder_leftovers(text: str) -> list[str]:
    return [match.group(0) for match in PLACEHOLDER_RE.finditer(str(text or ""))]


def count_placeholder_fallback(translated: str, protected: Any = None) -> int:
    leftovers = placeholder_leftovers(translated)
    if protected is not None:
        mapping = getattr(protected, "mapping", {})
        count = sum(1 for placeholder in mapping if placeholder not in str(translated))
        # A translated placeholder that remains in the output is also a fallback.
        return count + len(leftovers)
    return len(leftovers)


class StubTranslator:
    """Deterministic translator for slang tests; never downloads a model."""

    def __init__(self, translations: Mapping[str, str] | None = None, default: str = "") -> None:
        self.translations = dict(translations or {})
        self.default = default
        self.calls = []

    def translate(self, text: str, lang: str, beam_size: int = 2) -> str:
        self.calls.append({"text": text, "lang": lang, "beam_size": beam_size})
        key = normalize(text, lang)
        for source, target in self.translations.items():
            if normalize(source, lang) == key:
                return target
        return self.default


def _translator_call(translator: Any, text: str, lang: str, beam_size: int) -> str:
    try:
        return str(translator.translate(text, lang, beam_size=beam_size))
    except TypeError:
        return str(translator.translate(text, lang))


def evaluate_slang_pair(source: str, alternatives: Iterable[str], lang: str,
                        translator: Any, ctx: Any = None, glossary_on: bool = True,
                        beam_mt: int = 2) -> dict:
    ctx = ctx or build_context(correct=False)
    if not glossary_on:
        translated = _translator_call(translator, source, lang, beam_mt)
        placeholder_count = len(placeholder_leftovers(translated))
        fallback = False
    else:
        translated = translate_text(source, lang, ctx, translator, beam_mt)
        placeholder_count = len(placeholder_leftovers(translated))
        fallback = placeholder_count > 0
    return {
        "source": source,
        "translated": translated,
        "alternatives": list(alternatives),
        "matched": expect_any(translated, alternatives, lang),
        "fallback": fallback,
        "placeholder_fallback_count": placeholder_count,
        "leftovers": placeholder_leftovers(translated),
    }


def evaluate_slang_pairs(pairs: Iterable[Mapping[str, Any]], lang: str,
                         translator: Any, ctx: Any = None,
                         beam_mt: int = 2) -> dict:
    ctx = ctx or build_context(correct=False)
    rows = []
    matched = 0
    fallbacks = 0
    for pair in pairs:
        source = str(pair.get("source", pair.get("text", pair.get("term", ""))))
        alternatives = pair.get("expected", pair.get("alternatives", pair.get("english", [])))
        if isinstance(alternatives, str):
            alternatives = [alternatives]
        row = evaluate_slang_pair(source, alternatives, lang, translator, ctx, True, beam_mt)
        rows.append(row)
        matched += int(row["matched"])
        fallbacks += int(row["placeholder_fallback_count"])
    total = len(rows)
    return {
        "rows": rows,
        "total": total,
        "matched": matched,
        "accuracy": matched / total if total else 0.0,
        "fallback_count": fallbacks,
        "placeholder_fallback_count": fallbacks,
    }


def compare_glossary(pairs: Iterable[Mapping[str, Any]], lang: str,
                     translator: Any, ctx: Any = None, beam_mt: int = 2) -> dict:
    ctx = ctx or build_context(correct=False)
    off = evaluate_slang_pairs(pairs, lang, translator, ctx, beam_mt)
    on_pairs = evaluate_slang_pairs(pairs, lang, translator, ctx, beam_mt)
    # Re-run explicitly with glossary disabled for a meaningful off condition.
    off_rows = []
    for pair in pairs:
        source = str(pair.get("source", pair.get("text", pair.get("term", ""))))
        alternatives = pair.get("expected", pair.get("alternatives", pair.get("english", [])))
        if isinstance(alternatives, str):
            alternatives = [alternatives]
        off_rows.append(evaluate_slang_pair(source, alternatives, lang, translator, ctx, False, beam_mt))
    off = {
        "rows": off_rows,
        "total": len(off_rows),
        "matched": sum(row["matched"] for row in off_rows),
        "accuracy": sum(row["matched"] for row in off_rows) / len(off_rows) if off_rows else 0.0,
        "fallback_count": sum(row["placeholder_fallback_count"] for row in off_rows),
    }
    on_pairs["glossary"] = "on"
    off["glossary"] = "off"
    return {"glossary_off": off, "glossary_on": on_pairs}


slang_accuracy = evaluate_slang_pairs
normalize_whole_word = whole_word
matches_expect_any = expect_any
count_placeholders = placeholder_leftovers
run_slang_eval = evaluate_slang_pairs
glossary_ablation = compare_glossary
