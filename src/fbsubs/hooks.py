from dataclasses import dataclass

from .correct import Corrector
from .glossary import Glossary, Protected
from .match_setup import MatchSetup


@dataclass
class MatchContext:
    setup: MatchSetup | None
    corrector: Corrector | None
    glossary: Glossary | None
    prompt: str
    correction_enabled: bool = True


def prepare_for_translation(text, lang, ctx):
    if ctx is None or not ctx.correction_enabled:
        return text, None, [], []

    corrected = text
    name_matches = []
    if ctx.corrector is not None:
        result = ctx.corrector.correct(text, lang)
        corrected = result.text
        name_matches = [match.to_dict() for match in result.matches]

    if ctx.glossary is not None:
        protected = ctx.glossary.protect(corrected, lang)
    else:
        protected = Protected(text=corrected, original_text=corrected)
    return protected.text, protected, name_matches, list(protected.hits)


def finalize_translation(english, protected):
    if protected is None or protected.glossary is None:
        return english, True
    return protected.glossary.restore(english, protected)
