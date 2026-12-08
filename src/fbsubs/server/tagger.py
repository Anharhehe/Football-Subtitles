import re

from ..textnorm import key


TAG_ORDER = (
    "goal",
    "redcard",
    "yellowcard",
    "penalty",
    "offside",
    "corner",
    "freekick",
    "substitution",
    "var",
    "injury",
    "save",
    "foul",
    "kickoff",
    "halftime",
    "fulltime",
)

_ENGLISH_PATTERNS = {
    "redcard": re.compile(r"\bred[\s-]+cards?\b|\bsent\s+off\b|\bsending[\s-]+off\b", re.I),
    "yellowcard": re.compile(
        r"\byellow[\s-]+cards?\b|\bbook(?:ed|ing)\b|\bcautioned\b", re.I
    ),
    "penalty": re.compile(r"\bpenalt(?:y|ies)\b|\bspot\s+kick\b", re.I),
    "offside": re.compile(r"\boff[\s-]?side\b", re.I),
    "corner": re.compile(r"\bcorners?\b", re.I),
    "freekick": re.compile(r"\bfree[\s-]+kicks?\b", re.I),
    "substitution": re.compile(
        r"\bsubstitutions?\b|\bsubstituted\b|\bsubstitute\b|\bcomes?\s+on\b|"
        r"\bcoming\s+on\b|\breplaces?\b|\breplaced\s+by\b",
        re.I,
    ),
    "var": re.compile(r"\bVAR\b|\bvideo\s+assistant\s+referee\b", re.I),
    "injury": re.compile(r"\binjur(?:y|ed|ies)\b", re.I),
    "save": re.compile(r"\bsaves?\b|\bsaved\b|\bsaving\b", re.I),
    "foul": re.compile(r"\bfouls?\b|\bfouled\b|\bfouling\b|\bhandball\b", re.I),
    "kickoff": re.compile(r"\bkick[\s-]?off\b|\bunder\s+way\b|\bunderway\b", re.I),
    "halftime": re.compile(r"\bhalf[\s-]?time\b|\bhalf[- ]time\b|\bhalftime\b", re.I),
    "fulltime": re.compile(r"\bfull[\s-]?time\b|\bfinal\s+whistle\b", re.I),
}


def _has_scoring_goal(text: str) -> bool:
    if re.search(
        r"\b(?:scores?|scored|scoring|netted|nets?)\b|\binto\s+the\s+net\b",
        text,
        re.I,
    ):
        return True

    for match in re.finditer(r"\bgoal\b", text, re.I):
        following = text[match.end():]
        if not re.match(r"\s+(?:keepers?|kicks?|lines?)\b", following, re.I):
            return True
    return False


def _contains_phrase(text: str, phrase: str, lang: str) -> bool:
    normalized_text = key(text)
    normalized_phrase = key(phrase)
    if not normalized_text or not normalized_phrase:
        return False
    phrase_pattern = re.escape(normalized_phrase).replace(r"\ ", r"\s+")
    left_boundary = r"(?<!\w)"
    if lang == "ar":
        left_boundary = r"(?:(?<!\w)|(?<=[وف]))"
    return re.search(
        left_boundary + phrase_pattern + r"(?!\w)", normalized_text, re.UNICODE
    ) is not None


def tag_text(
    english: str,
    corrected_original: str,
    lang: str,
    glossary,
) -> list[str]:
    english = english or ""
    original = corrected_original or ""
    tags = set()

    if _has_scoring_goal(english):
        tags.add("goal")
    for tag, pattern in _ENGLISH_PATTERNS.items():
        if pattern.search(english):
            tags.add(tag)

    for entry in getattr(glossary, "entries_by_lang", {}).get(lang, []):
        tag = entry.get("tag")
        if tag not in TAG_ORDER:
            continue
        terms = [entry.get("term", ""), *entry.get("variants", [])]
        if any(_contains_phrase(original, term, lang) for term in terms):
            tags.add(tag)

    return [tag for tag in TAG_ORDER if tag in tags]
