import re
from dataclasses import dataclass
from pathlib import Path

from rapidfuzz import fuzz, process
from rapidfuzz.distance import Levenshtein

from .config import (
    AMBIGUITY_MARGIN,
    FUZZY_CUTOFF_LONG,
    FUZZY_CUTOFF_SHORT,
    FUZZY_STRONG,
    MIN_KEY_LEN_FUZZY,
)
from .match_setup import MatchSetup
from .textnorm import key, skeleton


_TOKEN_RE = re.compile(r"[^\W\d_]+(?:['’\-][^\W\d_]+)*|\d+", re.UNICODE)
_PARTICLES = {"de", "da", "do", "dos", "di", "del", "della", "van", "von", "al", "el", "bin", "ben", "le", "la"}
_ARABIC_RE = re.compile(r"[\u0600-\u06ff]")


@dataclass(frozen=True)
class Variant:
    text: str
    key: str
    kind: str
    canonical: str
    fuzzy_allowed: bool
    word_count: int


@dataclass
class Match:
    start: int
    end: int
    original: str
    replacement: str
    score: float
    method: str
    kind: str

    def to_dict(self):
        return {
            "original": self.original,
            "replacement": self.replacement,
            "score": self.score,
            "method": self.method,
            "kind": self.kind,
        }


@dataclass
class CorrectionResult:
    text: str
    matches: list[Match]


class NameIndex:
    def __init__(self, setup: MatchSetup):
        self.exact: dict[str, list[Variant]] = {}
        self.fuzzy: dict[str, list[Variant]] = {}
        self.latin_variants: list[Variant] = []

        def add(text, kind, fuzzy_allowed=True, canonical=None):
            normalized = key(text)
            if len(normalized) < 3:
                return
            variant = Variant(
                text=text,
                key=normalized,
                kind=kind,
                canonical=canonical or text,
                fuzzy_allowed=fuzzy_allowed,
                word_count=len(_TOKEN_RE.findall(text)),
            )
            self.exact.setdefault(normalized, []).append(variant)
            if fuzzy_allowed:
                self.fuzzy.setdefault(normalized, []).append(variant)
            if not _ARABIC_RE.search(text):
                self.latin_variants.append(variant)

        for player in setup.players:
            parts = player.name.split()
            add(player.name, "player")
            if len(parts) > 1:
                add(parts[-1], "player")
                if len(parts) > 2 and parts[-2].lower() in _PARTICLES:
                    add(" ".join(parts[-2:]), "player")
                add(parts[0], "player", fuzzy_allowed=False)
            for alias in player.aliases:
                add(alias, "player")

        for team in (setup.home_team, setup.away_team):
            if team:
                add(team, "team")
                for alias in setup.team_aliases.get(team, []):
                    add(alias, "team")

        for staff_name in setup.staff:
            add(staff_name, "staff")

        self.fuzzy_keys = list(self.fuzzy)
        by_skeleton = {}
        for variant in self.latin_variants:
            value = skeleton(variant.text)
            if len(value) >= 3:
                by_skeleton.setdefault(value, []).append(variant)
        self.by_skeleton = by_skeleton


class Corrector:
    def __init__(
        self,
        setup: MatchSetup,
        stopwords_by_lang,
        glossary_terms_by_lang,
        debug=False,
    ):
        self.index = NameIndex(setup)
        self.debug = debug
        self.stopwords = {
            lang: {key(word) for word in words}
            for lang, words in (stopwords_by_lang or {}).items()
        }
        self.glossary_terms = {
            lang: {key(term) for term in terms}
            for lang, terms in (glossary_terms_by_lang or {}).items()
        }

    def _resolve_exact(self, variants):
        canonicals = {}
        for variant in variants:
            canonicals.setdefault(variant.canonical, variant)
        if len(canonicals) != 1:
            return None
        return next(iter(canonicals.values()))

    def _fuzzy_candidate(self, query, lang, token_count):
        if len(query) < MIN_KEY_LEN_FUZZY:
            return None
        if token_count == 1 and query in self.stopwords.get(lang, set()):
            return None
        if query in self.glossary_terms.get(lang, set()):
            return None

        cutoff = FUZZY_CUTOFF_SHORT if len(query) <= 5 else FUZZY_CUTOFF_LONG
        score_cutoff = max(80, cutoff)
        raw_candidates = process.extract(
            query,
            self.index.fuzzy_keys,
            scorer=fuzz.ratio,
            limit=3,
            score_cutoff=score_cutoff,
        )

        canonical_candidates = {}

        def add_candidate(variant, score):
            previous = canonical_candidates.get(variant.canonical)
            if previous is None or score > previous[0]:
                canonical_candidates[variant.canonical] = (score, variant)

        for candidate_key, raw_score, _ in raw_candidates:
            if raw_score < score_cutoff:
                continue
            heard_skeleton = skeleton(query, lang)
            for variant in self.index.fuzzy[candidate_key]:
                if variant.word_count != token_count:
                    continue
                if raw_score >= FUZZY_STRONG:
                    add_candidate(variant, float(raw_score))
                    continue
                candidate_skeleton = skeleton(variant.text, lang)
                if min(len(heard_skeleton), len(candidate_skeleton)) < 3:
                    continue
                if heard_skeleton == candidate_skeleton:
                    add_candidate(variant, float(raw_score))
                    continue
                if (
                    raw_score >= 85
                    and min(len(heard_skeleton), len(candidate_skeleton)) >= 4
                    and Levenshtein.distance(heard_skeleton, candidate_skeleton) <= 1
                ):
                    add_candidate(variant, float(raw_score))

        if not canonical_candidates:
            return None

        ordered = sorted(
            canonical_candidates.items(),
            key=lambda item: item[1][0],
            reverse=True,
        )
        if (
            len(ordered) > 1
            and ordered[0][0] != ordered[1][0]
            and ordered[0][1][0] - ordered[1][1][0] <= AMBIGUITY_MARGIN
        ):
            return None, 0.0

        score, variant = ordered[0][1]
        return variant, float(score)

    def _match_window(self, window_text, lang, token_count):
        normalized = key(window_text)
        if not normalized or normalized.isdigit():
            return None
        if normalized in self.glossary_terms.get(lang, set()):
            return None
        exact_variants = self.index.exact.get(normalized)
        if exact_variants:
            exact_variants = [
                variant
                for variant in exact_variants
                if variant.word_count == token_count
            ]
            if exact_variants:
                variant = self._resolve_exact(exact_variants)
                if variant:
                    return variant, 100.0, "exact"
                return None, 100.0, "ambiguous"

        if token_count > 1:
            stopwords = self.stopwords.get(lang, set())
            words = normalized.split()
            if any(len(word) < 3 or word in stopwords for word in words):
                return None

        if _ARABIC_RE.search(window_text):
            candidate_variants = self.index.by_skeleton.get(skeleton(window_text), [])
            unique = {
                variant.canonical: variant
                for variant in candidate_variants
                if variant.word_count == token_count
            }
            if len(unique) == 1:
                return next(iter(unique.values())), 100.0, "phonetic"

        fuzzy = self._fuzzy_candidate(normalized, lang, token_count)
        if fuzzy:
            if fuzzy[0] is None:
                return None, fuzzy[1], "ambiguous"
            return fuzzy[0], fuzzy[1], "fuzzy"
        return None

    def correct(self, text: str, lang: str) -> CorrectionResult:
        tokens = list(_TOKEN_RE.finditer(text))
        accepted = []
        occupied = set()
        index = 0
        while index < len(tokens):
            if index in occupied:
                index += 1
                continue
            found = None
            for size in (3, 2, 1):
                end_index = index + size
                if end_index > len(tokens) or any(
                    token_index in occupied for token_index in range(index, end_index)
                ):
                    continue
                start = tokens[index].start()
                end = tokens[end_index - 1].end()
                window = " ".join(token.group(0) for token in tokens[index:end_index])
                match = self._match_window(window, lang, size)
                if match:
                    variant, score, method = match
                    if method == "ambiguous" or variant is None:
                        occupied.update(range(index, end_index))
                        found = True
                        break
                    original = text[start:end]
                    if original != variant.canonical:
                        found = Match(
                            start=start,
                            end=end,
                            original=original,
                            replacement=variant.canonical,
                            score=score,
                            method=method,
                            kind=variant.kind,
                        )
                        occupied.update(range(index, end_index))
                        accepted.append(found)
                        if self.debug:
                            print(
                                "DEBUG correction: "
                                f"original={original!r}, "
                                f"replacement={variant.canonical!r}, "
                                f"score={score:.1f}, method={method}",
                                flush=True,
                            )
                        break
            if found:
                index += 1
            else:
                index += 1

        corrected = text
        for match in reversed(accepted):
            corrected = corrected[:match.start] + match.replacement + corrected[match.end:]
        accepted.sort(key=lambda item: item.start)
        return CorrectionResult(corrected, accepted)


def load_stopwords(lang: str) -> set[str]:
    path = Path(__file__).resolve().parents[2] / "data" / "stopwords" / f"{lang}.txt"
    if not path.exists():
        return set()
    return {
        key(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
