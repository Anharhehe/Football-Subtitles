import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from .config import PLACEHOLDER_FORMAT, SUPPORTED_LANGS
from .textnorm import key


_TOKEN_RE = re.compile(r"[\w]+", re.UNICODE)


@dataclass
class Protected:
    text: str
    mapping: dict[str, str] = field(default_factory=dict)
    original_text: str = ""
    hits: list[dict] = field(default_factory=list)
    glossary: object = None


class Glossary:
    def __init__(self, entries_by_lang: dict):
        self.entries_by_lang = {}
        self.key_entries = {}
        for lang, entries in entries_by_lang.items():
            prepared = []
            by_key = {}
            for item in entries:
                if not item.get("term") or not item.get("english"):
                    continue
                entry = dict(item)
                prepared.append(entry)
                for variant in [entry["term"], *entry.get("variants", [])]:
                    normalized = key(variant)
                    if normalized:
                        by_key[normalized] = entry
            self.entries_by_lang[lang] = prepared
            self.key_entries[lang] = by_key
        self._phrases = {
            lang: sorted(mapping, key=lambda value: (-len(value.split()), -len(value)))
            for lang, mapping in self.key_entries.items()
        }

    @staticmethod
    def load(path="data/glossary/glossary.json", extra_path=None) -> "Glossary":
        base_path = Path(path)
        if not base_path.is_absolute() and not base_path.exists():
            base_path = Path(__file__).resolve().parents[2] / base_path
        with base_path.open(encoding="utf-8") as handle:
            entries = json.load(handle)
        if extra_path:
            extra = Path(extra_path)
            with extra.open(encoding="utf-8") as handle:
                extra_entries = json.load(handle)
            for lang, additions in extra_entries.items():
                existing = entries.setdefault(lang, [])
                by_term = {key(item["term"]): index for index, item in enumerate(existing)}
                for item in additions:
                    item_key = key(item.get("term", ""))
                    if item_key in by_term:
                        existing[by_term[item_key]] = item
                    else:
                        by_term[item_key] = len(existing)
                        existing.append(item)
        return Glossary(entries)

    def terms(self, lang) -> set[str]:
        return set(self.key_entries.get(lang, {}))

    def protect(self, text: str, lang: str) -> Protected:
        tokens = list(_TOKEN_RE.finditer(text))
        phrase_entries = self.key_entries.get(lang, {})
        output = []
        mapping = {}
        hits = []
        cursor = 0
        index = 0
        while index < len(tokens):
            matched = None
            matched_end = index
            for phrase in self._phrases.get(lang, []):
                words = phrase.split()
                end_index = index + len(words)
                if end_index > len(tokens):
                    continue
                candidate = " ".join(key(token.group(0)) for token in tokens[index:end_index])
                if candidate == phrase:
                    matched = phrase_entries[phrase]
                    matched_end = end_index
                    break
            if matched is None:
                index += 1
                continue

            start_offset = tokens[index].start()
            end_offset = tokens[matched_end - 1].end()
            placeholder = PLACEHOLDER_FORMAT.format(n=len(mapping) + 1)
            output.append(text[cursor:start_offset])
            output.append(placeholder)
            cursor = end_offset
            mapping[placeholder] = matched["english"]
            hits.append({
                "term": matched["term"],
                "english": matched["english"],
                "type": matched.get("type", "term"),
            })
            index = matched_end

        if not mapping:
            return Protected(text=text, original_text=text, glossary=self)
        output.append(text[cursor:])
        return Protected(
            text="".join(output),
            mapping=mapping,
            original_text=text,
            hits=hits,
            glossary=self,
        )

    def restore(self, translated: str, protected: Protected) -> tuple[str, bool]:
        if not protected or not protected.mapping:
            return translated, True

        result = translated
        found_all = True
        for placeholder, english in protected.mapping.items():
            template = re.sub(r"\d+", "{n}", placeholder, count=1)
            prefix, suffix = template.split("{n}")
            pattern = re.compile(
                r"\s*".join(
                    [re.escape(char) for char in prefix]
                )
                + r"\s*(\d+)\s*"
                + r"\s*".join(re.escape(char) for char in suffix),
                re.IGNORECASE,
            )
            match = pattern.search(result)
            if not match:
                found_all = False
                continue

            replacement = english
            before = result[:match.start()]
            if not before.strip() or re.search(r"[.!?]\s*$", before):
                replacement = replacement[:1].upper() + replacement[1:]
            result = result[:match.start()] + replacement + result[match.end():]
        return result, found_all
