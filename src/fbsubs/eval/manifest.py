import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Mapping

from .normalize import normalize


SUPPORTED_LANGUAGES = {"ar", "es", "fr", "de", "it"}


class ManifestValidationError(ValueError):
    def __init__(
        self,
        message: str,
        *,
        errors: list[str] | None = None,
        warnings: list[str] | None = None,
        summary: dict | None = None,
    ) -> None:
        super().__init__(message)
        self.errors = errors or [message]
        self.warnings = warnings or []
        self.summary = summary or {}


@dataclass
class ValidationResult:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    summary: dict = field(default_factory=dict)

    def __iter__(self):
        yield self.errors
        yield self.warnings
        yield self.summary

    def get(self, key, default=None):
        return getattr(self, key, default)

    def __getitem__(self, key):
        return getattr(self, key)


@dataclass
class LanguageSummary:
    clips: int = 0
    duration_s: float | None = None
    duration_count: int = 0
    ref_words: int = 0
    names: list[str] = field(default_factory=list)

    @property
    def clip_count(self) -> int:
        return self.clips

    @property
    def duration(self) -> float:
        return self.duration_s

    @property
    def ref_word_count(self) -> int:
        return self.ref_words

    def to_dict(self) -> dict:
        return {
            "clips": self.clips,
            "clip_count": self.clips,
            "duration_s": self.duration_s,
            "duration": self.duration_s,
            "duration_count": self.duration_count,
            "ref_words": self.ref_words,
            "ref_word_count": self.ref_words,
            "names": list(self.names),
            "name_mentions": len(self.names),
        }


def _project_root(manifest_path: Path) -> Path:
    for parent in (manifest_path.parent, *manifest_path.parents):
        if (parent / "pyproject.toml").is_file():
            return parent
    return manifest_path.parent


def _resolve_file(manifest_path: Path, value: str) -> tuple[Path, bool]:
    path = Path(value)
    if path.is_absolute():
        resolved = path
    else:
        candidates = (
            manifest_path.parent / path,
            _project_root(manifest_path) / path,
        )
        resolved = next((candidate for candidate in candidates if candidate.is_file()), candidates[0])
    return resolved, resolved.is_file()


def _first(mapping: Mapping, names: Iterable[str], default=None):
    for name in names:
        if name in mapping:
            return mapping[name]
    return default


def _reference_text(manifest_path: Path, clip: Mapping) -> str:
    value = _first(
        clip,
        ("reference", "ref", "ref_text", "reference_text", "text"),
        "",
    )
    if value is None:
        return ""
    if isinstance(value, (dict, list)):
        value = json.dumps(value, ensure_ascii=False)
    text = str(value).strip()
    if text:
        candidate, exists = _resolve_file(manifest_path, text)
        if exists and candidate.suffix.lower() in {".txt", ".text", ".md"}:
            try:
                return candidate.read_text(encoding="utf-8")
            except OSError:
                pass
        if candidate.suffix.lower() in {".txt", ".text", ".md"} and (
            "/" in text or "\\" in text or Path(text).is_absolute()
        ):
            return ""
    return text


def _reference_file_missing(manifest_path: Path, clip: Mapping, keys: Iterable[str]) -> str | None:
    value = _first(clip, keys, None)
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip()
    candidate, exists = _resolve_file(manifest_path, text)
    looks_like_reference_path = candidate.suffix.lower() in {".txt", ".text", ".md"} and (
        "/" in text or "\\" in text or Path(text).is_absolute()
    )
    if looks_like_reference_path and not exists:
        return text
    return None


def _english_reference(clip: Mapping) -> bool:
    value = _first(
        clip,
        ("ref_en", "reference_en", "english_reference", "refEnglish", "en_reference"),
        None,
    )
    if isinstance(value, str):
        return bool(value.strip())
    return bool(value)


def _feature_present(clip: Mapping, names: Iterable[str]) -> bool:
    value = _first(clip, names, None)
    if isinstance(value, str):
        return bool(value.strip())
    return bool(value)


def _names(clip: Mapping) -> list[str]:
    value = _first(clip, ("names", "name_list", "expected_names"), [])
    if value is None:
        value = []
    if isinstance(value, str):
        return [value] if value.strip() else []
    if isinstance(value, (list, tuple, set)):
        return [str(item) for item in value if str(item).strip()]
    if isinstance(value, dict):
        names = []
        for key in ("names", "players", "lineup", "home", "away"):
            nested = value.get(key)
            if isinstance(nested, list):
                names.extend(str(item) for item in nested if str(item).strip())
            elif isinstance(nested, dict):
                names.extend(str(item) for item in nested.keys())
        if not names:
            names.extend(str(item) for item in value.values() if isinstance(item, str) and item.strip())
        return names
    return []


def _match_path(manifest_path: Path, clip: Mapping) -> tuple[Path | None, bool]:
    value = _first(clip, ("match", "match_reference", "match_ref"), None)
    if not isinstance(value, str) or not value.strip():
        return None, False
    text = value.strip()
    candidate, exists = _resolve_file(manifest_path, text)
    if candidate.suffix.lower() not in {".json", ".txt"}:
        return None, False
    return candidate, exists


def _match_names(manifest_path: Path, clip: Mapping) -> list[str]:
    match_value = _first(clip, ("match", "match_reference", "match_ref"), None)
    if isinstance(match_value, Mapping):
        setup = match_value
    else:
        match_path, exists = _match_path(manifest_path, clip)
        if not exists or match_path is None or match_path.suffix.lower() != ".json":
            return []
        try:
            with match_path.open(encoding="utf-8") as handle:
                setup = json.load(handle)
        except (OSError, json.JSONDecodeError):
            return []
    players = setup.get("players", []) if isinstance(setup, Mapping) else []
    names = []
    for player in players:
        if not isinstance(player, Mapping):
            continue
        name = player.get("name")
        if isinstance(name, str) and name.strip():
            names.append(name.strip())
        aliases = player.get("aliases", [])
        if isinstance(aliases, list):
            names.extend(str(alias).strip() for alias in aliases if str(alias).strip())
    return names


def _mentioned_names(reference: str, names: list[str], lang: str) -> list[str]:
    normalized_reference = f" {normalize(reference, lang)} "
    mentions = []
    for name in names:
        normalized_name = normalize(name, lang)
        if not normalized_name:
            continue
        needle = f" {normalized_name} "
        count = normalized_reference.count(needle)
        mentions.extend([name] * count)
    return mentions


def _extract_clips(data: Mapping) -> list[tuple[str, Mapping]]:
    extracted = []

    if isinstance(data.get("languages"), Mapping):
        for lang, section in data["languages"].items():
            if isinstance(section, Mapping):
                clips = section.get("clips", [])
            elif isinstance(section, list):
                clips = section
            else:
                clips = []
            if isinstance(clips, list):
                for clip in clips:
                    if isinstance(clip, Mapping):
                        extracted.append((str(lang), dict(clip)))
    elif isinstance(data.get("clips"), list):
        for clip in data["clips"]:
            if isinstance(clip, Mapping):
                lang = str(_first(clip, ("lang", "language"), "")).lower()
                extracted.append((lang, dict(clip)))

    if not extracted and isinstance(data.get("items"), list):
        for clip in data["items"]:
            if isinstance(clip, Mapping):
                lang = str(_first(clip, ("lang", "language"), "")).lower()
                extracted.append((lang, dict(clip)))

    if not extracted:
        for lang, section in data.items():
            if str(lang).lower() in SUPPORTED_LANGUAGES:
                clips = section.get("clips", []) if isinstance(section, Mapping) else section
                if isinstance(clips, list):
                    for clip in clips:
                        if isinstance(clip, Mapping):
                            extracted.append((str(lang).lower(), dict(clip)))
    return extracted


def validate_manifest(path: str | Path) -> ValidationResult:
    manifest_path = Path(path).expanduser().resolve()
    errors = []
    warnings = []

    try:
        with manifest_path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
    except FileNotFoundError:
        return ValidationResult(["manifest not found: " + str(manifest_path)], [], {})
    except json.JSONDecodeError as exc:
        return ValidationResult(["invalid JSON manifest: " + str(exc)], [], {})
    except OSError as exc:
        return ValidationResult(["could not read manifest: " + str(exc)], [], {})

    if not isinstance(data, Mapping):
        return ValidationResult(["manifest must contain a JSON object"], [], {})

    clips = _extract_clips(data)
    if not clips:
        errors.append("manifest contains no clips")
    by_language: dict[str, LanguageSummary] = {}
    top_license = _first(data, ("license", "licence"), None)

    for lang, clip in clips:
        lang = lang.lower()
        if lang not in SUPPORTED_LANGUAGES:
            errors.append(f"unknown language: {lang or '<missing>'}")

        summary = by_language.setdefault(lang, LanguageSummary())
        summary.clips += 1

        clip_path_value = _first(
            clip,
            ("file", "path", "clip", "audio", "audio_file", "wav", "mp4"),
            None,
        )
        if not clip_path_value:
            errors.append(f"{lang}: missing clip file")
        else:
            _, exists = _resolve_file(manifest_path, str(clip_path_value))
            if not exists:
                errors.append(f"{lang}: missing file: {clip_path_value}")

        duration_value = _first(
            clip,
            ("duration_s", "duration", "duration_seconds", "seconds"),
            None,
        )
        try:
            duration = float(duration_value) if duration_value is not None else None
        except (TypeError, ValueError):
            duration = None
        if duration is not None:
            summary.duration_s = (summary.duration_s or 0.0) + duration
            summary.duration_count += 1
        if duration is not None and duration > 180:
            warnings.append(
                f"{lang}: clip {clip_path_value or '<unnamed>'} is longer than 180 s"
            )

        ref_text = _reference_text(manifest_path, clip)
        missing_ref = _reference_file_missing(
            manifest_path, clip,
            ("reference", "ref", "ref_text", "reference_text", "text"),
        )
        if missing_ref:
            errors.append(f"{lang}: missing reference file: {missing_ref}")
        normalized_ref = normalize(ref_text, lang)
        if not normalized_ref:
            errors.append(f"{lang}: empty normalized reference")
        else:
            summary.ref_words += len(normalized_ref.split())
            if re.search(r"\d", ref_text):
                warnings.append(f"{lang}: reference contains digits; write numbers as spoken words")
            names = _names(clip) or _match_names(manifest_path, clip)
            summary.names.extend(_mentioned_names(ref_text, names, lang))

        section_license = None
        if isinstance(data.get("languages"), Mapping):
            section = data["languages"].get(lang)
            if isinstance(section, Mapping):
                section_license = _first(section, ("license", "licence"), None)
        clip_license = _first(
            clip,
            ("license", "licence", "source_license", "source/licence"),
            None,
        )
        license_value = clip_license or section_license or top_license
        if not license_value or str(license_value).strip().lower() in {"unknown", "none", "n/a"}:
            errors.append(f"{lang}: missing license")

        if not _english_reference(clip):
            warnings.append(f"{lang}: no ref_en")
        else:
            missing_english = _reference_file_missing(
                manifest_path, clip,
                ("ref_en", "reference_en", "english_reference", "refEnglish", "en_reference"),
            )
            if missing_english:
                errors.append(f"{lang}: missing English reference file: {missing_english}")
        if not _feature_present(clip, ("match", "match_reference", "match_ref")):
            warnings.append(f"{lang}: no match")
        else:
            match_path, match_exists = _match_path(manifest_path, clip)
            if match_path is not None and not match_exists:
                errors.append(f"{lang}: missing match file: {match_path}")
        if not _feature_present(clip, ("ablation", "ablation_reference", "ablation_ref")):
            warnings.append(f"{lang}: no ablation")

        summary.names.extend(_names(clip))

    for lang in sorted(by_language):
        summary = by_language[lang]
        if summary.clips < 2:
            warnings.append(f"{lang}: fewer than 2 clips")
        if summary.ref_words < 200:
            warnings.append(f"{lang}: fewer than 200 reference words")

    result_summary = {lang: summary.to_dict() for lang, summary in sorted(by_language.items())}
    return ValidationResult(errors, warnings, result_summary)


def load_manifest(path: str | Path) -> ValidationResult:
    result = validate_manifest(path)
    if result.errors:
        raise ManifestValidationError(
            "manifest validation failed",
            errors=result.errors,
            warnings=result.warnings,
            summary=result.summary,
        )
    return result


summarize_manifest = validate_manifest
validate = validate_manifest
