"""Run reproducible before/after evaluations against manifest audio clips."""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
import hashlib
import json
import re
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from .metrics import score_clip
from .normalize import normalize


SETTING_OPTIONS = {
    "before": {
        "correct": False,
        "correction_enabled": False,
        "match_path": None,
        "use_prompt": False,
    },
    "after": {
        "correct": True,
        "correction_enabled": True,
        "use_prompt": False,
    },
}
_FILE_FIELDS = ("file", "path", "clip", "audio", "audio_file", "wav", "mp4")
_REFERENCE_FIELDS = ("reference", "ref", "ref_text", "reference_text", "text")


def _project_root(manifest_path: Path) -> Path:
    for parent in (manifest_path.parent, *manifest_path.parents):
        if (parent / "pyproject.toml").is_file():
            return parent
    return manifest_path.parent


def _resolve_path(manifest_path: Path, value: str) -> Path:
    path = Path(value).expanduser()
    if path.is_absolute():
        return path.resolve()
    candidates = (manifest_path.parent / path, _project_root(manifest_path) / path)
    return next((candidate.resolve() for candidate in candidates if candidate.is_file()),
                candidates[0].resolve())


def _manifest_clips(data: Mapping[str, Any]) -> list[tuple[str, Mapping[str, Any]]]:
    entries: list[tuple[str, Mapping[str, Any]]] = []
    languages = data.get("languages")
    if isinstance(languages, Mapping):
        for language, section in languages.items():
            clips = section.get("clips", []) if isinstance(section, Mapping) else section
            if isinstance(clips, list):
                entries.extend((str(language).lower(), clip) for clip in clips if isinstance(clip, Mapping))
        return entries

    clips = data.get("clips", data.get("items"))
    if isinstance(clips, list):
        for clip in clips:
            if isinstance(clip, Mapping):
                language = clip.get("lang", clip.get("language", ""))
                entries.append((str(language).lower(), clip))
        return entries

    for language, section in data.items():
        if str(language).lower() not in {"ar", "de", "es", "fr", "it"}:
            continue
        clips = section.get("clips", []) if isinstance(section, Mapping) else section
        if isinstance(clips, list):
            entries.extend((str(language).lower(), clip) for clip in clips if isinstance(clip, Mapping))
    return entries


def _reference_text(manifest_path: Path, clip: Mapping[str, Any]) -> str:
    value = next((clip[key] for key in _REFERENCE_FIELDS if key in clip), "")
    if value is None:
        return ""
    text = str(value).strip()
    if text:
        candidate = _resolve_path(manifest_path, text)
        if candidate.is_file() and candidate.suffix.lower() in {".txt", ".text", ".md"}:
            return candidate.read_text(encoding="utf-8")
    return text


def load_manifest_entries(path: str | Path) -> list[dict[str, Any]]:
    """Load and resolve manifest clip entries without hiding malformed manifests."""
    manifest_path = Path(path).expanduser().resolve()
    try:
        with manifest_path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"could not load evaluation manifest {manifest_path}: {error}") from error
    if not isinstance(data, Mapping):
        raise ValueError("evaluation manifest must contain a JSON object")

    entries = []
    seen: set[tuple[str, str]] = set()
    for index, (language, clip) in enumerate(_manifest_clips(data)):
        file_value = next((clip.get(key) for key in _FILE_FIELDS if clip.get(key)), None)
        if not file_value:
            raise ValueError(f"manifest clip {index + 1} ({language or 'unknown'}) has no audio file")
        audio_path = _resolve_path(manifest_path, str(file_value))
        if not audio_path.is_file():
            raise ValueError(f"manifest clip audio does not exist: {audio_path}")
        raw_id = clip.get("clip_id", clip.get("id", clip.get("name", audio_path.stem)))
        clip_id = re.sub(r"[^A-Za-z0-9._-]+", "-", str(raw_id)).strip(".-_")
        if not clip_id:
            clip_id = audio_path.stem
        key = (language, clip_id)
        if key in seen:
            raise ValueError(f"duplicate clip id for {language}: {clip_id}")
        seen.add(key)
        entries.append({
            "lang": language,
            "clip_id": clip_id,
            "file": str(audio_path),
            "reference": _reference_text(manifest_path, clip),
            "no_vad": bool(clip.get("no_vad", False)),
            "manifest_entry": dict(clip),
        })
    if not entries:
        raise ValueError(f"evaluation manifest contains no clips: {manifest_path}")
    return entries


def _record_dict(record: Any) -> dict[str, Any]:
    if is_dataclass(record):
        return asdict(record)
    if isinstance(record, Mapping):
        return dict(record)
    if hasattr(record, "to_dict"):
        return dict(record.to_dict())
    if hasattr(record, "__dict__"):
        return dict(vars(record))
    return {"value": record}


def _jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def _emit(callback: Callable[[dict[str, Any]], Any] | None, event: dict[str, Any]) -> None:
    if callback is not None:
        callback(event)
    else:
        detail = " ".join(
            f"{key}={value}" for key, value in event.items()
            if key != "event" and value is not None
        )
        print(f"[eval] {event['event']}" + (f" {detail}" if detail else ""), file=sys.stderr)


def _effective_realtime(realtime: bool | None, offline: bool | None) -> bool:
    if realtime is not None and offline is not None and realtime == offline:
        raise ValueError("realtime and offline flags conflict")
    if offline is not None:
        return not offline
    return bool(realtime)


def run_evaluation(
    manifest: str | Path,
    output_root: str | Path = "outputs/eval",
    *,
    settings: Sequence[str] = ("before", "after"),
    whisper_model: str = "small",
    chunk_seconds: float = 5.0,
    realtime: bool | None = None,
    offline: bool | None = None,
    max_seconds: float | None = None,
    beam_asr: int = 1,
    beam_mt: int = 2,
    device: str = "auto",
    match_path: str | Path | None = None,
    no_vad: bool | None = None,
    vad_threshold: float = 0.5,
    audio_track: int = 0,
    normalize_audio: bool = False,
    voice_filter: bool = False,
    channel: str = "mix",
    skip_existing: bool = False,
    on_progress: Callable[[dict[str, Any]], Any] | None = None,
    pipeline_runner: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Run each requested setting on every clip and write per-clip JSONL logs."""
    from ..pipeline import run_pipeline_file

    runner = pipeline_runner or run_pipeline_file
    manifest_path = Path(manifest).expanduser().resolve()
    clips = load_manifest_entries(manifest_path)
    selected_settings = tuple(settings)
    if not selected_settings or any(setting not in SETTING_OPTIONS for setting in selected_settings):
        raise ValueError(f"settings must be chosen from {sorted(SETTING_OPTIONS)}")
    if len(set(selected_settings)) != len(selected_settings):
        raise ValueError("settings must not contain duplicates")
    use_realtime = _effective_realtime(realtime, offline)
    options = {
        "settings": {
            setting: {
                **SETTING_OPTIONS[setting],
                **({"match_path": str(Path(match_path).expanduser().resolve())}
                   if setting == "after" and match_path is not None else {}),
            }
            for setting in selected_settings
        },
        "whisper_model": whisper_model,
        "chunk_seconds": chunk_seconds,
        "realtime": use_realtime,
        "max_seconds": max_seconds,
        "beam_asr": beam_asr,
        "beam_mt": beam_mt,
        "device": device,
        "match_path": str(Path(match_path).expanduser().resolve()) if match_path is not None else None,
        "default_no_vad": no_vad,
        "vad_threshold": vad_threshold,
        "audio_track": audio_track,
        "normalize_audio": normalize_audio,
        "voice_filter": voice_filter,
        "channel": channel,
    }
    fingerprint = hashlib.sha256(
        manifest_path.read_bytes()
        + json.dumps(options, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:16]
    run_id = f"eval-{fingerprint}"
    run_dir = Path(output_root).expanduser() / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
        "run_id": run_id,
        "manifest": str(manifest_path),
        "options": _jsonable(options),
        "settings": {
            setting: {
                **SETTING_OPTIONS[setting],
                "match_path": options["settings"][setting].get("match_path"),
            }
            for setting in selected_settings
        },
        "files": [
            {"lang": clip["lang"], "clip_id": clip["clip_id"], "file": clip["file"]}
            for clip in clips
        ],
    }
    (run_dir / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    report: dict[str, Any] = {
        "run_id": run_id,
        "output_dir": str(run_dir),
        "metadata_path": str(run_dir / "metadata.json"),
        "processed": [],
        "skipped": [],
        "errors": [],
    }
    total = len(clips) * len(selected_settings)
    completed = 0
    for clip in clips:
        for setting in selected_settings:
            destination = run_dir / clip["lang"] / f"{clip['clip_id']}.{setting}.jsonl"
            if skip_existing and destination.is_file():
                item = {"lang": clip["lang"], "clip_id": clip["clip_id"], "setting": setting,
                        "path": str(destination)}
                report["skipped"].append(item)
                completed += 1
                _emit(on_progress, {"event": "skip", **item, "completed": completed, "total": total})
                continue

            destination.parent.mkdir(parents=True, exist_ok=True)
            setting_options = dict(SETTING_OPTIONS[setting])
            if setting == "after" and match_path is not None:
                setting_options["match_path"] = str(Path(match_path).expanduser().resolve())
            effective_no_vad = clip["no_vad"] if no_vad is None else bool(no_vad)
            call_options = {
                "whisper_model": whisper_model,
                "chunk_seconds": chunk_seconds,
                "realtime": use_realtime,
                "max_seconds": max_seconds,
                "beam_asr": beam_asr,
                "beam_mt": beam_mt,
                "device": device,
                "no_vad": effective_no_vad,
                "vad_threshold": vad_threshold,
                "audio_track": audio_track,
                "normalize": normalize_audio,
                "voice_filter": voice_filter,
                "channel": channel,
                **setting_options,
            }
            identity = {
                "record_type": "chunk",
                "run_id": run_id,
                "lang": clip["lang"],
                "clip_id": clip["clip_id"],
                "setting": setting,
                "input_file": clip["file"],
                "settings": _jsonable(call_options),
            }
            _emit(on_progress, {
                "event": "start", "run_id": run_id, "lang": clip["lang"],
                "clip_id": clip["clip_id"], "setting": setting,
                "completed": completed, "total": total,
            })
            try:
                results = runner(clip["file"], clip["lang"], **call_options)
                records = [_record_dict(record) for record in (results or [])]
                reference = clip["reference"]
                original_hypothesis = " ".join(
                    str(row.get("original_text", "") or "").strip()
                    for row in records if str(row.get("original_text", "") or "").strip()
                )
                metrics = score_clip(reference, records, clip["lang"]) if normalize(reference, clip["lang"]) else None
                lines = []
                for record in records:
                    lines.append(json.dumps(
                        _jsonable({**identity, **record}), ensure_ascii=False, sort_keys=True
                    ))
                lines.append(json.dumps(_jsonable({
                    **identity,
                    "record_type": "summary",
                    "n_chunks": len(records),
                    "reference": reference,
                    "normalized_reference": normalize(reference, clip["lang"]),
                    "normalized_hypothesis": normalize(original_hypothesis, clip["lang"]),
                    "metrics": metrics,
                }), ensure_ascii=False, sort_keys=True))
                destination.write_text("\n".join(lines) + "\n", encoding="utf-8")
                item = {"lang": clip["lang"], "clip_id": clip["clip_id"],
                        "setting": setting, "path": str(destination),
                        "n_chunks": len(records), "metrics": metrics}
                report["processed"].append(item)
                completed += 1
                _emit(on_progress, {"event": "complete", **item, "completed": completed, "total": total})
            except Exception as error:
                error_text = f"{type(error).__name__}: {error}"
                destination.write_text(json.dumps(_jsonable({
                    **identity, "record_type": "error", "error": error_text,
                }), ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
                item = {"lang": clip["lang"], "clip_id": clip["clip_id"],
                        "setting": setting, "path": str(destination), "error": error_text}
                report["errors"].append(item)
                completed += 1
                _emit(on_progress, {"event": "error", **item, "completed": completed, "total": total})
    return report


run_manifest = run_evaluation
