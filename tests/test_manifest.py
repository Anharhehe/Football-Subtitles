import json

import pytest

from fbsubs.eval.manifest import (
    ManifestValidationError,
    load_manifest,
    validate_manifest,
)


def _write_clip(tmp_path, lang, name, text, duration=10, license_name="CC-BY-4.0"):
    clip_dir = tmp_path / "clips" / lang
    clip_dir.mkdir(parents=True, exist_ok=True)
    audio = clip_dir / name
    audio.write_bytes(b"wav")
    return {
        "file": f"clips/{lang}/{name}",
        "duration_s": duration,
        "reference": text,
        "ref_en": "English reference",
        "match": True,
        "ablation": True,
        "license": license_name,
    }


def test_validate_manifest_returns_summary(tmp_path):
    clip1 = _write_clip(tmp_path, "es", "a.wav", " ".join(["gol"] * 210))
    clip2 = _write_clip(tmp_path, "es", "b.wav", "otro gol")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"languages": {"es": {"clips": [clip1, clip2]}}}), encoding="utf-8")

    errors, warnings, summary = validate_manifest(manifest)

    assert errors == []
    assert warnings == []
    assert summary["es"]["clips"] == 2
    assert summary["es"]["duration_s"] == 20
    assert summary["es"]["ref_words"] == 212


def test_manifest_hard_errors_for_missing_file_empty_ref_license_and_language(tmp_path):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({
        "clips": [
            {"lang": "xx", "file": "missing.wav", "reference": "!!!", "license": ""},
            {"lang": "es", "file": "missing.wav", "reference": "", "license": "CC0"},
        ]
    }), encoding="utf-8")

    errors, warnings, summary = validate_manifest(manifest)

    assert any("missing file" in error for error in errors)
    assert any("empty normalized reference" in error for error in errors)
    assert any("missing license" in error for error in errors)
    assert any("unknown language" in error for error in errors)


def test_manifest_warnings_for_small_data_and_long_clip(tmp_path):
    clip = _write_clip(tmp_path, "de", "long.wav", "kurz", duration=181)
    clip.update({"ref_en": "", "match": False, "ablation": False})
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"languages": {"de": [clip]}}), encoding="utf-8")

    result = validate_manifest(manifest)

    assert any("fewer than 2 clips" in warning for warning in result.warnings)
    assert any("fewer than 200 reference words" in warning for warning in result.warnings)
    assert any("no ref_en" in warning for warning in result.warnings)
    assert any("no match" in warning for warning in result.warnings)
    assert any("no ablation" in warning for warning in result.warnings)
    assert any("180 s" in warning for warning in result.warnings)


def test_load_manifest_raises_on_hard_errors(tmp_path):
    clip = _write_clip(tmp_path, "es", "missing-license.wav", "hola")
    clip.pop("license")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"clips": [dict({"lang": "es"}, **clip)]}), encoding="utf-8")

    with pytest.raises(ManifestValidationError) as exc_info:
        load_manifest(manifest)
    assert any("missing license" in error for error in exc_info.value.errors)


def test_empty_manifest_is_not_reported_as_valid(tmp_path):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"clips": []}), encoding="utf-8")

    result = validate_manifest(manifest)

    assert any("contains no clips" in error for error in result.errors)


def test_manifest_rejects_missing_reference_files_and_warns_about_digits(tmp_path):
    clip = _write_clip(tmp_path, "es", "clip.wav", "data/refs/es/missing.txt")
    clip["ref_en"] = "data/refs_en/es/missing.txt"
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"clips": [dict({"lang": "es"}, **clip)]}), encoding="utf-8")

    result = validate_manifest(manifest)

    assert any("missing reference file" in error for error in result.errors)
    assert any("empty normalized reference" in error for error in result.errors)
    assert any("missing English reference file" in error for error in result.errors)

    clip["reference"] = "There were 2 goals."
    manifest.write_text(json.dumps({"clips": [dict({"lang": "es"}, **clip)]}), encoding="utf-8")
    result = validate_manifest(manifest)
    assert any("reference contains digits" in warning for warning in result.warnings)
