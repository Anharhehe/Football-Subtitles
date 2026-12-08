import json

from fbsubs.eval.runner import run_evaluation


def test_runner_runs_before_after_with_clip_vad_and_deterministic_paths(tmp_path):
    audio_a = tmp_path / "clip-a.wav"
    audio_b = tmp_path / "clip-b.wav"
    audio_a.write_bytes(b"fake audio")
    audio_b.write_bytes(b"fake audio")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({
        "languages": {
            "es": {
                "clips": [
                    {
                        "id": "first",
                        "file": "clip-a.wav",
                        "reference": "Hola mundo",
                        "no_vad": True,
                    },
                    {
                        "id": "second",
                        "file": "clip-b.wav",
                        "reference": "Hola mundo",
                        "no_vad": False,
                    },
                ]
            }
        }
    }), encoding="utf-8")
    calls = []

    def fake_pipeline(path, lang, **kwargs):
        calls.append((path, lang, kwargs))
        return [{
            "chunk_index": 0,
            "start_s": 0.0,
            "end_s": 1.0,
            "original_text": "Hola mundo",
            "corrected_text": "Hola mundo",
            "english_text": "Hello world",
        }]

    first_report = run_evaluation(
        manifest,
        output_root=tmp_path / "eval",
        match_path=tmp_path / "match.json",
        offline=True,
        pipeline_runner=fake_pipeline,
        on_progress=lambda event: None,
    )
    second_report = run_evaluation(
        manifest,
        output_root=tmp_path / "eval",
        match_path=tmp_path / "match.json",
        offline=True,
        skip_existing=True,
        pipeline_runner=lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError()),
        on_progress=lambda event: None,
    )

    assert first_report["run_id"] == second_report["run_id"]
    assert len(calls) == 4
    before_a = calls[0][2]
    after_a = calls[1][2]
    before_b = calls[2][2]
    assert before_a["no_vad"] is True
    assert before_b["no_vad"] is False
    assert before_a["realtime"] is False
    assert before_a["correct"] is False
    assert before_a["correction_enabled"] is False
    assert before_a["use_prompt"] is False
    assert before_a["match_path"] is None
    assert after_a["correct"] is True
    assert after_a["correction_enabled"] is True
    assert after_a["use_prompt"] is False
    assert after_a["match_path"] == str(tmp_path / "match.json")
    assert len(second_report["skipped"]) == 4

    output = tmp_path / "eval" / first_report["run_id"] / "es" / "first.before.jsonl"
    rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert [row["record_type"] for row in rows] == ["chunk", "summary"]
    assert rows[-1]["metrics"]["wer"] == 0

