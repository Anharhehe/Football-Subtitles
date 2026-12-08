import importlib.util
import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = PROJECT_ROOT / "real time test" / "evaluate_clip.py"
SPEC = importlib.util.spec_from_file_location("realtime_clip_evaluation", SCRIPT_PATH)
evaluation = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(evaluation)


def test_read_reference_removes_embedded_timestamps(tmp_path):
    reference = tmp_path / "reference.txt"
    reference.write_text(
        "(0:00) Hola, mundo. (1:05) ¡Gol!\n",
        encoding="utf-8",
    )

    assert evaluation.read_reference(reference) == "Hola, mundo. ¡Gol!"
    assert evaluation._reference_end_seconds(reference) == 65


def test_run_evaluation_writes_transcripts_subtitles_and_scores(tmp_path):
    video = tmp_path / "clip.mp4"
    source_reference = tmp_path / "spanish.txt"
    english_reference = tmp_path / "english.txt"
    video.write_bytes(b"test video placeholder")
    source_reference.write_text("(0:00) Hola mundo.\n", encoding="utf-8")
    english_reference.write_text("(0:00) Hello world.\n", encoding="utf-8")

    def fake_pipeline(video_path, lang, **kwargs):
        assert video_path == str(video.resolve())
        assert lang == "es"
        assert kwargs["realtime"] is False
        return [
            {
                "start_s": 0.0,
                "end_s": 5.0,
                "original_text": "Hola mundo.",
                "english_text": "Hello world.",
            }
        ]

    output_dir = tmp_path / "output"
    report = evaluation.run_evaluation(
        video,
        source_reference,
        english_reference,
        output_dir,
        pipeline_runner=fake_pipeline,
    )

    assert report["scores"]["spanish_asr"]["wer"] == 0
    assert report["scores"]["english_translation"]["wer"] == 0
    report_text = evaluation._report_text(report)
    assert "BLEU: 100.00 / 100" in report_text
    assert "chrF++: 100.00 / 100" in report_text
    assert (output_dir / "model_spanish.txt").read_text(encoding="utf-8") == (
        "[00:00:00.000] Hola mundo.\n"
    )
    assert "Hello world." in (output_dir / "model_subtitles.srt").read_text(
        encoding="utf-8"
    )
    saved_report = json.loads(
        (output_dir / "evaluation_results.json").read_text(encoding="utf-8")
    )
    assert saved_report["chunks"] == 1


def test_run_evaluation_limits_audio_to_common_reference_coverage(tmp_path):
    video = tmp_path / "clip.mp4"
    source_reference = tmp_path / "spanish.txt"
    english_reference = tmp_path / "english.txt"
    video.write_bytes(b"test video placeholder")
    source_reference.write_text(
        "(0:00) Hola. (0:05) mundo.\n",
        encoding="utf-8",
    )
    english_reference.write_text(
        "(0:00) Hello. (0:07) world.\n",
        encoding="utf-8",
    )
    captured = {}

    def fake_pipeline(video_path, lang, **kwargs):
        captured.update(kwargs)
        return [
            {
                "start_s": 0.0,
                "end_s": 5.0,
                "original_text": "Hola mundo.",
                "english_text": "Hello world.",
            }
        ]

    report = evaluation.run_evaluation(
        video,
        source_reference,
        english_reference,
        tmp_path / "output",
        pipeline_runner=fake_pipeline,
    )

    assert captured["max_seconds"] == 5
    assert report["reference_limit_seconds"] == 5
    assert "Reference coverage end: 00:00:05.000" in evaluation._report_text(report)
