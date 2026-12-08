from pathlib import Path


def test_web_defaults_match_large_whisper_cuda_profile():
    project_root = Path(__file__).resolve().parents[1]
    html = (
        project_root / "src" / "fbsubs" / "static" / "index.html"
    ).read_text(encoding="utf-8")

    assert '<input id="no-vad" type="checkbox" checked>' in html
    assert '<option value="large-v3" selected>large-v3</option>' in html
    assert '<option value="cuda" selected>CUDA</option>' in html
    assert '<option value="float16" selected>float16</option>' in html
