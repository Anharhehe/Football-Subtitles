from fbsubs import pipeline
from fbsubs.hooks import MatchContext


def test_run_pipeline_file_accepts_explicit_none_context(monkeypatch):
    seen = {}

    class FakeSource:
        def __init__(self, *args, **kwargs):
            pass

    def fake_run_pipeline(source_obj, lang, **kwargs):
        seen["context"] = kwargs["ctx"]
        return ["complete result list"]

    monkeypatch.setattr(pipeline, "FileSource", FakeSource)
    monkeypatch.setattr(pipeline, "run_pipeline", fake_run_pipeline)

    result = pipeline.run_pipeline_file("clip.mp4", "es", ctx=None)

    assert result == ["complete result list"]
    assert seen["context"] is None


def test_run_pipeline_file_can_disable_correction(monkeypatch):
    seen = {}

    class FakeSource:
        def __init__(self, *args, **kwargs):
            pass

    def fake_run_pipeline(source_obj, lang, **kwargs):
        seen["context"] = kwargs["ctx"]
        return []

    monkeypatch.setattr(pipeline, "FileSource", FakeSource)
    monkeypatch.setattr(pipeline, "run_pipeline", fake_run_pipeline)

    pipeline.run_pipeline_file("clip.mp4", "es", correction_enabled=False)

    assert isinstance(seen["context"], MatchContext)
    assert seen["context"].correction_enabled is False
    assert seen["context"].corrector is None


def test_translate_text_runs_without_asr():
    class EchoTranslator:
        def __init__(self):
            self.calls = []

        def translate(self, text, lang, beam_size):
            self.calls.append((text, lang, beam_size))
            return f"translated: {text}"

    translator = EchoTranslator()
    result = pipeline.translate_text(
        "comentario de prueba", "es", None, translator, beam_mt=3
    )

    assert result == "translated: comentario de prueba"
    assert translator.calls == [("comentario de prueba", "es", 3)]
