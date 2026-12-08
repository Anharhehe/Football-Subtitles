import numpy as np

from fbsubs import pipeline
from fbsubs.glossary import Glossary
from fbsubs.hooks import MatchContext
from fbsubs.models import AudioChunk


def test_suspicious_asr_text_is_retained_and_not_translated(monkeypatch, capsys):
    class FakeASR:
        def __init__(self, **kwargs):
            pass

        def warmup(self):
            pass

        def transcribe_chunk(
            self,
            audio,
            lang,
            prompt=None,
            beam_size=1,
            vad_filter=True,
            vad_threshold=0.5,
        ):
            assert prompt == ""
            assert vad_filter is False
            assert vad_threshold == 0.25
            return "uno dos tres cuatro cinco seis siete"

    class FakeTranslator:
        def __init__(self, **kwargs):
            self.translations = []

        def load(self, lang):
            pass

        def translate(self, text, lang, beam_size=2):
            self.translations.append(text)
            return "translated"

    class FakeSource:
        stream_start = 0.0

        def __iter__(self):
            yield AudioChunk(
                index=0,
                start_s=0.0,
                end_s=1.0,
                audio=np.zeros(16000),
                arrival=0.0,
            )

    translator = FakeTranslator()
    monkeypatch.setattr(pipeline, "check_ffmpeg", lambda: None)
    monkeypatch.setattr(pipeline, "LocalASR", FakeASR)
    monkeypatch.setattr(pipeline, "MarianTranslator", lambda **kwargs: translator)

    results = pipeline.run_pipeline(
        FakeSource(),
        "es",
        chunk_seconds=1.0,
        no_vad=True,
        vad_threshold=0.25,
    )

    assert len(results) == 1
    assert results[0].original_text == "uno dos tres cuatro cinco seis siete"
    assert results[0].skipped_reason == "suspect"
    assert results[0].flags == ["suspect"]
    assert results[0].english_text == ""
    assert translator.translations == ["hola"]
    assert "WARNING: suspicious ASR output (possible hallucination)" in capsys.readouterr().out


def test_missing_glossary_placeholder_retries_unprotected_translation():
    class FakeASR:
        def transcribe_chunk(
            self,
            audio,
            lang,
            prompt=None,
            beam_size=1,
            vad_filter=True,
            vad_threshold=0.5,
        ):
            return "golazo"

    class DroppingTranslator:
        def __init__(self):
            self.inputs = []

        def translate(self, text, lang, beam_size=2):
            self.inputs.append(text)
            return "lost placeholder" if len(self.inputs) == 1 else "a stunning goal"

    ctx = MatchContext(
        setup=None,
        corrector=None,
        glossary=Glossary.load(),
        prompt="",
    )
    translator = DroppingTranslator()
    result = pipeline.process_chunk(
        AudioChunk(0, 0.0, 5.0, np.zeros(80000), arrival=100.0),
        "es",
        FakeASR(),
        translator,
        ctx,
        1,
        2,
        100.0,
        "file",
    )
    assert translator.inputs == ["ZZ1ZZ", "golazo"]
    assert result.placeholder_fallback is True
    assert result.flags == ["placeholder_fallback"]
    assert result.english_text == "a stunning goal"
    assert result.glossary_hits[0]["term"] == "golazo"


def test_collapsed_repeat_flag_is_carried_into_subtitle_result():
    class FakeASR:
        last_flags = ["collapsed_repeats"]

        def transcribe_chunk(self, *args, **kwargs):
            return "gol gol"

    class FakeTranslator:
        def translate(self, text, lang, beam_size=2):
            return "goal goal"

    result = pipeline.process_chunk(
        AudioChunk(0, 0.0, 5.0, np.zeros(80000), arrival=100.0),
        "es",
        FakeASR(),
        FakeTranslator(),
        None,
        1,
        2,
        100.0,
        "file",
    )

    assert result.flags == ["collapsed_repeats"]
    assert result.corrected_text == "gol gol"
    assert result.english_text == "goal goal"


def test_asr_error_is_flagged_on_subtitle_result():
    class BrokenASR:
        def transcribe_chunk(self, *args, **kwargs):
            raise RuntimeError("asr unavailable")

    class UnusedTranslator:
        def translate(self, *args, **kwargs):
            raise AssertionError("translation should not run after ASR error")

    result = pipeline.process_chunk(
        AudioChunk(0, 0.0, 5.0, np.zeros(80000), arrival=100.0),
        "es",
        BrokenASR(),
        UnusedTranslator(),
        None,
        1,
        2,
        100.0,
        "file",
    )

    assert result.skipped_reason == "error: asr unavailable"
    assert result.flags == ["error", "asr_error"]


def test_repeated_asr_error_prints_and_stops_after_first_three_chunks(capsys):
    class BrokenASR:
        def transcribe_chunk(self, *args, **kwargs):
            raise RuntimeError("CUDA DLL unavailable")

    class UnusedTranslator:
        def translate(self, *args, **kwargs):
            raise AssertionError("translation should not run after ASR error")

    class Source:
        stream_start = 0.0

        def __iter__(self):
            for index in range(5):
                yield AudioChunk(
                    index=index,
                    start_s=index * 5.0,
                    end_s=(index + 1) * 5.0,
                    audio=np.zeros(80000),
                    arrival=0.0,
                )

    results = pipeline.run_pipeline(
        Source(),
        "es",
        ctx=None,
        asr=BrokenASR(),
        translator=UnusedTranslator(),
    )

    output = capsys.readouterr().out
    assert len(results) == 3
    assert output.count("ERROR: ASR failed on chunk") == 3
    assert "CUDA DLL unavailable" in output
    assert "first 3 chunks with the same error" in output
    assert "try --device cpu" in output


def test_asr_run_continues_when_first_three_errors_are_not_identical():
    class ChangingASR:
        def __init__(self):
            self.index = 0

        def transcribe_chunk(self, *args, **kwargs):
            self.index += 1
            if self.index == 1:
                raise RuntimeError("first error")
            if self.index == 2:
                raise RuntimeError("second error")
            if self.index == 3:
                raise RuntimeError("third error")
            return "hola"

    class Translator:
        def translate(self, text, lang, beam_size=2):
            return "hello"

    class Source:
        stream_start = 0.0

        def __iter__(self):
            for index in range(4):
                yield AudioChunk(
                    index=index,
                    start_s=index * 5.0,
                    end_s=(index + 1) * 5.0,
                    audio=np.zeros(80000),
                    arrival=0.0,
                )

    results = pipeline.run_pipeline(
        Source(),
        "es",
        ctx=None,
        asr=ChangingASR(),
        translator=Translator(),
    )

    assert len(results) == 4
    assert results[-1].english_text == "hello"
