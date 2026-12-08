from types import SimpleNamespace

from fbsubs import asr
from fbsubs.asr import LocalASR, collapse_repeats


def test_collapse_repeated_phrase_keeps_two_copies():
    assert collapse_repeats("lo que es " * 8) == "lo que es lo que es"


def test_collapse_repeated_word_keeps_two_copies():
    assert collapse_repeats("gol " * 8) == "gol gol"


def test_normal_sentences_and_legitimate_repeats_are_unchanged():
    sentence = "lo que es lo que pasa en el partido"
    assert collapse_repeats(sentence) == sentence
    assert collapse_repeats("no no no") == "no no no"
    assert collapse_repeats("gol gol gol") == "gol gol gol"


def test_transcribe_uses_fallback_and_repetition_controls():
    class FakeModel:
        def transcribe(self, audio, **kwargs):
            self.kwargs = kwargs
            return iter([type("Segment", (), {"text": "hola"})()]), None

    asr = object.__new__(LocalASR)
    asr.model = FakeModel()

    assert asr.transcribe_chunk(
        [], "es", vad_filter=False, vad_threshold=0.25
    ) == "hola"
    assert asr.model.kwargs["temperature"] == [0.0, 0.2, 0.4]
    assert asr.model.kwargs["compression_ratio_threshold"] == 2.4
    assert asr.model.kwargs["log_prob_threshold"] == -1.0
    assert asr.model.kwargs["repetition_penalty"] == 1.1
    assert asr.model.kwargs["max_new_tokens"] == 128
    assert asr.model.kwargs["vad_filter"] is False
    assert asr.model.kwargs["vad_parameters"] == {
        "threshold": 0.25,
        "min_speech_duration_ms": 100,
        "min_silence_duration_ms": 300,
    }


def test_transcribe_marks_only_collapsed_repetition():
    class FakeModel:
        def __init__(self, text):
            self.text = text

        def transcribe(self, audio, **kwargs):
            segment = type("Segment", (), {"text": self.text})()
            return iter([segment]), None

    asr = object.__new__(LocalASR)
    asr.model = FakeModel("gol " * 8)
    asr.last_flags = []
    assert asr.transcribe_chunk([], "es") == "gol gol"
    assert asr.last_flags == ["collapsed_repeats"]

    asr.model = FakeModel("gol gol")
    assert asr.transcribe_chunk([], "es") == "gol gol"
    assert asr.last_flags == []


def test_windows_cuda_dll_directories_are_registered_and_prepended(
    tmp_path, monkeypatch
):
    site_packages = tmp_path / "Lib" / "site-packages"
    nvidia_root = site_packages / "nvidia"
    cublas_bin = nvidia_root / "cublas" / "bin"
    cudnn_bin = nvidia_root / "cudnn" / "bin"
    cublas_bin.mkdir(parents=True)
    cudnn_bin.mkdir(parents=True)
    monkeypatch.setattr(asr.os, "name", "nt")
    monkeypatch.setattr(
        asr.importlib.util,
        "find_spec",
        lambda name: SimpleNamespace(
            submodule_search_locations=[str(nvidia_root)]
        ),
    )
    monkeypatch.setattr(asr.sys, "prefix", str(tmp_path))
    added = []
    monkeypatch.setattr(
        asr.os, "add_dll_directory", lambda path: added.append(path) or path,
        raising=False,
    )
    monkeypatch.setenv("PATH", "original-path")

    asr._add_cuda_dll_directories()

    assert set(added) == {str(cublas_bin), str(cudnn_bin)}
    path_entries = asr.os.environ["PATH"].split(asr.os.pathsep)
    assert set(path_entries[:2]) == {str(cublas_bin), str(cudnn_bin)}
    assert path_entries[-1] == "original-path"


def test_cuda_dll_setup_is_a_noop_off_windows(monkeypatch):
    monkeypatch.setattr(asr.os, "name", "posix")
    monkeypatch.setattr(
        asr.importlib.util,
        "find_spec",
        lambda _name: (_ for _ in ()).throw(AssertionError("must not search")),
    )

    asr._add_cuda_dll_directories()
