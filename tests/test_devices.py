import sys
from types import SimpleNamespace

import pytest

from fbsubs.devices import resolve_devices


@pytest.mark.parametrize(
    ("cuda_count", "torch_cuda", "expected_asr", "expected_mt", "compute_type"),
    [
        (1, True, "cuda", "cuda", "float16"),
        (0, False, "cpu", "cpu", "int8"),
    ],
)
def test_auto_device_selection_uses_each_runtime(
    monkeypatch,
    cuda_count,
    torch_cuda,
    expected_asr,
    expected_mt,
    compute_type,
):
    monkeypatch.setitem(
        sys.modules,
        "ctranslate2",
        SimpleNamespace(get_cuda_device_count=lambda: cuda_count),
    )
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: torch_cuda)),
    )

    devices = resolve_devices()

    assert devices.asr_device == expected_asr
    assert devices.mt_device == expected_mt
    assert devices.compute_type == compute_type


def test_explicit_mt_cuda_without_torch_cuda_warns_and_uses_cpu(monkeypatch, capsys):
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False)),
    )

    devices = resolve_devices(asr_device="cpu", mt_device="cuda")

    assert devices.asr_device == "cpu"
    assert devices.mt_device == "cpu"
    assert devices.compute_type == "int8"
    assert "PyTorch CUDA is unavailable" in capsys.readouterr().out


def test_asr_compute_type_override_is_preserved(monkeypatch):
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False)),
    )

    devices = resolve_devices(
        asr_device="cpu", mt_device="cpu", compute_type="float32"
    )

    assert devices.compute_type == "float32"


def test_invalid_device_is_rejected():
    with pytest.raises(ValueError, match="ASR device"):
        resolve_devices(asr_device="mps", mt_device="cpu")
    with pytest.raises(ValueError, match="MT device"):
        resolve_devices(asr_device="cpu", mt_device=[])
    with pytest.raises(ValueError, match="compute type"):
        resolve_devices(asr_device="cpu", mt_device="cpu", compute_type=1)


def test_cuda_whisper_load_error_preserves_reason_and_cpu_guidance(monkeypatch):
    class BrokenWhisperModel:
        def __init__(self, *args, **kwargs):
            raise OSError("DLL load failed")

    monkeypatch.setitem(
        sys.modules,
        "faster_whisper",
        SimpleNamespace(WhisperModel=BrokenWhisperModel),
    )

    from fbsubs.asr import LocalASR

    with pytest.raises(RuntimeError, match="DLL load failed") as error:
        LocalASR(device="cuda")
    assert "--device cpu" in str(error.value)


def test_translator_never_selects_cuda_when_torch_reports_unavailable(monkeypatch):
    import torch

    from fbsubs.translate import MarianTranslator

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    translator = MarianTranslator(device="cuda")

    assert translator.device == "cpu"
