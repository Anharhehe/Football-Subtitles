"""Runtime device selection for the ASR and translation models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable


_DEVICE_CHOICES = {"auto", "cpu", "cuda"}


@dataclass(frozen=True)
class RuntimeDevices:
    asr_device: str
    mt_device: str
    compute_type: str


def validate_device_options(
    asr_device: str = "auto",
    mt_device: str = "auto",
    compute_type: str | None = None,
) -> None:
    if not isinstance(asr_device, str) or asr_device not in _DEVICE_CHOICES:
        raise ValueError("ASR device must be one of: auto, cpu, cuda")
    if not isinstance(mt_device, str) or mt_device not in _DEVICE_CHOICES:
        raise ValueError("MT device must be one of: auto, cpu, cuda")
    if compute_type is not None and (
        not isinstance(compute_type, str) or not compute_type.strip()
    ):
        raise ValueError("compute type must be a non-empty string")


def resolve_devices(
    asr_device: str = "auto",
    mt_device: str = "auto",
    compute_type: str | None = None,
    *,
    warning: Callable[[str], None] = print,
) -> RuntimeDevices:
    """Resolve ASR and MT independently, honoring their different CUDA runtimes."""
    validate_device_options(asr_device, mt_device, compute_type)

    if asr_device == "auto":
        import ctranslate2

        selected_asr = (
            "cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu"
        )
    else:
        selected_asr = asr_device

    if mt_device == "auto":
        import torch

        cuda_available = bool(torch.cuda.is_available())
        selected_mt = "cuda" if cuda_available else "cpu"
    elif mt_device == "cuda":
        import torch

        if not torch.cuda.is_available():
            warning(
                "WARNING: --mt-device cuda was requested, but PyTorch CUDA is "
                "unavailable; using CPU for translation."
            )
            selected_mt = "cpu"
        else:
            selected_mt = "cuda"
    else:
        selected_mt = mt_device

    selected_compute_type = compute_type or (
        "float16" if selected_asr == "cuda" else "int8"
    )
    return RuntimeDevices(
        asr_device=selected_asr,
        mt_device=selected_mt,
        compute_type=selected_compute_type,
    )


def print_runtime_devices(devices: RuntimeDevices) -> None:
    print(
        f"Runtime devices: ASR={devices.asr_device} "
        f"(compute_type={devices.compute_type}), MT={devices.mt_device}",
        flush=True,
    )
