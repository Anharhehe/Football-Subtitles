import importlib.metadata
import json
import platform
import sys
from pathlib import Path

import psutil


def collect_system_info(packages: tuple[str, ...] = (
    "numpy", "torch", "transformers", "faster-whisper",
    "ctranslate2", "psutil", "sacrebleu",
)) -> dict:
    gpu = None
    try:
        import torch
        if torch.cuda.is_available():
            gpu = [torch.cuda.get_device_name(index) for index in range(torch.cuda.device_count())]
    except Exception:
        pass

    versions = {}
    for package in packages:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None

    return {
        "cpu": platform.processor() or platform.machine(),
        "cores": psutil.cpu_count(logical=True),
        "physical_cores": psutil.cpu_count(logical=False),
        "ram_gb": round(psutil.virtual_memory().total / (1024 ** 3), 2),
        "gpu": gpu,
        "os": platform.platform(),
        "python": platform.python_version(),
        "python_executable": sys.executable,
        "packages": versions,
        "package_versions": versions,
    }


system_info = collect_system_info
get_system_info = collect_system_info
collect_sysinfo = collect_system_info


def write_system_info(path: str | Path, packages: tuple[str, ...] | None = None) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    info = collect_system_info() if packages is None else collect_system_info(packages)
    with destination.open("w", encoding="utf-8") as handle:
        json.dump(info, handle, ensure_ascii=False, indent=2)
    return destination


write_sysinfo = write_system_info
