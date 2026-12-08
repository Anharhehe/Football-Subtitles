import importlib.util
import os
from pathlib import Path
import sys

import numpy as np

from .config import SUPPORTED_LANGS


_DLL_DIRECTORY_HANDLES = []
_REGISTERED_DLL_DIRECTORIES = set()


def _add_cuda_dll_directories() -> None:
    if os.name != "nt":
        return

    package_roots = []
    try:
        spec = importlib.util.find_spec("nvidia")
        if spec and spec.submodule_search_locations:
            package_roots.extend(
                Path(location) for location in spec.submodule_search_locations
            )
    except (ImportError, ValueError, AttributeError):
        pass

    for site_packages in {
        Path(sys.prefix) / "Lib" / "site-packages",
        Path(sys.prefix) / "lib" / "site-packages",
    }:
        package_roots.append(site_packages / "nvidia")

    directories = []
    for package_root in package_roots:
        try:
            directories.extend(
                directory for directory in package_root.glob("*/bin")
                if directory.is_dir()
            )
        except OSError:
            continue

    path_entries = os.environ.get("PATH", "").split(os.pathsep)
    existing = {
        os.path.normcase(os.path.abspath(entry))
        for entry in path_entries
        if entry
    }
    prepended = []
    for directory in directories:
        try:
            resolved = str(directory.resolve())
            key = os.path.normcase(resolved)
        except OSError:
            continue
        if key not in _REGISTERED_DLL_DIRECTORIES:
            try:
                handle = os.add_dll_directory(resolved)
                _DLL_DIRECTORY_HANDLES.append(handle)
                _REGISTERED_DLL_DIRECTORIES.add(key)
            except (OSError, AttributeError, TypeError):
                pass
        if key not in existing:
            prepended.append(resolved)
            existing.add(key)

    if prepended:
        os.environ["PATH"] = os.pathsep.join(
            prepended + [entry for entry in path_entries if entry]
        )


def collapse_repeats(text: str, max_repeats=3) -> str:
    words = text.split()
    collapsed = []
    index = 0

    while index < len(words):
        repeated_phrase = None
        repeated_count = 0
        for phrase_length in range(1, min(6, (len(words) - index) // 2) + 1):
            phrase = words[index:index + phrase_length]
            count = 1
            while words[
                index + count * phrase_length:index + (count + 1) * phrase_length
            ] == phrase:
                count += 1
            if count > max_repeats and (
                count > repeated_count
                or (
                    count == repeated_count
                    and phrase_length > len(repeated_phrase or [])
                )
            ):
                repeated_phrase = phrase
                repeated_count = count

        if repeated_phrase is None:
            collapsed.append(words[index])
            index += 1
        else:
            collapsed.extend(repeated_phrase * 2)
            index += len(repeated_phrase) * repeated_count

    return " ".join(collapsed)


class LocalASR:
    def __init__(self, model_size="small", device="auto", compute_type=None):
        _add_cuda_dll_directories()
        from .devices import resolve_devices

        devices = resolve_devices(asr_device=device, mt_device="cpu", compute_type=compute_type)
        device = devices.asr_device
        if compute_type is None:
            compute_type = devices.compute_type
        self.device = device
        self.compute_type = compute_type
        self.last_flags = []
        try:
            from faster_whisper import WhisperModel

            self.model = WhisperModel(
                model_size, device=device, compute_type=compute_type
            )
        except Exception as error:
            if device != "cuda":
                raise
            raise RuntimeError(
                "Could not load faster-whisper on CUDA: "
                f"{error}. Try running with --device cpu."
            ) from error

    def warmup(self) -> None:
        silence = np.zeros(16000, dtype=np.float32)
        try:
            self.transcribe_chunk(silence, "es", prompt=None, beam_size=1)
        except Exception as error:
            if self.device != "cuda":
                raise
            raise RuntimeError(
                "Could not initialize faster-whisper on CUDA: "
                f"{error}. Try running with --device cpu."
            ) from error

    def transcribe_chunk(
        self,
        audio,
        lang,
        prompt=None,
        beam_size=1,
        vad_filter=True,
        vad_threshold=0.5,
    ) -> str:
        if lang not in SUPPORTED_LANGS:
            raise ValueError(
                f"Unsupported language '{lang}'. Supported codes: {', '.join(SUPPORTED_LANGS)}"
            )
        if not 0.0 <= vad_threshold <= 1.0:
            raise ValueError("vad_threshold must be between 0.0 and 1.0")
        segments, _ = self.model.transcribe(
            audio,
            language=lang,
            task="transcribe",
            beam_size=beam_size,
            temperature=[0.0, 0.2, 0.4],
            compression_ratio_threshold=2.4,
            log_prob_threshold=-1.0,
            repetition_penalty=1.1,
            max_new_tokens=128,
            condition_on_previous_text=False,
            initial_prompt=prompt or None,
            vad_filter=vad_filter,
            vad_parameters=dict(
                threshold=vad_threshold,
                min_speech_duration_ms=100,
                min_silence_duration_ms=300,
            ),
            no_speech_threshold=0.6,
        )
        text = " ".join(segment.text.strip() for segment in segments).strip()
        collapsed = collapse_repeats(text)
        self.last_flags = ["collapsed_repeats"] if collapsed != text else []
        return collapsed
