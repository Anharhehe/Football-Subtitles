"""Pure helpers for audio stress tests and lineup/settings ablations."""

from __future__ import annotations

import itertools
import math
import random
import wave
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

import numpy as np


DEFAULT_SEED = 2026
DEFAULT_COMPLETENESS = (100, 50, 25, 0)
MAX_MATRIX_RUNS = 12


def _float_audio(audio: Any) -> np.ndarray:
    values = np.asarray(audio)
    if values.ndim not in (1, 2):
        raise ValueError("audio must be mono or have shape (samples, channels)")
    if values.shape[0] == 0:
        raise ValueError("audio must contain at least one sample")
    if np.issubdtype(values.dtype, np.integer):
        info = np.iinfo(values.dtype)
        if np.issubdtype(values.dtype, np.unsignedinteger):
            midpoint = (info.max + 1) / 2
            values = (values.astype(np.float64) - midpoint) / midpoint
        else:
            values = values.astype(np.float64) / float(max(abs(info.min), info.max))
    else:
        values = values.astype(np.float64, copy=False)
    if not np.all(np.isfinite(values)):
        raise ValueError("audio must contain only finite samples")
    return values


def _read_wave(path: str | Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as wav:
        channels = wav.getnchannels()
        width = wav.getsampwidth()
        rate = wav.getframerate()
        frames = wav.readframes(wav.getnframes())
    if width == 1:
        data = np.frombuffer(frames, dtype=np.uint8).astype(np.float64)
        data = (data - 128.0) / 128.0
    elif width == 2:
        data = np.frombuffer(frames, dtype="<i2").astype(np.float64) / 32768.0
    elif width == 3:
        packed = np.frombuffer(frames, dtype=np.uint8).reshape(-1, 3)
        data_int = (
            packed[:, 0].astype(np.int32)
            | (packed[:, 1].astype(np.int32) << 8)
            | (packed[:, 2].astype(np.int32) << 16)
        )
        data_int = np.where(data_int & 0x800000, data_int - 0x1000000, data_int)
        data = data_int.astype(np.float64) / 8388608.0
    elif width == 4:
        data = np.frombuffer(frames, dtype="<i4").astype(np.float64) / 2147483648.0
    else:
        raise ValueError(f"unsupported PCM sample width: {width} bytes")
    data = data.reshape(-1, channels)
    return (data[:, 0] if channels == 1 else data), rate


def _resample(audio: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    if source_rate == target_rate:
        return audio
    if source_rate <= 0 or target_rate <= 0:
        raise ValueError("sample rates must be positive")
    length = max(1, int(round(len(audio) * target_rate / source_rate)))
    old_positions = np.arange(len(audio), dtype=np.float64)
    new_positions = np.linspace(0, max(0, len(audio) - 1), length)
    if audio.ndim == 1:
        return np.interp(new_positions, old_positions, audio)
    return np.column_stack(
        [np.interp(new_positions, old_positions, audio[:, channel])
         for channel in range(audio.shape[1])]
    )


def pink_noise(
    samples: int,
    sample_rate: int = 16_000,
    *,
    seed: int = DEFAULT_SEED,
    channels: int = 1,
    modulation_seconds: float = 3.0,
    modulation_depth: float = 0.3,
) -> np.ndarray:
    """Generate pink-ish noise with a slowly varying crowd-like level."""
    samples = int(samples)
    sample_rate = int(sample_rate)
    channels = int(channels)
    if samples <= 0 or sample_rate <= 0 or channels <= 0:
        raise ValueError("samples, sample_rate, and channels must be positive")
    if modulation_seconds <= 0 or not 0 <= modulation_depth < 1:
        raise ValueError("modulation_seconds must be positive and depth in [0, 1)")

    rng = np.random.default_rng(seed)
    result = np.empty((samples, channels), dtype=np.float64)
    frequencies = np.fft.rfftfreq(samples, d=1.0 / sample_rate)
    weighting = np.zeros_like(frequencies)
    if len(weighting) > 1:
        weighting[1:] = 1.0 / np.sqrt(frequencies[1:])
    for channel in range(channels):
        spectrum = np.fft.rfft(rng.standard_normal(samples))
        shaped = np.fft.irfft(spectrum * weighting, n=samples)
        shaped -= shaped.mean()
        rms = float(np.sqrt(np.mean(shaped**2)))
        if rms == 0:
            shaped = rng.standard_normal(samples)
            rms = float(np.sqrt(np.mean(shaped**2)))
        result[:, channel] = shaped / rms

    control_step = max(1, int(round(sample_rate * modulation_seconds)))
    control_positions = np.arange(0, samples, control_step, dtype=np.float64)
    if len(control_positions) == 1:
        control_positions = np.array([0.0, float(max(1, samples - 1))])
    gains = rng.uniform(
        1.0 - modulation_depth, 1.0 + modulation_depth, len(control_positions)
    )
    envelope = np.interp(np.arange(samples), control_positions, gains)
    envelope /= float(np.sqrt(np.mean(envelope**2)))
    result *= envelope[:, None]
    return result[:, 0] if channels == 1 else result


def active_speech_mask(
    speech: Any,
    sample_rate: int = 16_000,
    *,
    threshold_db: float = -35.0,
    frame_ms: float = 20.0,
) -> np.ndarray:
    """Estimate speech-active samples using short-frame RMS relative to peak RMS."""
    audio = _float_audio(speech)
    if sample_rate <= 0 or frame_ms <= 0:
        raise ValueError("sample_rate and frame_ms must be positive")
    mono = audio if audio.ndim == 1 else np.sqrt(np.mean(audio**2, axis=1))
    frame_size = max(1, int(round(sample_rate * frame_ms / 1000.0)))
    frame_rms = np.empty(len(mono), dtype=np.float64)
    peak = float(np.max(np.abs(mono)))
    if peak == 0:
        raise ValueError("cannot determine active speech in silent audio")
    threshold = peak * (10.0 ** (threshold_db / 20.0))
    for start in range(0, len(mono), frame_size):
        end = min(len(mono), start + frame_size)
        rms = float(np.sqrt(np.mean(mono[start:end] ** 2)))
        frame_rms[start:end] = rms
    mask = frame_rms >= threshold
    if not np.any(mask):
        raise ValueError("no active speech samples found")
    return mask


def _fit_noise(noise: np.ndarray, samples: int, channels: int) -> np.ndarray:
    if noise.shape[0] == 0:
        raise ValueError("noise must contain at least one sample")
    if noise.ndim == 2:
        if noise.shape[1] == channels:
            pass
        elif noise.shape[1] == 1:
            noise = noise[:, 0]
        else:
            noise = np.mean(noise, axis=1)
    if noise.ndim == 1 and channels > 1:
        noise = np.repeat(noise[:, None], channels, axis=1)
    repeats = int(math.ceil(samples / len(noise)))
    noise = np.tile(noise, (repeats,) + (1,) * (noise.ndim - 1))
    return noise[:samples]


def mix_noise(
    speech: Any,
    noise: Any,
    snr_db: float,
    *,
    sample_rate: int = 16_000,
    noise_sample_rate: int | None = None,
    speech_mask: Any = None,
) -> np.ndarray:
    """Mix noise at the requested SNR, measured only over active speech samples."""
    speech_audio = _float_audio(speech)
    try:
        snr_db = float(snr_db)
    except (TypeError, ValueError) as exc:
        raise ValueError("snr_db must be a finite number") from exc
    if not math.isfinite(snr_db):
        raise ValueError("snr_db must be a finite number")

    if isinstance(noise, (str, Path)):
        noise_audio, file_rate = _read_wave(noise)
        noise_sample_rate = noise_sample_rate or file_rate
    else:
        noise_audio = _float_audio(noise)
    if noise_sample_rate is not None and noise_sample_rate != sample_rate:
        noise_audio = _resample(noise_audio, int(noise_sample_rate), int(sample_rate))

    channels = 1 if speech_audio.ndim == 1 else speech_audio.shape[1]
    noise_audio = _fit_noise(noise_audio, len(speech_audio), channels)
    if speech_mask is None:
        mask = active_speech_mask(speech_audio, sample_rate)
    else:
        mask = np.asarray(speech_mask, dtype=bool)
        if mask.ndim != 1 or len(mask) != len(speech_audio):
            raise ValueError("speech_mask must be one boolean per audio sample")
        if not np.any(mask):
            raise ValueError("speech_mask must contain at least one active sample")

    selected_speech = speech_audio[mask]
    selected_noise = noise_audio[mask]
    speech_rms = float(np.sqrt(np.mean(selected_speech**2)))
    noise_rms = float(np.sqrt(np.mean(selected_noise**2)))
    if speech_rms == 0:
        raise ValueError("active speech samples have zero energy")
    if noise_rms == 0:
        raise ValueError("noise has zero energy over active speech samples")
    target_noise_rms = speech_rms / (10.0 ** (snr_db / 20.0))
    return speech_audio + noise_audio * (target_noise_rms / noise_rms)


def measure_snr_db(
    speech: Any,
    noisy: Any,
    *,
    speech_mask: Any = None,
    sample_rate: int = 16_000,
) -> float:
    """Measure signal-to-noise ratio on active speech samples."""
    clean = _float_audio(speech)
    mixed = _float_audio(noisy)
    if clean.shape != mixed.shape:
        raise ValueError("speech and noisy audio must have identical shapes")
    mask = (
        active_speech_mask(clean, sample_rate)
        if speech_mask is None else np.asarray(speech_mask, dtype=bool)
    )
    if mask.ndim != 1 or len(mask) != len(clean) or not np.any(mask):
        raise ValueError("speech_mask must select at least one audio sample")
    signal = clean[mask]
    noise = (mixed - clean)[mask]
    signal_rms = float(np.sqrt(np.mean(signal**2)))
    noise_rms = float(np.sqrt(np.mean(noise**2)))
    if signal_rms == 0 or noise_rms == 0:
        return math.inf if signal_rms > 0 else -math.inf
    return 20.0 * math.log10(signal_rms / noise_rms)


def evaluate_noise_stress(
    speech: Any,
    snr_levels: Iterable[float],
    evaluator: Callable[[np.ndarray, float], Any],
    *,
    noise: Any = None,
    sample_rate: int = 16_000,
    seed: int = DEFAULT_SEED,
    speech_mask: Any = None,
) -> list[dict]:
    """Apply each SNR and pass the mixed waveform to an injected evaluator."""
    audio = _float_audio(speech)
    channels = 1 if audio.ndim == 1 else audio.shape[1]
    rows = []
    for level in snr_levels:
        noise_for_run = (
            pink_noise(len(audio), sample_rate, seed=seed, channels=channels)
            if noise is None else noise
        )
        mixed = mix_noise(
            audio, noise_for_run, level, sample_rate=sample_rate,
            speech_mask=speech_mask,
        )
        rows.append({
            "snr_db": float(level),
            "measured_snr_db": measure_snr_db(
                audio, mixed, speech_mask=speech_mask, sample_rate=sample_rate
            ),
            "result": evaluator(mixed, float(level)),
        })
    return rows


def _full_lineup_names(setup: Any) -> tuple[str, ...]:
    return tuple(dict.fromkeys(
        str(player.name).strip()
        for player in getattr(setup, "players", [])
        if str(getattr(player, "name", "")).strip()
    ))


def build_lineup_ablations(
    setup: Any,
    *,
    seed: int = DEFAULT_SEED,
    percentages: Iterable[int] = DEFAULT_COMPLETENESS,
) -> list[dict]:
    """Build deterministic roster subsets while retaining full-lineup references."""
    players = list(getattr(setup, "players", []))
    references = _full_lineup_names(setup)
    requested = [int(value) for value in percentages]
    if any(value < 0 or value > 100 for value in requested):
        raise ValueError("lineup completeness percentages must be between 0 and 100")

    order = list(range(len(players)))
    random.Random(seed).shuffle(order)
    scenarios = []
    for percentage in requested:
        kept_count = int(math.floor(len(players) * percentage / 100.0 + 0.5))
        kept = set(order[:kept_count])
        selected_players = [player for index, player in enumerate(players) if index in kept]
        ablated_setup = replace(
            setup,
            players=selected_players,
            team_aliases=dict(getattr(setup, "team_aliases", {})),
            staff=list(getattr(setup, "staff", [])),
        )
        from fbsubs.match_setup import build_prompt

        prompt = build_prompt(ablated_setup, "en") if percentage > 0 else ""
        scenarios.append({
            "completeness": percentage,
            "lineup": ablated_setup,
            "players": tuple(selected_players),
            "inserted_names": tuple(player.name for player in selected_players)
            if percentage > 0 else (),
            "reference_names": references,
            "prompt": prompt,
        })
    return scenarios


def run_lineup_ablation(
    setup: Any,
    evaluator: Callable[[Mapping[str, Any]], Any],
    *,
    seed: int = DEFAULT_SEED,
    percentages: Iterable[int] = DEFAULT_COMPLETENESS,
) -> list[dict]:
    """Evaluate prepared ablations without constructing or invoking an ASR model."""
    rows = []
    for scenario in build_lineup_ablations(setup, seed=seed, percentages=percentages):
        rows.append({**scenario, "result": evaluator(scenario)})
    return rows


def _axis_values(values: Any, *, numeric: bool = False, boolean: bool = False) -> list[Any]:
    if isinstance(values, str):
        items = [item.strip() for item in values.split(",") if item.strip()]
    elif isinstance(values, Iterable) and not isinstance(values, (bytes, Mapping)):
        items = list(values)
    else:
        items = [values]
    if not items:
        raise ValueError("each settings-matrix axis must have at least one value")

    parsed = []
    for item in items:
        if numeric:
            try:
                number = float(item)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"chunk value must be numeric: {item!r}") from exc
            parsed.append(int(number) if number.is_integer() else number)
        elif boolean and isinstance(item, str):
            value = item.strip().lower()
            if value in {"on", "true", "yes", "1"}:
                parsed.append(True)
            elif value in {"off", "false", "no", "0"}:
                parsed.append(False)
            else:
                raise ValueError(f"VAD value must be on/off or true/false: {item!r}")
        else:
            parsed.append(item)
    return parsed


def parse_settings_matrix(
    models: Any,
    vad: Any,
    prompts: Any,
    chunks: Any,
    *,
    yes: bool = False,
    limit: int = MAX_MATRIX_RUNS,
    printer: Callable[[str], Any] = print,
) -> list[dict]:
    """Expand comma-separated setting axes and guard unexpectedly large grids."""
    axes = (
        ("model", _axis_values(models)),
        ("vad", _axis_values(vad, boolean=True)),
        ("prompt", _axis_values(prompts)),
        ("chunk", _axis_values(chunks, numeric=True)),
    )
    matrix = [
        dict(zip((name for name, _ in axes), values))
        for values in itertools.product(*(values for _, values in axes))
    ]
    printer(f"Settings matrix: {len(matrix)} runs")
    if len(matrix) > limit and not yes:
        raise ValueError(
            f"settings matrix has {len(matrix)} runs (limit {limit}); pass yes=True to continue"
        )
    return matrix


def run_settings_matrix(
    models: Any,
    vad: Any,
    prompts: Any,
    chunks: Any,
    evaluator: Callable[[Mapping[str, Any]], Any] | None = None,
    *,
    yes: bool = False,
    limit: int = MAX_MATRIX_RUNS,
    printer: Callable[[str], Any] = print,
) -> list[dict]:
    """Build the guarded grid, optionally executing each configuration callback."""
    matrix = parse_settings_matrix(
        models, vad, prompts, chunks, yes=yes, limit=limit, printer=printer
    )
    if evaluator is None:
        return matrix
    return [{**settings, "result": evaluator(settings)} for settings in matrix]


generate_pink_noise = pink_noise
add_noise = mix_noise
apply_noise = mix_noise
ablate_lineup = build_lineup_ablations
make_lineup_ablations = build_lineup_ablations
lineup_ablation = run_lineup_ablation
settings_grid = parse_settings_matrix
settings_matrix = parse_settings_matrix
parse_settings_grid = parse_settings_matrix
run_settings_grid = run_settings_matrix
