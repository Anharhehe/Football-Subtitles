from dataclasses import dataclass, asdict, field

import numpy as np


@dataclass
class AudioChunk:
    index: int
    start_s: float
    end_s: float
    audio: np.ndarray
    arrival: float | None = None


@dataclass
class SubtitleResult:
    chunk_index: int
    lang: str
    start_s: float
    end_s: float
    original_text: str
    corrected_text: str
    english_text: str
    asr_ms: float
    correction_ms: float
    translate_ms: float
    processing_ms: float
    delay_ms: float
    audio_duration_s: float
    rtf: float
    skipped_reason: str
    restore_ms: float = 0.0
    scheduled_s: float = 0.0
    true_delay_ms: float = 0.0
    name_matches: list = field(default_factory=list)
    glossary_hits: list = field(default_factory=list)
    correction_enabled: bool = True
    source: str = "file"
    placeholder_fallback: bool = False
    flags: list[str] = field(default_factory=list)

    def to_dict(self):
        return asdict(self)
