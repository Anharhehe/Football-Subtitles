from typing import Iterator

from .config import MIN_LAST_CHUNK_SECONDS, SAMPLE_RATE
from .models import AudioChunk


def iter_chunks(audio, chunk_seconds, max_seconds=None) -> Iterator[AudioChunk]:
    if chunk_seconds <= 0:
        raise ValueError("chunk_seconds must be greater than zero")

    total_duration = len(audio) / SAMPLE_RATE
    effective_duration = total_duration if max_seconds is None else min(total_duration, max_seconds)
    if effective_duration < 0:
        effective_duration = 0

    index = 0
    start_s = 0.0
    while start_s < effective_duration:
        end_s = min(start_s + chunk_seconds, effective_duration)
        if end_s - start_s < MIN_LAST_CHUNK_SECONDS:
            break
        start_sample = int(round(start_s * SAMPLE_RATE))
        end_sample = int(round(end_s * SAMPLE_RATE))
        yield AudioChunk(
            index=index,
            start_s=start_s,
            end_s=end_s,
            audio=audio[start_sample:end_sample].copy(),
        )
        index += 1
        start_s = end_s
