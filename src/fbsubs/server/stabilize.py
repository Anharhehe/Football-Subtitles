from collections import deque
from dataclasses import dataclass
import re

from ..config import (
    BACKLOG_SPEEDUP_AT,
    CUE_MAX_CHARS_PER_LINE,
    CUE_MAX_LINES,
    MAX_DISPLAY_S,
    MIN_DISPLAY_S,
    READING_CPS,
)


_REPEATED_PUNCTUATION = re.compile(r"([^\w\s])\1{2,}", re.UNICODE)
_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+")
_LONG_CLAUSE_BOUNDARY = re.compile(
    r"(?<=,)\s+|\s+(?=(?:and|but|so|because)\b)", re.IGNORECASE
)
_LEADING_BULLETS = re.compile(r"^[\-\u2013\u2014\u2022\u2043\u25aa\u25cf*]+\s*")
_WORD = re.compile(r"\S+")
_MAX_CUE_CHARS = CUE_MAX_CHARS_PER_LINE * CUE_MAX_LINES


class _FrozenLines(list):
    def _immutable(self, *args, **kwargs):
        raise TypeError("cue text lines are immutable")

    __setitem__ = _immutable
    __delitem__ = _immutable
    append = _immutable
    clear = _immutable
    extend = _immutable
    insert = _immutable
    pop = _immutable
    remove = _immutable
    reverse = _immutable
    sort = _immutable
    __iadd__ = _immutable
    __imul__ = _immutable


@dataclass(frozen=True)
class Cue:
    text_lines: list[str]
    start_s: float
    end_s: float
    chars: int

    def __post_init__(self):
        object.__setattr__(self, "text_lines", _FrozenLines(self.text_lines))


@dataclass(frozen=True)
class _Token:
    text: str
    space_before: bool


@dataclass(frozen=True)
class _QueuedCue:
    cue: Cue
    pushed_at: float


def _split_long_unit(unit: str) -> list[str]:
    if len(unit) <= _MAX_CUE_CHARS:
        return [unit]
    parts = _LONG_CLAUSE_BOUNDARY.split(unit)
    if len(parts) == 1:
        return [unit]

    split_units = []
    for part in parts:
        part = part.strip()
        if part:
            split_units.extend(_split_long_unit(part))
    return split_units


def _tokens_from_units(units: list[str]) -> list[_Token]:
    tokens = []
    for unit in units:
        for match in _WORD.finditer(unit):
            word = match.group(0)
            if len(word) <= CUE_MAX_CHARS_PER_LINE:
                tokens.append(_Token(word, bool(tokens)))
                continue
            for offset in range(0, len(word), CUE_MAX_CHARS_PER_LINE):
                fragment = word[offset:offset + CUE_MAX_CHARS_PER_LINE]
                tokens.append(_Token(fragment, bool(tokens) and offset == 0))
    return tokens


def _render_tokens(tokens: list[_Token]) -> str:
    rendered = ""
    for index, token in enumerate(tokens):
        if index and token.space_before:
            rendered += " "
        rendered += token.text
    return rendered


def _best_lines(tokens: list[_Token]) -> list[str] | None:
    text = _render_tokens(tokens)
    if len(text) <= CUE_MAX_CHARS_PER_LINE:
        return [text]

    space_boundaries = [
        index for index in range(1, len(tokens))
        if tokens[index].space_before
    ]
    continuation_boundaries = [
        index for index in range(1, len(tokens))
        if not tokens[index].space_before
    ]
    for boundaries in (space_boundaries, continuation_boundaries):
        valid = []
        for index in boundaries:
            left = _render_tokens(tokens[:index])
            right = _render_tokens(tokens[index:])
            if len(left) <= CUE_MAX_CHARS_PER_LINE and len(right) <= CUE_MAX_CHARS_PER_LINE:
                valid.append((abs(len(left) - len(right)), left, right))
        if valid:
            break
    if not valid:
        return None

    _, left, right = min(valid, key=lambda item: item[0])
    return [left, right]


def split_text(text: str) -> list[list[str]]:
    """Split transcript text into cues of at most two 42-character lines."""
    text = _REPEATED_PUNCTUATION.sub(r"\1", text or "")
    text = re.sub(r"\s+", " ", text).strip()
    text = _LEADING_BULLETS.sub("", text).strip()
    if not text or not any(character.isalnum() for character in text):
        return []

    units = []
    for sentence in _SENTENCE_BOUNDARY.split(text):
        sentence = sentence.strip()
        if sentence:
            units.extend(_split_long_unit(sentence))
    tokens = _tokens_from_units(units)

    cues = []
    current = []
    for token in tokens:
        candidate = current + [token]
        candidate_text = _render_tokens(candidate)
        if (
            len(candidate_text) <= _MAX_CUE_CHARS
            and _best_lines(candidate) is not None
        ):
            current = candidate
            continue
        if current:
            cues.append(_best_lines(current))
        current = [token]

    if current:
        cues.append(_best_lines(current))
    return cues


def make_cues(result) -> list[Cue]:
    lines_by_cue = split_text(getattr(result, "english_text", ""))
    if not lines_by_cue:
        return []

    start_s = float(getattr(result, "start_s"))
    end_s = float(getattr(result, "end_s"))
    duration = max(0.0, end_s - start_s)
    char_counts = [sum(len(line) for line in lines) for lines in lines_by_cue]
    total_chars = sum(char_counts)
    if total_chars == 0:
        return []

    cues = []
    cursor = start_s
    for index, (lines, chars) in enumerate(zip(lines_by_cue, char_counts)):
        cue_end = (
            end_s if index == len(lines_by_cue) - 1
            else cursor + duration * chars / total_chars
        )
        cues.append(Cue(list(lines), cursor, cue_end, chars))
        cursor = cue_end
    return cues


def _format_srt_time(seconds: float) -> str:
    total_ms = max(0, round(seconds * 1000))
    hours, remainder = divmod(total_ms, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    whole_seconds, milliseconds = divmod(remainder, 1000)
    return f"{hours:02}:{minutes:02}:{whole_seconds:02},{milliseconds:03}"


def format_srt(cues: list[Cue]) -> str:
    entries = []
    for index, cue in enumerate(cues, start=1):
        entries.append(
            f"{index}\n"
            f"{_format_srt_time(cue.start_s)} --> {_format_srt_time(cue.end_s)}\n"
            f"{chr(10).join(cue.text_lines)}"
        )
    return "\n\n".join(entries)


class CueScheduler:
    def __init__(
        self,
        min_display=MIN_DISPLAY_S,
        max_display=MAX_DISPLAY_S,
        cps=READING_CPS,
    ):
        if min_display <= 0 or max_display < min_display or cps <= 0:
            raise ValueError("display limits and reading speed must be positive and ordered")
        self._pending = deque()
        self._current = None
        self._current_started_at = 0.0
        self._current_duration_s = 0.0
        self.min_display = float(min_display)
        self.max_display = float(max_display)
        self.cps = float(cps)

    def push(self, cues: list[Cue], now: float) -> None:
        for cue in cues:
            self._pending.append(
                _QueuedCue(
                    Cue(list(cue.text_lines), cue.start_s, cue.end_s, cue.chars),
                    float(now),
                )
            )
        self._merge_backlog()

    def backlog(self) -> int:
        return len(self._pending)

    def planned_display_s(self, cue: Cue, waiting_cues: int = 0) -> float:
        if waiting_cues > BACKLOG_SPEEDUP_AT:
            return self.min_display
        duration = cue.chars / self.cps
        return min(self.max_display, max(self.min_display, duration))

    def tick(self, now: float) -> list[tuple[str, Cue | None]]:
        now = float(now)
        if self._current is not None:
            visible_for = now - self._current_started_at
            if visible_for < self._current_duration_s:
                return []

            if self._pending and self._pending[0].pushed_at <= now:
                return [("show", self._show_next(now))]

            previous = self._current
            self._current = None
            return [("hide", previous.cue)]

        if self._pending and self._pending[0].pushed_at <= now:
            return [("show", self._show_next(now))]
        return []

    def _show_next(self, now: float) -> Cue:
        waiting_cues = len(self._pending)
        queued = self._pending.popleft()
        self._current = queued
        self._current_started_at = now
        self._current_duration_s = self.planned_display_s(
            queued.cue, waiting_cues=waiting_cues
        )
        return queued.cue

    def _merge_backlog(self) -> None:
        while len(self._pending) > BACKLOG_SPEEDUP_AT:
            merged = False
            for index in range(len(self._pending) - 1):
                first = self._pending[index]
                second = self._pending[index + 1]
                combined_text = " ".join(
                    (" ".join(first.cue.text_lines), " ".join(second.cue.text_lines))
                )
                if len(combined_text) > _MAX_CUE_CHARS:
                    continue
                combined_layout = split_text(combined_text)
                if len(combined_layout) != 1 or len(combined_layout[0]) > CUE_MAX_LINES:
                    continue

                lines = combined_layout[0]
                combined = Cue(
                    lines,
                    min(first.cue.start_s, second.cue.start_s),
                    max(first.cue.end_s, second.cue.end_s),
                    sum(len(line) for line in lines),
                )
                self._pending[index] = _QueuedCue(
                    combined, max(first.pushed_at, second.pushed_at)
                )
                del self._pending[index + 1]
                merged = True
                break
            if not merged:
                return
