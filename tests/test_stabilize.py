import random
import re
from types import SimpleNamespace

import pytest

from fbsubs.server.stabilize import Cue, CueScheduler, format_srt, make_cues, split_text
from fbsubs.config import MIN_DISPLAY_S


def test_split_text_cleans_and_layouts_subtitle_text():
    cues = split_text("-  An amazing goal!!!  The keeper reacts???")

    assert cues == [["An amazing goal! The keeper reacts?"]]
    assert split_text("!!! ---") == []


def test_split_text_caps_lines_and_hard_splits_long_words():
    long_word = "x" * 100
    cues = split_text(long_word)

    assert all(len(cue) <= 2 for cue in cues)
    assert all(len(line) <= 42 for cue in cues for line in cue)
    assert "".join(line for cue in cues for line in cue) == long_word


def test_split_text_respects_limits_for_random_and_edge_case_inputs():
    random_source = random.Random(42)
    words = ["goal", "keeper", "Vinícius", "!!!", "?", "x" * 100, "and"]
    inputs = [
        "",
        "!!!???---",
        "x" * 500,
        "A comma, and then a very long clause " * 8,
    ]
    inputs.extend(
        " ".join(random_source.choice(words) for _ in range(random_source.randint(1, 80)))
        for _ in range(500)
    )

    for text in inputs:
        for cue in split_text(text):
            assert 1 <= len(cue) <= 2
            assert all(len(line) <= 42 for line in cue)
            assert sum(map(len, cue)) <= 84


def test_make_cues_allocates_chunk_time_and_srt_is_valid():
    result = SimpleNamespace(
        english_text="The striker scores. " + ("Another brilliant finish " * 4),
        start_s=12.0,
        end_s=16.0,
    )
    cues = make_cues(result)

    assert len(cues) > 1
    assert cues[0].start_s == 12.0
    assert cues[-1].end_s == 16.0
    assert all(left.end_s <= right.start_s for left, right in zip(cues, cues[1:]))

    srt = format_srt(cues)
    assert "1\n00:00:12," in srt
    assert " --> " in srt
    assert srt.count("\n\n") == len(cues) - 1
    timecodes = re.findall(
        r"(\d\d:\d\d:\d\d,\d{3}) --> (\d\d:\d\d:\d\d,\d{3})", srt
    )
    to_milliseconds = lambda value: (
        (int(value[:2]) * 3600 + int(value[3:5]) * 60 + int(value[6:8])) * 1000
        + int(value[9:])
    )
    intervals = [(to_milliseconds(start), to_milliseconds(end)) for start, end in timecodes]
    assert len(intervals) == len(cues)
    assert all(start < end for start, end in intervals)
    assert all(left[0] < right[0] for left, right in zip(intervals, intervals[1:]))


def test_scheduler_never_shows_early_and_replaces_without_hide_flash():
    scheduler = CueScheduler()
    cues = [
        Cue(["First cue"], 0.0, 1.0, 10),
        Cue(["Second cue"], 1.0, 2.0, 11),
    ]
    scheduler.push(cues, now=5.0)

    assert scheduler.tick(4.0) == []
    first_show = scheduler.tick(5.0)
    assert first_show == [("show", cues[0])]
    with pytest.raises(TypeError, match="immutable"):
        first_show[0][1].text_lines.append("changed")
    assert scheduler.tick(6.49) == []
    assert scheduler.tick(6.5) == [("show", cues[1])]
    assert scheduler.tick(8.0) == [("hide", cues[1])]


def test_scheduler_preserves_every_cue_under_backlog():
    scheduler = CueScheduler()
    source = [Cue([f"event{i}"], i, i + 1, 7) for i in range(20)]
    scheduler.push(source, now=0.0)

    shown_text = []
    now = 0.0
    while True:
        events = scheduler.tick(now)
        shown_text.extend(
            " ".join(event[1].text_lines)
            for event in events
            if event[0] == "show"
        )
        if not scheduler.backlog() and not events and scheduler._current is None:
            break
        now += 10.0

    combined = " ".join(shown_text)
    assert all(f"event{index}" in combined for index in range(20))
    positions = [combined.index(f"event{index}") for index in range(20)]
    assert positions == sorted(positions)


def test_scheduler_speeds_up_waiting_cues_and_keeps_back_to_back_visibility():
    scheduler = CueScheduler()
    long_cue = Cue(["x" * 42, "y" * 42], 0.0, 1.0, 84)
    scheduler.push([long_cue] * 4, now=0.0)

    assert scheduler.backlog() == 4
    scheduler.tick(0.0)
    assert scheduler._current_duration_s == MIN_DISPLAY_S
