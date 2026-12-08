import json
import re
from types import SimpleNamespace

import pytest

from fbsubs.server.llm import LLMUnavailable
from fbsubs.server.rag import answer_question
from fbsubs.server.store import TranscriptStore


class FakeLLM:
    def __init__(self, responses):
        self.responses = list(responses) if isinstance(responses, list) else [responses]
        self.calls = []

    def complete(self, system, user, timeout):
        self.calls.append({"system": system, "user": user, "timeout": timeout})
        response = self.responses.pop(0)
        if isinstance(response, BaseException):
            raise response
        if callable(response):
            return response(system, user, timeout)
        return response


@pytest.fixture
def match_session(tmp_path):
    store = TranscriptStore(tmp_path / "rag.sqlite")
    match_id = store.create_match({
        "home_team": "Liverpool",
        "away_team": "Real Madrid",
        "referee": "Michael Oliver",
        "players": [
            {"name": "Mohamed Salah", "team": "Liverpool", "number": 11, "position": "RW"},
            {"name": "Vinicius Junior", "team": "Real Madrid", "number": 7, "position": "LW"},
        ],
    })
    session_id = store.create_session(match_id, "es", "file", "match.mp4")
    yield store, match_id, session_id
    store.close()


def _add_line(store, session_id, start_s, original, english):
    return store.add_subtitle(
        session_id,
        SimpleNamespace(
            chunk_index=int(start_s // 5),
            lang="es",
            start_s=float(start_s),
            end_s=float(start_s + 5),
            wall_time=None,
            original_text=original,
            corrected_text=original,
            english_text=english,
        ),
    )


def _answer(found, answer, citations):
    return json.dumps({
        "found": found,
        "answer": answer,
        "citations": citations,
    })


def test_unmentioned_goal_is_stopped_by_gate_without_llm(match_session):
    store, _, session_id = match_session
    llm = FakeLLM(_answer(True, "A goal was scored.", [1]))

    result = answer_question(store, llm, session_id, "Who scored first?")

    assert result.found is False
    assert result.mode == "gate"
    assert result.citations == []
    assert llm.calls == []


def test_goal_answer_citation_and_timestamp_are_validated(match_session):
    store, _, session_id = match_session
    subtitle_id = _add_line(store, session_id, 12, "gol de Salah", "Salah scores!")
    llm = FakeLLM(_answer(True, "Salah scored at 00:12.", [subtitle_id]))

    result = answer_question(store, llm, session_id, "Who scored first?")

    assert result.found is True
    assert result.mode == "llm"
    assert result.citations[0]["id"] == subtitle_id
    assert "00:12" in result.answer
    assert "Always write the answer in English" in llm.calls[0]["system"]
    assert f"[#{subtitle_id} | 00:12-00:17]" in llm.calls[0]["user"]


def test_first_and_last_goal_questions_select_correct_lines(match_session):
    store, _, session_id = match_session
    first_id = _add_line(store, session_id, 20, "gol de Salah", "Salah scores the opening goal!")
    last_id = _add_line(store, session_id, 90, "gol de Benzema", "Benzema scores!")

    def answer_from_context(system, user, timeout):
        rows = re.findall(r"\[#(\d+) \| \d\d:\d\d-\d\d:\d\d\] EN: ([^\n|]+)", user)
        is_last = "last" in user.split("MATCH FACTS:")[0].lower()
        selected_id, selected_text = rows[-1] if is_last else rows[0]
        return _answer(True, f"{selected_text.strip()} at the cited time.", [int(selected_id)])

    first_llm = FakeLLM(answer_from_context)
    first = answer_question(store, first_llm, session_id, "Who scored first?")
    last_llm = FakeLLM(answer_from_context)
    last = answer_question(store, last_llm, session_id, "Who scored last?")

    assert first.citations[0]["id"] == first_id
    assert last.citations[0]["id"] == last_id


def test_last_tagged_lines_survive_the_context_limit(match_session):
    store, _, session_id = match_session
    latest_id = None
    for index in range(15):
        latest_id = _add_line(
            store,
            session_id,
            index * 5,
            f"gol de player{index}",
            f"Player{index} scores a goal!",
        )

    def cite_latest(system, user, timeout):
        rows = re.findall(r"\[#(\d+) \| \d\d:\d\d-\d\d:\d\d\] EN: ([^\n|]+)", user)
        return _answer(True, "The latest goal is shown.", [int(rows[-1][0])])

    llm = FakeLLM(cite_latest)
    result = answer_question(store, llm, session_id, "Who scored last?")

    assert result.found
    assert result.citations[0]["id"] == latest_id


def test_absent_red_card_is_not_guessed(match_session):
    store, _, session_id = match_session
    llm = FakeLLM(_answer(True, "There was a red card.", [1]))

    result = answer_question(store, llm, session_id, "Was there a red card?")

    assert not result.found
    assert result.mode == "gate"
    assert llm.calls == []


def test_invalid_llm_citation_is_rejected(match_session):
    store, _, session_id = match_session
    _add_line(store, session_id, 5, "gol de Salah", "Salah scored!")
    llm = FakeLLM(_answer(True, "Salah scored.", [9999]))

    result = answer_question(store, llm, session_id, "Who scored?")

    assert not result.found
    assert result.mode == "llm"
    assert result.citations == []
    assert "hasn't been said yet" in result.answer


def test_malformed_json_retries_once_then_uses_extractive_mode(match_session):
    store, _, session_id = match_session
    subtitle_id = _add_line(store, session_id, 30, "gol de Salah", "Salah scores!")
    llm = FakeLLM(["not json", "still not json"])

    result = answer_question(store, llm, session_id, "Who scored?")

    assert result.found
    assert result.mode == "extractive"
    assert len(llm.calls) == 2
    assert result.citations[0]["id"] == subtitle_id
    assert "Closest lines I found:" in result.answer
    assert "[00:30]" in result.answer


def test_llm_timeout_uses_extractive_mode(match_session):
    store, _, session_id = match_session
    subtitle_id = _add_line(store, session_id, 30, "gol de Salah", "Salah scores!")
    llm = FakeLLM(LLMUnavailable("simulated timeout"))

    result = answer_question(store, llm, session_id, "Who scored?")

    assert result.found
    assert result.mode == "extractive"
    assert result.citations[0]["id"] == subtitle_id


def test_groq_failure_uses_extractive_mode(match_session):
    store, _, session_id = match_session
    subtitle_id = _add_line(store, session_id, 30, "gol de Salah", "Salah scores!")
    llm = FakeLLM(LLMUnavailable("Groq request failed."))

    result = answer_question(store, llm, session_id, "Who scored?")

    assert result.found
    assert result.mode == "extractive"
    assert result.citations[0]["id"] == subtitle_id


def test_lineup_question_can_cite_match_facts(match_session):
    store, match_id, session_id = match_session
    player_fact = store.search_facts(match_id, '"number 7"')[0]
    llm = FakeLLM(_answer(
        True,
        "Vinicius Junior plays number 7 for Real Madrid.",
        [f"F{player_fact['id']}"],
    ))

    result = answer_question(store, llm, session_id, "Who plays number 7?")

    assert result.found
    assert result.mode == "llm"
    assert result.citations[0]["id"] == f"F{player_fact['id']}"
    assert "Player: Vinicius Junior, number 7" in llm.calls[0]["user"]
    assert "Home team: Liverpool." in llm.calls[0]["user"]
    assert "Away team: Real Madrid." in llm.calls[0]["user"]
    assert "Referee: Michael Oliver." in llm.calls[0]["user"]


def test_not_found_message_uses_live_and_finished_coverage(match_session):
    store, _, session_id = match_session
    _add_line(store, session_id, 60, "el equipo mantiene la posesión", "The team keeps possession.")

    live = answer_question(store, FakeLLM([]), session_id, "Was there a red card?")
    assert live.mode == "gate"
    assert "That hasn't been said yet." in live.answer
    assert "01:05" in live.answer

    store.end_session(session_id, "finished", {})
    finished = answer_question(store, FakeLLM([]), session_id, "Was there a red card?")
    assert "That wasn't mentioned in this transcript" in finished.answer
    assert "01:05" in finished.answer


def test_goal_kick_alone_does_not_pass_goal_gate(match_session):
    store, _, session_id = match_session
    _add_line(
        store,
        session_id,
        15,
        "saque de meta",
        "Goal kick, taken by the goalkeeper.",
    )
    llm = FakeLLM(_answer(True, "A goal was scored.", [1]))

    result = answer_question(store, llm, session_id, "Who scored first?")

    assert not result.found
    assert result.mode == "gate"
    assert llm.calls == []
