import json

from fbsubs.eval.qa import evaluate_qa


class FakeLLM:
    available = True

    def __init__(self, response):
        self.response = response
        self.calls = 0

    def complete(self, system, user, timeout):
        self.calls += 1
        return self.response


def test_qa_hides_future_subtitles_for_before_event_question():
    llm = FakeLLM(json.dumps({"found": True, "answer": "Messi", "citations": [1]}))
    cases = [{
        "question": "Who scored the goal?",
        "ask_at_s": 9,
        "expected_found": False,
    }]
    transcript = [
        {
            "lang": "es",
            "start_s": 10,
            "end_s": 12,
            "original_text": "Messi anota un gol",
            "corrected_text": "Messi anota un gol",
            "english_text": "Messi scores a goal",
        }
    ]

    report = evaluate_qa(cases, transcript, llm=llm)

    assert report["cases"][0]["available_subtitles"] == 0
    assert report["cases"][0]["configured_llm"]["found"] is False
    assert "hasn't been said yet" in report["cases"][0]["configured_llm"]["answer"]
    assert report["cases"][0]["extractive"]["found"] is False
    assert llm.calls == 0
    assert report["metrics"]["configured_llm"]["found_accuracy"] == 1


def test_qa_rejects_invalid_llm_citation_and_checks_only_cutoff_lines():
    llm = FakeLLM(json.dumps({"found": True, "answer": "Messi", "citations": [999]}))
    cases = [{
        "question": "What did Messi score?",
        "ask_at_s": 15,
        "expected_found": True,
        "expected_answer": "Messi",
        "lang": "es",
    }]
    transcript = [
        {
            "lang": "es",
            "start_s": 10,
            "end_s": 12,
            "original_text": "Messi anotó un gol",
            "corrected_text": "Messi anotó un gol",
            "english_text": "Messi scored a goal",
        },
        {
            "lang": "es",
            "start_s": 16,
            "end_s": 17,
            "original_text": "A later event",
            "corrected_text": "A later event",
            "english_text": "A later event",
        },
    ]

    report = evaluate_qa(cases, transcript, llm=llm)

    case = report["cases"][0]
    assert case["available_subtitles"] == 1
    assert llm.calls == 1
    assert case["configured_llm"]["found"] is False
    assert case["configured_llm"]["citations"] == []
    assert case["configured_llm"]["missed"] is True
    assert case["extractive"]["found"] is True
    assert case["extractive"]["answer_correct"] is True
    assert case["extractive"]["citation_valid"] is True
    assert case["extractive"]["citation_time_valid"] is True
    assert report["metrics"]["extractive"]["mode_shares"] == {"extractive": 1.0}
