from concurrent.futures import ThreadPoolExecutor
import json
import threading
import time

from fastapi.testclient import TestClient

from fbsubs.server.app import create_app
from fbsubs.server.fake import FakePipeline
from fbsubs.server.store import TranscriptStore


class BlockingLLM:
    provider = "test-slow"
    available = True

    def __init__(self):
        self.calls = 0
        self._lock = threading.Lock()

    def complete(self, system, user, timeout=20):
        with self._lock:
            self.calls += 1
        time.sleep(5)
        return json.dumps({
            "found": False,
            "answer": "Not mentioned.",
            "citations": [],
        })


def test_slow_parallel_questions_do_not_delay_cue_scheduling(tmp_path):
    store = TranscriptStore(tmp_path / "isolation.sqlite")
    match_id = store.create_match({
        "home_team": "Liverpool",
        "away_team": "Real Madrid",
        "players": [{
            "name": "Mohamed Salah",
            "team": "Liverpool",
            "number": 7,
            "position": "FW",
            "aliases": [],
        }],
    })
    items = [
        {
            "start_s": start_s,
            "end_s": start_s + 2,
            "original": "Salah controls the ball.",
            "english": "Salah controls the ball.",
        }
        for start_s in (0, 2, 4)
    ]
    llm = BlockingLLM()

    def factory(lang, source, options):
        return FakePipeline(items, lang=lang, realtime=True)

    app = create_app(
        store=store,
        upload_dir=tmp_path / "uploads",
        pipeline_factory=factory,
        llm=llm,
    )
    with TestClient(app) as client:
        with ThreadPoolExecutor(max_workers=5) as executor:
            with client.websocket_connect("/ws") as websocket:
                assert websocket.receive_json()["type"] == "status"
                started_at = time.monotonic()
                started = client.post(
                    "/api/session/start",
                    json={
                        "match_id": match_id,
                        "lang": "es",
                        "source": {"type": "live"},
                    },
                )
                assert started.status_code == 200
                session_id = started.json()["session_id"]
                asks = [
                    executor.submit(
                        client.post,
                        "/api/ask",
                        json={
                            "session_id": session_id,
                            "question": "Who wears number 7?",
                        },
                    )
                    for _ in range(5)
                ]

                cue_delays_ms = []
                saw_final_stats = False
                while len(cue_delays_ms) < len(items) or not saw_final_stats:
                    event = websocket.receive_json()
                    if event["type"] == "cue_show":
                        actual_s = time.monotonic()
                        cue_delays_ms.append(
                            (actual_s - (started_at + event["stream_s"])) * 1000
                        )
                    if event["type"] == "stats":
                        session = app.state.session_manager._active
                        if session.done_event.is_set():
                            session.display_done.wait(timeout=1)
                            saw_final_stats = session.display_done.is_set()

            responses = [future.result(timeout=20) for future in asks]

    assert all(response.status_code == 200 for response in responses)
    assert llm.calls == 5
    assert len(cue_delays_ms) == len(items)
    assert max(cue_delays_ms) < 200
    store.close()
