import threading
import time

from fastapi.testclient import TestClient

from fbsubs.models import SubtitleResult
from fbsubs.server.app import create_app
from fbsubs.server.llm import NullClient
from fbsubs.server.stabilize import Cue
from fbsubs.server.store import TranscriptStore


def test_match_parse_save_and_get_roundtrip(tmp_path):
    app = create_app(
        db_path=tmp_path / "api.sqlite",
        upload_dir=tmp_path / "uploads",
    )
    text = "Home: Liverpool\n11 Mohamed Salah (FW)\nAway: Real Madrid\n9 Karim Benzema (FW)"
    with TestClient(app) as client:
        parsed_text = client.post("/api/match/parse", json={"text": text})
        parsed_file = client.post(
            "/api/match/parse",
            files={"file": ("lineup.txt", text.encode("utf-8"), "text/plain")},
        )
        assert parsed_text.status_code == 200
        assert parsed_file.status_code == 200
        assert parsed_text.json()["setup"]["players"] == parsed_file.json()["setup"]["players"]

        saved = client.post("/api/match", json={"setup": parsed_text.json()["setup"]})
        assert saved.status_code == 200
        match_id = saved.json()["match_id"]
        loaded = client.get(f"/api/match/{match_id}")
        assert loaded.status_code == 200
        assert loaded.json()["setup"]["away_team"] == "Real Madrid"


def test_upload_rejects_extension_and_serves_byte_ranges(tmp_path):
    app = create_app(
        db_path=tmp_path / "upload.sqlite",
        upload_dir=tmp_path / "uploads",
    )
    with TestClient(app) as client:
        rejected = client.post(
            "/api/upload",
            files={"file": ("lineup.txt", b"not media", "text/plain")},
        )
        assert rejected.status_code == 415

        uploaded = client.post(
            "/api/upload",
            files={"file": ("clip.mp4", b"0123456789", "video/mp4")},
        )
        assert uploaded.status_code == 200
        media_url = f"/api/media/{uploaded.json()['upload_id']}"
        partial = client.get(media_url, headers={"Range": "bytes=2-5"})
        assert partial.status_code == 206
        assert partial.content == b"2345"
        assert partial.headers["content-range"] == "bytes 2-5/10"


def test_session_api_start_conflict_stop_status_and_transcript(tmp_path):
    store = TranscriptStore(tmp_path / "session-api.sqlite")

    class BlockingPipeline:
        def run(self, on_result, should_stop):
            while not should_stop():
                threading.Event().wait(0.01)

        def close(self):
            return None

    app = create_app(
        store=store,
        upload_dir=tmp_path / "uploads",
        pipeline_factory=lambda lang, source, options: BlockingPipeline(),
    )
    match_id = store.create_match({
        "home_team": "Liverpool",
        "away_team": "Real Madrid",
        "players": [],
    })
    with TestClient(app) as client:
        uploaded = client.post(
            "/api/upload",
            files={"file": ("clip.mp4", b"media", "video/mp4")},
        ).json()
        payload = {
            "match_id": match_id,
            "lang": "es",
            "source": {"type": "file", "upload_id": uploaded["upload_id"]},
        }
        started = client.post("/api/session/start", json=payload)
        assert started.status_code == 200
        session_id = started.json()["session_id"]
        conflict = client.post("/api/session/start", json=payload)
        assert conflict.status_code == 409

        stopped = client.post("/api/session/stop")
        assert stopped.status_code == 200
        assert stopped.json()["status"] == "stopped"
        assert client.get("/api/session").json()["status"] == "stopped"
        assert client.get("/api/sessions").json()["sessions"][0]["id"] == session_id
        assert client.get(
            "/api/transcript", params={"session_id": session_id}
        ).json()["subtitles"] == []


def test_stop_api_returns_accepted_while_worker_is_still_stopping(tmp_path):
    store = TranscriptStore(tmp_path / "slow-stop.sqlite")
    match_id = store.create_match({
        "home_team": "Liverpool",
        "away_team": "Real Madrid",
        "players": [],
    })
    entered = threading.Event()
    release = threading.Event()

    class SlowPipeline:
        def run(self, on_result, should_stop):
            entered.set()
            release.wait()

        def close(self):
            return None

    app = create_app(
        store=store,
        upload_dir=tmp_path / "uploads",
        pipeline_factory=lambda lang, source, options: SlowPipeline(),
    )
    app.state.session_manager.join_timeout = 0.01
    with TestClient(app) as client:
        started = client.post(
            "/api/session/start",
            json={
                "match_id": match_id,
                "lang": "es",
                "source": {"type": "live", "device_index": 1},
            },
        )
        assert started.status_code == 200
        assert entered.wait(timeout=2)

        stopping = client.post("/api/session/stop")
        assert stopping.status_code == 202
        assert stopping.json()["status"] == "stopping"

        release.set()
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            if client.get("/api/session").json()["status"] == "stopped":
                break
            time.sleep(0.01)
        assert client.get("/api/session").json()["status"] == "stopped"


def test_api_config_and_invalid_session_inputs(tmp_path):
    app = create_app(
        db_path=tmp_path / "config.sqlite",
        upload_dir=tmp_path / "uploads",
    )
    with TestClient(app) as client:
        assert app.state.session_manager.demo is False
        config = client.get("/api/config")
        assert config.status_code == 200
        assert "es" in config.json()["languages"]
        assert config.json()["demo"] is False
        invalid = client.post(
            "/api/session/start",
            json={"match_id": "missing", "lang": "xx", "source": {"type": "file"}},
        )
        assert invalid.status_code == 400
        assert client.get(
            "/api/transcript", params={"session_id": "missing"}
        ).status_code == 404


def test_demo_mode_is_explicit(tmp_path):
    app = create_app(
        db_path=tmp_path / "demo.sqlite",
        upload_dir=tmp_path / "uploads",
        demo=True,
    )
    with TestClient(app) as client:
        assert app.state.session_manager.demo is True
        assert client.get("/api/config").json()["demo"] is True


def test_static_frontend_and_builtin_team_options(tmp_path):
    app = create_app(
        db_path=tmp_path / "static.sqlite",
        upload_dir=tmp_path / "uploads",
    )
    with TestClient(app) as client:
        page = client.get("/")
        javascript = client.get("/app.js")
        stylesheet = client.get("/style.css")
        teams = client.get("/api/teams")
        assert page.status_code == 200
        assert 'id="ask-form"' in page.text
        assert 'id="groq-llm-note"' in page.text
        assert 'id="answer-panel"' in page.text
        assert 'id="answer-box"' in page.text
        assert 'id="history-list"' in page.text
        assert 'id="popout-captions"' in page.text
        assert 'id="demo-mode-note"' in page.text
        assert page.headers["cache-control"] == "no-store"
        assert javascript.status_code == 200
        assert "connectWebSocket" in javascript.text
        assert javascript.headers["cache-control"] == "no-store"
        assert stylesheet.status_code == 200
        assert "prefers-reduced-motion" in stylesheet.text
        assert stylesheet.headers["cache-control"] == "no-store"
        assert teams.status_code == 200
        assert teams.json()["teams"]
        assert "https://" not in page.text


def test_transcript_exports_and_ask_api(tmp_path):
    store = TranscriptStore(tmp_path / "export.sqlite")
    match_id = store.create_match({
        "home_team": "Liverpool",
        "away_team": "Real Madrid",
        "players": [],
    })
    session_id = store.create_session(match_id, "es", "file", "clip.mp4")
    store.add_subtitle(
        session_id,
        SubtitleResult(
            chunk_index=0,
            lang="es",
            start_s=4,
            end_s=6,
            original_text="Salah marca un gol",
            corrected_text="Salah marca un gol",
            english_text="Salah scores a goal",
            asr_ms=1,
            correction_ms=0,
            translate_ms=1,
            processing_ms=2,
            delay_ms=2,
            audio_duration_s=2,
            rtf=0,
            skipped_reason="",
        ),
        [Cue(["Salah scores a goal"], 4, 6, 18)],
    )
    app = create_app(
        store=store,
        upload_dir=tmp_path / "uploads",
        llm=NullClient(),
    )

    with TestClient(app) as client:
        transcript = client.get(
            "/api/transcript", params={"session_id": session_id}
        )
        assert transcript.status_code == 200
        assert transcript.json()["subtitles"][0]["english_text"] == "Salah scores a goal"

        srt = client.get(
            "/api/export", params={"session_id": session_id, "format": "srt"}
        )
        text = client.get(
            "/api/export", params={"session_id": session_id, "format": "txt"}
        )
        json_export = client.get(
            "/api/export", params={"session_id": session_id, "format": "json"}
        )
        assert "00:00:04,000 --> 00:00:06,000" in srt.text
        assert "Salah scores a goal" in text.text
        assert json_export.json()[0]["english_text"] == "Salah scores a goal"
        invalid_format = client.get(
            "/api/export", params={"session_id": session_id, "format": "csv"}
        )
        assert invalid_format.status_code == 400

        answer = client.post(
            "/api/ask",
            json={"session_id": session_id, "question": "Who scored a goal?"},
        )
        assert answer.status_code == 200
        assert answer.json()["found"] is True
