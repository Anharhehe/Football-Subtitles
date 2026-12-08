from fastapi.testclient import TestClient

from fbsubs.server.app import create_app
from fbsubs.server.fake import FakePipeline
from fbsubs.server.store import TranscriptStore


def test_websocket_receives_status_transcript_cue_and_stats_events(tmp_path):
    store = TranscriptStore(tmp_path / "ws.sqlite")

    def factory(lang, source, options):
        return FakePipeline(
            [{
                "start_s": 0,
                "end_s": 2,
                "original": "Gol de Salah",
                "english": "Salah scores a goal",
            }],
            lang=lang,
            realtime=False,
        )

    app = create_app(
        store=store,
        upload_dir=tmp_path / "uploads",
        pipeline_factory=factory,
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
        with client.websocket_connect("/ws") as websocket:
            initial = websocket.receive_json()
            assert initial == {"type": "status", "status": "idle"}
            started = client.post(
                "/api/session/start",
                json={
                    "match_id": match_id,
                    "lang": "es",
                    "source": {"type": "file", "upload_id": uploaded["upload_id"]},
                },
            )
            assert started.status_code == 200

            events = []
            while not any(event["type"] == "stats" for event in events):
                events.append(websocket.receive_json())

    statuses = [
        event["status"] for event in events if event["type"] == "status"
    ]
    assert statuses[:2] == ["loading", "running"]
    types = [event["type"] for event in events]
    assert "transcript" in types
    assert "cue_show" in types
    assert "cue_hide" in types
    assert types.index("cue_show") < types.index("cue_hide") < types.index("stats")
    stats = next(event for event in events if event["type"] == "stats")
    assert stats["chunks"] == 1
    assert stats["skipped"] == 0


def test_live_silence_warning_recommends_loopback_input(tmp_path):
    store = TranscriptStore(tmp_path / "live-silence.sqlite")
    empty_script = [
        {"start_s": index, "end_s": index + 1}
        for index in range(10)
    ]
    app = create_app(
        store=store,
        upload_dir=tmp_path / "uploads",
        pipeline_factory=lambda lang, source, options: FakePipeline(
            empty_script,
            lang=lang,
            realtime=False,
        ),
    )
    match_id = store.create_match({
        "home_team": "Real Madrid",
        "away_team": "Barcelona",
        "players": [],
    })

    with TestClient(app) as client:
        with client.websocket_connect("/ws") as websocket:
            assert websocket.receive_json() == {"type": "status", "status": "idle"}
            started = client.post(
                "/api/session/start",
                json={
                    "match_id": match_id,
                    "lang": "ar",
                    "source": {"type": "live", "device_index": 1},
                },
            )
            assert started.status_code == 200

            events = []
            while not any(event["type"] == "warning" for event in events):
                events.append(websocket.receive_json())

    warning = next(event["message"] for event in events if event["type"] == "warning")
    assert "Stereo Mix/loopback" in warning
    assert "Disable VAD" in warning
    assert "--normalize" not in warning
