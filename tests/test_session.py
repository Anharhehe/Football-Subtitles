import asyncio
import threading

import pytest

from fbsubs.server.fake import FakePipeline
from fbsubs.server.session import ActiveSessionError, ModelPool, SessionManager
from fbsubs.server.store import TranscriptStore


def _store(tmp_path):
    store = TranscriptStore(tmp_path / "session.sqlite")
    match_id = store.create_match({
        "home_team": "Liverpool",
        "away_team": "Real Madrid",
        "players": [],
    })
    return store, match_id


def test_model_pool_warms_and_reuses_models_by_key():
    calls = []

    class ASR:
        def warmup(self):
            calls.append("asr-warmup")

    class Translator:
        def load(self, lang):
            calls.append(("load", lang))

        def translate(self, text, lang, beam_size):
            calls.append(("translate", lang, beam_size))
            return text

    pool = ModelPool(
        asr_factory=lambda model, device, compute_type: (
            calls.append(("asr", model, device, compute_type)) or ASR()
        ),
        translator_factory=lambda device: (
            calls.append(("translator", device)) or Translator()
        ),
    )

    first = pool.get("small", "cpu", "es", "cpu")
    second = pool.get("small", "cpu", "es", "cpu")

    assert first is second
    assert calls.count("asr-warmup") == 1
    assert calls.count(("load", "es")) == 1
    assert calls.count(("translate", "es", 2)) == 1


def test_session_persists_transcript_and_emits_cue_lifecycle(tmp_path):
    store, match_id = _store(tmp_path)
    events = []

    async def sink(event):
        events.append(event)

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

    async def exercise():
        manager = SessionManager(store, sink, factory)
        session_id = await manager.start(
            match_id, "es", {"type": "file", "filename": "demo.mp4"}
        )
        session = manager._active
        await asyncio.wait_for(asyncio.to_thread(session.display_done.wait), timeout=5)
        assert manager.status()["status"] == "finished"
        assert len(store.get_subtitles(session_id)) == 1
        assert len(store.get_cues(session_id)) == 1
        await asyncio.to_thread(manager.writer.flush)
        assert store.get_cues(session_id)[0]["shown_at"] is not None
        await manager.close()

    asyncio.run(exercise())

    types = [event["type"] for event in events]
    assert types[0:2] == ["status", "status"]
    assert "transcript" in types
    assert "cue_show" in types
    assert "cue_hide" in types
    assert types[-1] == "stats"
    assert types.index("cue_show") < types.index("cue_hide") < len(types) - 1


def test_session_rejects_a_second_worker_and_stops_cleanly(tmp_path):
    store, match_id = _store(tmp_path)

    class BlockingPipeline:
        def run(self, on_result, should_stop):
            while not should_stop():
                threading.Event().wait(0.01)

        def close(self):
            return None

    async def exercise():
        manager = SessionManager(
            store,
            pipeline_factory=lambda lang, source, options: BlockingPipeline(),
        )
        await manager.start(match_id, "es", {"type": "live"})
        with pytest.raises(ActiveSessionError):
            await manager.start(match_id, "es", {"type": "live"})
        result = await manager.stop()
        assert result["status"] == "stopped"
        await manager.close()

    asyncio.run(exercise())


def test_session_warns_when_most_chunks_are_silence(tmp_path):
    store, match_id = _store(tmp_path)
    events = []

    async def sink(event):
        events.append(event)

    def factory(lang, source, options):
        return FakePipeline(
            [
                {
                    "start_s": index,
                    "end_s": index + 1,
                    "original": "",
                    "english": "",
                    "skipped_reason": "silence",
                }
                for index in range(10)
            ],
            lang=lang,
            realtime=False,
        )

    async def exercise():
        manager = SessionManager(store, sink, factory)
        await manager.start(match_id, "es", {"type": "file"})
        session = manager._active
        await asyncio.wait_for(asyncio.to_thread(session.display_done.wait), timeout=2)
        assert manager.status()["stats"]["skipped"] == 10
        await manager.close()

    asyncio.run(exercise())
    warnings = [event for event in events if event["type"] == "warning"]
    assert len(warnings) == 1
    assert warnings[0]["message"].startswith("WARNING: most chunks are silent")


def test_default_session_prepares_and_uses_real_pipeline(tmp_path, monkeypatch):
    store = TranscriptStore(tmp_path / "real-session.sqlite")
    match_id = store.create_match({
        "home_team": "Liverpool",
        "away_team": "Real Madrid",
        "players": [{
            "name": "Mohamed Salah",
            "team": "Liverpool",
            "number": 11,
            "position": "FW",
            "aliases": [],
        }],
    })
    media_path = tmp_path / "clip.mp4"
    media_path.write_bytes(b"placeholder")
    asr = object()
    translator = object()
    calls = {}

    class Pool:
        def get(self, model, device, lang, mt_device, compute_type):
            calls["model_key"] = (model, device, lang, mt_device, compute_type)
            return asr, translator

    def fake_run_pipeline(source_obj, lang, **kwargs):
        from fbsubs.sources import FileSource

        assert isinstance(source_obj, FileSource)
        calls["source_obj"] = source_obj
        calls["lang"] = lang
        calls.update(kwargs)
        return []

    monkeypatch.setattr("fbsubs.sources.FileSource.prepare", lambda _source: None)
    monkeypatch.setattr("fbsubs.pipeline.run_pipeline", fake_run_pipeline)

    async def exercise():
        manager = SessionManager(store)
        manager.model_pool = Pool()
        await manager.start(
            match_id,
            "es",
            {"type": "file", "path": str(media_path), "filename": "clip.mp4"},
            {
                "model": "tiny",
                "chunk_seconds": 2,
                "use_prompt": True,
                "device": "cpu",
                "mt_device": "cpu",
                "compute_type": "float32",
            },
        )
        session = manager._active
        await asyncio.wait_for(asyncio.to_thread(session.done_event.wait), timeout=2)
        assert session.status == "finished"
        await manager.close()

    asyncio.run(exercise())

    assert calls["model_key"] == ("tiny", "cpu", "es", "cpu", "float32")
    assert calls["lang"] == "es"
    assert calls["asr"] is asr
    assert calls["translator"] is translator
    assert calls["device"] == "cpu"
    assert calls["mt_device"] == "cpu"
    assert calls["compute_type"] == "float32"
    assert calls["ctx"].setup.home_team == "Liverpool"
    assert calls["ctx"].corrector is not None
    assert calls["source_obj"]._stop_requested.is_set()
    store.close()
