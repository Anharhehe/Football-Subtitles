import asyncio
from dataclasses import dataclass, field
import logging
import os
import threading
import time

import psutil

from ..config import SUPPORTED_LANGS
from ..devices import print_runtime_devices, resolve_devices, validate_device_options
from ..models import SubtitleResult
from .fake import FakePipeline
from .stabilize import Cue, CueScheduler, make_cues
from .store import TranscriptStore, TranscriptWriter
from .tagger import tag_text


_LOGGER = logging.getLogger(__name__)
_ACTIVE_STATUSES = {"loading", "running", "stopping"}
_WARMUP_TEXT = {
    "ar": "مرحبا",
    "es": "hola",
    "fr": "bonjour",
    "de": "Hallo",
    "it": "ciao",
}


class ActiveSessionError(RuntimeError):
    pass


class ModelPool:
    """Cache warmed local ASR and translation models by model, device, and language."""

    def __init__(self, asr_factory=None, translator_factory=None):
        self._asr_factory = asr_factory or self._make_asr
        self._translator_factory = translator_factory or self._make_translator
        self._models = {}
        self._lock = threading.Lock()

    @staticmethod
    def _make_asr(model_size, device, compute_type):
        from ..asr import LocalASR

        return LocalASR(
            model_size=model_size, device=device, compute_type=compute_type
        )

    @staticmethod
    def _make_translator(device):
        from ..translate import MarianTranslator

        return MarianTranslator(device=device)

    def get(
        self,
        model_size: str,
        device: str,
        lang: str,
        mt_device: str | None = None,
        compute_type: str | None = None,
    ):
        if lang not in SUPPORTED_LANGS:
            raise ValueError(f"Unsupported language: {lang}")
        devices = resolve_devices(
            asr_device=device,
            mt_device=mt_device if mt_device is not None else device,
            compute_type=compute_type,
        )
        key = (
            model_size,
            devices.asr_device,
            devices.compute_type,
            devices.mt_device,
            lang,
        )
        with self._lock:
            print_runtime_devices(devices)
            if key not in self._models:
                asr = self._asr_factory(
                    model_size, devices.asr_device, devices.compute_type
                )
                asr.warmup()
                translator = self._translator_factory(devices.mt_device)
                translator.load(lang)
                translator.translate(_WARMUP_TEXT[lang], lang, beam_size=2)
                self._models[key] = (asr, translator)
            return self._models[key]


class _RealPipelineRunner:
    def __init__(self, lang, source, options, model_pool):
        self.lang = lang
        self.source = source
        self.options = options
        self.model_pool = model_pool
        self._closed = threading.Event()
        self._source_obj = None
        self._source_lock = threading.Lock()
        self._asr = None
        self._translator = None
        self._context = None
        self._should_stop = lambda: False

    def prepare(self, should_stop):
        from ..pipeline import build_context
        from ..sources import FileSource, LiveSource

        self._should_stop = should_stop
        if self._stopping():
            return

        model_size = str(self.options.get("model", "small"))
        device = str(self.options.get("device", "auto"))
        mt_device = str(self.options.get("mt_device", "auto"))
        compute_type = self.options.get("compute_type")
        self._asr, self._translator = self.model_pool.get(
            model_size, device, self.lang, mt_device, compute_type
        )
        if self._stopping():
            return

        chunk_seconds = float(self.options.get("chunk_seconds", 5.0))
        self._context = build_context(
            match_path=self.source.get("_match_setup"),
            glossary_extra=self.options.get("glossary_file"),
            use_prompt=bool(self.options.get("use_prompt", False)),
            correct=bool(self.options.get("correct", True)),
            debug_correct=bool(self.options.get("debug_correct", False)),
        )
        if self.source["type"] == "file":
            path = self.source.get("path")
            if not path:
                raise ValueError("file source path is required")
            source_obj = FileSource(
                path,
                chunk_seconds,
                realtime=True,
                max_seconds=self.options.get("max_seconds"),
                audio_track=int(self.options.get("audio_track", 0)),
                normalize=bool(self.options.get("normalize", False)),
                voice_filter=bool(self.options.get("voice_filter", False)),
                channel=str(self.options.get("channel", "mix")),
                should_stop=self._stopping,
            )
        else:
            source_obj = LiveSource(
                device_index=self.source.get("device_index"),
                chunk_seconds=chunk_seconds,
                duration_s=self.options.get("duration"),
                should_stop=self._stopping,
            )

        if isinstance(source_obj, FileSource):
            source_obj.prepare()
        if self._stopping():
            source_obj.close()
            return
        with self._source_lock:
            self._source_obj = source_obj

    def _stopping(self):
        return self._closed.is_set() or self._should_stop()

    def run(self, on_result, should_stop):
        from ..pipeline import run_pipeline

        if self._source_obj is None:
            self.prepare(should_stop)
        with self._source_lock:
            source_obj = self._source_obj
        if source_obj is None or self._stopping():
            return []

        model_size = str(self.options.get("model", "small"))
        device = str(self.options.get("device", "auto"))
        mt_device = str(self.options.get("mt_device", "auto"))
        compute_type = self.options.get("compute_type")
        chunk_seconds = float(self.options.get("chunk_seconds", 5.0))
        try:
            return run_pipeline(
                source_obj,
                self.lang,
                ctx=self._context,
                whisper_model=model_size,
                chunk_seconds=chunk_seconds,
                beam_asr=int(self.options.get("beam_asr", 1)),
                beam_mt=int(self.options.get("beam_mt", 2)),
                device=device,
                mt_device=mt_device,
                compute_type=compute_type,
                on_result=on_result,
                source=self.source["type"],
                no_vad=bool(self.options.get("no_vad", False)),
                vad_threshold=float(self.options.get("vad_threshold", 0.5)),
                should_stop=self._stopping,
                asr=self._asr,
                translator=self._translator,
            )
        finally:
            source_obj.close()
            with self._source_lock:
                if self._source_obj is source_obj:
                    self._source_obj = None

    def close(self):
        self._closed.set()
        with self._source_lock:
            source_obj = self._source_obj
        if source_obj is not None:
            source_obj.close()


@dataclass
class _Session:
    session_id: str
    match_id: str
    lang: str
    source: dict
    options: dict
    loop: asyncio.AbstractEventLoop
    scheduler: CueScheduler = field(default_factory=CueScheduler)
    stop_event: threading.Event = field(default_factory=threading.Event)
    done_event: threading.Event = field(default_factory=threading.Event)
    display_done: threading.Event = field(default_factory=threading.Event)
    stats_lock: threading.Lock = field(default_factory=threading.Lock)
    status: str = "loading"
    started_at: float = field(default_factory=time.monotonic)
    stats: dict = field(default_factory=lambda: {
        "chunks": 0,
        "skipped": 0,
        "last_delay_ms": 0.0,
        "last_true_delay_ms": 0.0,
    })
    pipeline: object = None
    thread: threading.Thread | None = None
    tick_task: asyncio.Task | None = None
    visible: bool = False
    cue_counter: int = 0
    current_cue_id: str | None = None
    warned_silence: bool = False


async def _discard_event(_event):
    return None


class SessionManager:
    """Owns the single active worker and keeps subtitle work off the API loop."""

    def __init__(
        self,
        store: TranscriptStore,
        event_sink=None,
        pipeline_factory=None,
        writer: TranscriptWriter | None = None,
        join_timeout: float = 5.0,
        demo: bool = False,
        demo_script=None,
        demo_realtime: bool = True,
    ):
        self.store = store
        self.event_sink = event_sink or _discard_event
        self.pipeline_factory = pipeline_factory or self._default_pipeline_factory
        self.writer = writer or TranscriptWriter(store)
        self.join_timeout = join_timeout
        self.model_pool = ModelPool()
        self.demo = demo
        self.demo_script = demo_script
        self.demo_realtime = demo_realtime
        self._lock = threading.RLock()
        self._active: _Session | None = None

    def _default_pipeline_factory(self, lang, source, options):
        if self.demo:
            return FakePipeline(
                options.get("demo_script", self.demo_script),
                lang=lang,
                realtime=bool(options.get("realtime", self.demo_realtime)),
                speed=float(options.get("speed", 1.0)),
            )
        return _RealPipelineRunner(lang, source, options, self.model_pool)

    async def _send(self, event: dict):
        try:
            await self.event_sink(event)
        except Exception:
            _LOGGER.exception("Could not send session event")

    def _schedule_send(self, session: _Session, event: dict):
        def dispatch():
            try:
                asyncio.create_task(self._send(event))
            except RuntimeError:
                _LOGGER.exception("Could not schedule session event")

        try:
            session.loop.call_soon_threadsafe(dispatch)
        except RuntimeError:
            _LOGGER.exception("Session event loop is closed")

    async def start(self, match_id: str, lang: str, source: dict, options=None) -> str:
        if lang not in SUPPORTED_LANGS:
            raise ValueError(f"Unsupported language: {lang}")
        if not isinstance(source, dict) or source.get("type") not in {"file", "live"}:
            raise ValueError("source type must be 'file' or 'live'")

        options = dict(options or {})
        options.setdefault("device", "auto")
        options.setdefault("mt_device", "auto")
        validate_device_options(
            options["device"], options["mt_device"], options.get("compute_type")
        )
        loop = asyncio.get_running_loop()
        with self._lock:
            if self._active is not None:
                if (
                    self._active.status in _ACTIVE_STATUSES
                    or not self._active.display_done.is_set()
                ):
                    raise ActiveSessionError("A session is already active")
            match = self.store.get_match(match_id)
            if match is None:
                raise KeyError(f"Unknown match: {match_id}")

            source_name = (
                source.get("filename")
                or source.get("upload_id")
                or source.get("device_index")
            )
            session_id = self.store.create_session(
                match_id,
                lang,
                source["type"],
                str(source_name) if source_name is not None else None,
                options,
            )
            session = _Session(
                session_id=session_id,
                match_id=match_id,
                lang=lang,
                source={**source, "_match_setup": match["setup"]},
                options=options,
                loop=loop,
            )
            self._active = session
            session.tick_task = asyncio.create_task(self._tick_loop(session))
            session.thread = threading.Thread(
                target=self._run_session,
                args=(session,),
                name=f"fbsubs-session-{session_id[:8]}",
                daemon=True,
            )

        await self._send({
            "type": "status",
            "status": "loading",
            "session_id": session_id,
        })
        session.thread.start()
        return session_id

    def _on_result(self, session: _Session, result: SubtitleResult):
        try:
            has_text = any((
                result.original_text,
                result.corrected_text,
                result.english_text,
            ))
            with session.stats_lock:
                session.stats["chunks"] += 1
                session.stats["last_delay_ms"] = result.delay_ms
                session.stats["last_true_delay_ms"] = result.true_delay_ms
                if result.skipped_reason == "silence" or not has_text:
                    session.stats["skipped"] += 1
                total = session.stats["chunks"]
                skipped = session.stats["skipped"]
                should_warn = (
                    total >= 10
                    and skipped > total / 2
                    and not session.warned_silence
                )
                if should_warn:
                    session.warned_silence = True

            if should_warn:
                if session.source.get("type") == "live":
                    warning = (
                        "WARNING: most live audio chunks contain no speech. Check that the selected "
                        "input is receiving audio. For PC playback choose Stereo Mix/loopback; if "
                        "audio is reaching the input, try Disable VAD."
                    )
                else:
                    warning = (
                        "WARNING: most chunks are silent; try --no-vad, --normalize, "
                        "--voice-filter, --audio-track or --channel"
                    )
                self._schedule_send(session, {
                    "type": "warning",
                    "message": warning,
                })
            if not has_text:
                return

            cues = make_cues(result)

            def on_written(subtitle_id):
                tags = tag_text(
                    result.english_text,
                    result.corrected_text or result.original_text,
                    result.lang,
                    self.store.glossary,
                )
                self._schedule_send(session, {
                    "type": "transcript",
                    "subtitle_id": subtitle_id,
                    "start_s": result.start_s,
                    "end_s": result.end_s,
                    "english": result.english_text,
                    "original": result.original_text,
                    "tags": tags,
                })

            self.writer.submit(
                session.session_id,
                result,
                cues,
                on_written=on_written,
            )
            if cues:
                session.loop.call_soon_threadsafe(
                    self._push_cues, session, cues
                )
        except Exception as error:
            _LOGGER.exception("Could not process pipeline result")
            session.stop_event.set()
            self._schedule_send(session, {
                "type": "error",
                "message": str(error),
            })

    @staticmethod
    def _push_cues(session: _Session, cues: list[Cue]):
        session.scheduler.push(cues, now=time.monotonic())

    def _run_session(self, session: _Session):
        status = "finished"
        error_message = None
        try:
            session.pipeline = self.pipeline_factory(
                session.lang, session.source, session.options
            )
            prepare = getattr(session.pipeline, "prepare", None)
            if prepare is not None:
                prepare(should_stop=session.stop_event.is_set)
            if session.stop_event.is_set():
                status = "stopped"
            else:
                session.status = "running"
                self._schedule_send(session, {
                    "type": "status",
                    "status": "running",
                    "session_id": session.session_id,
                })
                session.pipeline.run(
                    on_result=lambda result: self._on_result(session, result),
                    should_stop=session.stop_event.is_set,
                )
                if session.stop_event.is_set():
                    status = "stopped"
        except Exception as error:
            status = "error"
            error_message = str(error)
            _LOGGER.exception("Session worker failed")
        finally:
            try:
                self.writer.flush()
            except Exception as error:
                status = "error"
                error_message = str(error)
                _LOGGER.exception("Transcript writer failed while finishing session")

            try:
                stats = self._stats(session)
                self.store.end_session(session.session_id, status, stats)
            except Exception as error:
                status = "error"
                error_message = str(error)
                _LOGGER.exception("Could not persist session completion")

            session.status = status
            session.done_event.set()
            if error_message:
                self._schedule_send(session, {
                    "type": "error",
                    "message": error_message,
                })
            self._schedule_send(session, {
                "type": "status",
                "status": status,
                "session_id": session.session_id,
            })

    @staticmethod
    def _rss_mb() -> float:
        return psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)

    def _stats(self, session: _Session) -> dict:
        with session.stats_lock:
            stats = dict(session.stats)
        stats.update({
            "rss_mb": self._rss_mb(),
            "backlog_cues": session.scheduler.backlog(),
            "elapsed_s": max(0.0, time.monotonic() - session.started_at),
        })
        return stats

    async def _tick_loop(self, session: _Session):
        last_stats = time.monotonic()
        try:
            while True:
                now = time.monotonic()
                for event, cue in session.scheduler.tick(now):
                    if event == "show":
                        session.cue_counter += 1
                        session.current_cue_id = str(session.cue_counter)
                        session.visible = True
                        self.writer.mark_cues_shown(
                            session.session_id,
                            cue.start_s,
                            cue.end_s,
                        )
                        await self._send({
                            "type": "cue_show",
                            "cue_id": session.current_cue_id,
                            "lines": cue.text_lines,
                            "stream_s": cue.start_s,
                        })
                    else:
                        cue_id = session.current_cue_id
                        session.current_cue_id = None
                        session.visible = False
                        await self._send({
                            "type": "cue_hide",
                            "cue_id": cue_id,
                        })

                if now - last_stats >= 5.0:
                    await self._send({"type": "stats", **self._stats(session)})
                    last_stats = now

                if (
                    session.done_event.is_set()
                    and session.scheduler.backlog() == 0
                    and not session.visible
                ):
                    await self._send({"type": "stats", **self._stats(session)})
                    return
                await asyncio.sleep(0.05)
        finally:
            session.display_done.set()

    def status(self) -> dict:
        with self._lock:
            session = self._active
        if session is None:
            return {"status": "idle"}
        return {
            "session_id": session.session_id,
            "match_id": session.match_id,
            "lang": session.lang,
            "status": session.status,
            "stats": self._stats(session),
        }

    async def stop(self) -> dict:
        with self._lock:
            session = self._active
        if session is None or session.status not in _ACTIVE_STATUSES:
            return self.status()

        session.stop_event.set()
        session.status = "stopping"
        await self._send({
            "type": "status",
            "status": "stopping",
            "session_id": session.session_id,
        })
        close = getattr(session.pipeline, "close", None)
        if close is not None:
            try:
                close()
            except Exception as error:
                _LOGGER.exception("Could not close session source")
                self._schedule_send(session, {"type": "error", "message": str(error)})

        if session.thread is not None:
            await asyncio.to_thread(session.thread.join, self.join_timeout)
            if session.thread.is_alive():
                raise TimeoutError("Session worker did not stop before timeout")
        return self.status()

    async def close(self):
        await self.stop()
        if self._active is not None and self._active.tick_task is not None:
            await self._active.tick_task
        await asyncio.to_thread(self.writer.close)
