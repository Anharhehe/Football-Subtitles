import asyncio
from contextlib import asynccontextmanager
from concurrent.futures import ThreadPoolExecutor
import json
import logging
import mimetypes
import os
from pathlib import Path
import re
import uuid

from fastapi import FastAPI, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from dotenv import load_dotenv

from ..config import DB_PATH, SUPPORTED_LANGS, UPLOAD_DIR
from ..match_setup import builtin_team_names, get_builtin_team, parse_lineup_text
from ..sources import list_input_devices
from .export import render_export
from .llm import get_llm
from .rag import answer_question
from .session import ActiveSessionError, SessionManager
from .store import TranscriptStore


_LOGGER = logging.getLogger(__name__)
_MEDIA_EXTENSIONS = {
    ".aac", ".flac", ".m4a", ".mkv", ".mov", ".mp3", ".mp4", ".ogg", ".wav", ".webm"
}
_SAFE_STEM = re.compile(r"[^A-Za-z0-9._-]+")


class WebSocketHub:
    def __init__(self):
        self._clients = set()

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self._clients.add(websocket)

    def disconnect(self, websocket: WebSocket):
        self._clients.discard(websocket)

    async def broadcast(self, event: dict):
        clients = tuple(self._clients)
        if not clients:
            return
        results = await asyncio.gather(
            *(client.send_json(event) for client in clients),
            return_exceptions=True,
        )
        for client, result in zip(clients, results):
            if isinstance(result, Exception):
                self.disconnect(client)
                _LOGGER.warning("Removing disconnected WebSocket client: %s", result)


def _match_payload_from_json(payload: dict):
    if not isinstance(payload, dict):
        raise ValueError("request body must be an object")
    text = payload.get("text")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("text is required")
    home = payload.get("home")
    away = payload.get("away")
    for key, label in (("builtin_home", "home"), ("builtin_away", "away")):
        builtin_name = payload.get(key)
        if builtin_name:
            builtin = get_builtin_team(str(builtin_name))
            if builtin is None:
                raise ValueError(f"Unknown built-in {label} team: {builtin_name}")
            if label == "home":
                home = builtin["name"]
            else:
                away = builtin["name"]
    return parse_lineup_text(text, home=home, away=away)


async def _parse_match_request(request: Request):
    content_type = request.headers.get("content-type", "").lower()
    try:
        if "application/json" in content_type:
            return _match_payload_from_json(await request.json())
        form = await request.form()
        text = form.get("text")
        upload = form.get("file")
        if upload is not None and getattr(upload, "filename", None):
            raw = await upload.read()
            text = raw.decode("utf-8-sig")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("text or a lineup file is required")
        home, away = form.get("home"), form.get("away")
        for key, label in (("builtin_home", "home"), ("builtin_away", "away")):
            builtin_name = form.get(key)
            if builtin_name:
                builtin = get_builtin_team(str(builtin_name))
                if builtin is None:
                    raise ValueError(f"Unknown built-in {label} team: {builtin_name}")
                if label == "home":
                    home = builtin["name"]
                else:
                    away = builtin["name"]
        return parse_lineup_text(text, home=home, away=away)
    except (UnicodeDecodeError, ValueError, TypeError) as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


def _safe_filename(filename: str):
    leaf = Path(filename).name
    suffix = Path(leaf).suffix.lower()
    if suffix not in _MEDIA_EXTENSIONS:
        raise HTTPException(status_code=415, detail="Unsupported media file extension")
    stem = _SAFE_STEM.sub("_", Path(leaf).stem).strip("._-")
    if not stem:
        stem = "upload"
    return f"{stem}{suffix}", suffix


def _iter_file_range(path: Path, start: int, length: int, chunk_size: int = 1024 * 1024):
    remaining = length
    with path.open("rb") as media_file:
        media_file.seek(start)
        while remaining:
            chunk = media_file.read(min(chunk_size, remaining))
            if not chunk:
                break
            remaining -= len(chunk)
            yield chunk


def _parse_range(value: str, size: int):
    match = re.fullmatch(r"bytes=(\d*)-(\d*)", value.strip())
    if match is None or (not match.group(1) and not match.group(2)):
        return None
    first, last = match.groups()
    if not first:
        suffix_length = int(last)
        if suffix_length <= 0 or size <= 0:
            return None
        return max(0, size - suffix_length), size - 1
    start = int(first)
    end = int(last) if last else size - 1
    if start >= size or end < start or size <= 0:
        return None
    return start, min(end, size - 1)


def create_app(
    db_path=DB_PATH,
    upload_dir=UPLOAD_DIR,
    store: TranscriptStore | None = None,
    pipeline_factory=None,
    llm=None,
    demo_script=None,
    demo_realtime=True,
    demo=False,
):
    load_dotenv()
    owns_store = store is None
    store = store or TranscriptStore(db_path)
    upload_root = Path(upload_dir)
    upload_root.mkdir(parents=True, exist_ok=True)
    hub = WebSocketHub()
    ask_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="fbsubs-ask")
    llm_client = llm if llm is not None else get_llm()

    manager = SessionManager(
        store,
        hub.broadcast,
        pipeline_factory,
        demo=demo,
        demo_script=demo_script,
        demo_realtime=demo_realtime,
    )

    @asynccontextmanager
    async def lifespan(_app):
        try:
            yield
        finally:
            try:
                await manager.close()
            finally:
                try:
                    await asyncio.to_thread(ask_executor.shutdown, wait=True)
                finally:
                    if owns_store:
                        store.close()

    app = FastAPI(title="Football Subtitles", lifespan=lifespan)

    @app.middleware("http")
    async def prevent_stale_ui_assets(request: Request, call_next):
        response = await call_next(request)
        if request.url.path in {"/", "/app.js", "/style.css"}:
            response.headers["Cache-Control"] = "no-store"
        return response

    app.state.store = store
    app.state.session_manager = manager
    app.state.websocket_hub = hub
    app.state.upload_root = upload_root
    app.state.uploads = {}
    app.state.ask_executor = ask_executor
    app.state.llm = llm_client

    @app.get("/api/config")
    async def get_config():
        return {
            "languages": SUPPORTED_LANGS,
            "llm_provider": getattr(llm_client, "provider", "unknown"),
            "llm_available": bool(getattr(llm_client, "available", False)),
            "demo": manager.demo,
        }

    @app.get("/api/teams")
    async def get_builtin_teams():
        return {"teams": builtin_team_names()}

    @app.get("/api/devices")
    async def get_devices():
        try:
            return {"devices": list_input_devices()}
        except Exception as error:
            _LOGGER.exception("Could not enumerate audio input devices")
            raise HTTPException(status_code=503, detail="Audio devices are unavailable") from error

    @app.post("/api/match/parse")
    async def parse_match(request: Request):
        setup, warnings = await _parse_match_request(request)
        return {"setup": setup.to_dict(), "warnings": warnings}

    @app.post("/api/match")
    async def save_match(request: Request):
        try:
            payload = await request.json()
        except (json.JSONDecodeError, ValueError) as error:
            raise HTTPException(status_code=400, detail="Invalid JSON body") from error
        if not isinstance(payload, dict):
            raise HTTPException(status_code=400, detail="request body must be an object")
        setup_data = payload.get("setup", payload)
        try:
            setup, warnings = parse_lineup_text(
                json.dumps(setup_data, ensure_ascii=False)
            )
        except (TypeError, ValueError) as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        if not setup.home_team and not setup.away_team:
            raise HTTPException(status_code=400, detail="both teams are required")
        match_id = store.create_match(setup)
        return {"match_id": match_id, "setup": setup.to_dict(), "warnings": warnings}

    @app.get("/api/match/{match_id}")
    async def get_match(match_id: str):
        match = store.get_match(match_id)
        if match is None:
            raise HTTPException(status_code=404, detail="Match not found")
        return match

    @app.post("/api/upload")
    async def upload_media(request: Request):
        form = await request.form()
        upload = form.get("file")
        if upload is None or not getattr(upload, "filename", None):
            raise HTTPException(status_code=400, detail="file is required")
        filename, suffix = _safe_filename(upload.filename)
        upload_id = uuid.uuid4().hex
        destination = upload_root / f"{upload_id}{suffix}"
        try:
            with destination.open("wb") as target:
                while True:
                    chunk = await upload.read(1024 * 1024)
                    if not chunk:
                        break
                    target.write(chunk)
        except Exception:
            if destination.exists():
                destination.unlink()
            raise
        app.state.uploads[upload_id] = {
            "path": destination,
            "filename": filename,
        }
        return {
            "upload_id": upload_id,
            "filename": filename,
            "size": destination.stat().st_size,
        }

    @app.get("/api/media/{upload_id}")
    async def get_media(upload_id: str, request: Request):
        upload = app.state.uploads.get(upload_id)
        if upload is None:
            raise HTTPException(status_code=404, detail="Media file not found")
        path = upload["path"]
        size = path.stat().st_size
        headers = {"Accept-Ranges": "bytes"}
        range_header = request.headers.get("range")
        if range_header:
            selected = _parse_range(range_header, size)
            if selected is None:
                return Response(
                    status_code=416,
                    headers={"Content-Range": f"bytes */{size}", **headers},
                )
            start, end = selected
            length = end - start + 1
            headers.update({
                "Content-Range": f"bytes {start}-{end}/{size}",
                "Content-Length": str(length),
            })
            status_code = 206
        else:
            start, length = 0, size
            headers["Content-Length"] = str(size)
            status_code = 200
        media_type = mimetypes.guess_type(upload["filename"])[0] or "application/octet-stream"
        return StreamingResponse(
            _iter_file_range(path, start, length),
            status_code=status_code,
            media_type=media_type,
            headers=headers,
        )

    @app.post("/api/session/start")
    async def start_session(request: Request):
        try:
            payload = await request.json()
        except (json.JSONDecodeError, ValueError) as error:
            raise HTTPException(status_code=400, detail="Invalid JSON body") from error
        if not isinstance(payload, dict):
            raise HTTPException(status_code=400, detail="request body must be an object")
        match_id = payload.get("match_id")
        lang = payload.get("lang")
        source = payload.get("source")
        options = payload.get("options", {})
        if not isinstance(match_id, str) or not match_id:
            raise HTTPException(status_code=400, detail="match_id is required")
        if lang not in SUPPORTED_LANGS:
            raise HTTPException(status_code=400, detail="Unsupported language")
        if not isinstance(source, dict):
            raise HTTPException(status_code=400, detail="source must be an object")
        if not isinstance(options, dict):
            raise HTTPException(status_code=400, detail="options must be an object")
        if source.get("type") == "file":
            upload_id = source.get("upload_id")
            upload = app.state.uploads.get(upload_id)
            if upload is None:
                raise HTTPException(status_code=404, detail="Uploaded media not found")
            source = dict(source)
            source["path"] = str(upload["path"])
            source["filename"] = upload["filename"]
        try:
            session_id = await manager.start(match_id, lang, source, options)
        except ActiveSessionError as error:
            raise HTTPException(status_code=409, detail=str(error)) from error
        except KeyError as error:
            raise HTTPException(status_code=404, detail="Match not found") from error
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        return {"session_id": session_id, "status": manager.status()["status"]}

    @app.post("/api/session/stop")
    async def stop_session():
        try:
            return await manager.stop()
        except TimeoutError:
            return JSONResponse(status_code=202, content=manager.status())

    @app.get("/api/session")
    async def get_session_status():
        return manager.status()

    @app.get("/api/sessions")
    async def list_sessions():
        return {"sessions": store.list_sessions()}

    @app.get("/api/transcript")
    async def get_transcript(
        session_id: str,
        since_id: int = Query(default=0, ge=0),
    ):
        if not any(item["id"] == session_id for item in store.list_sessions()):
            raise HTTPException(status_code=404, detail="Session not found")
        return {"subtitles": store.get_subtitles(session_id, since_id)}

    @app.get("/api/export")
    async def export_transcript(session_id: str, format: str = "srt"):
        if not any(item["id"] == session_id for item in store.list_sessions()):
            raise HTTPException(status_code=404, detail="Session not found")
        try:
            body, media_type = render_export(store, session_id, format)
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        extension = format.lower()
        return Response(
            body,
            media_type=media_type,
            headers={"Content-Disposition": f'attachment; filename="{session_id}.{extension}"'},
        )

    @app.post("/api/ask")
    async def ask_question(request: Request):
        try:
            payload = await request.json()
        except (json.JSONDecodeError, ValueError) as error:
            raise HTTPException(status_code=400, detail="Invalid JSON body") from error
        if not isinstance(payload, dict):
            raise HTTPException(status_code=400, detail="request body must be an object")
        session_id = payload.get("session_id")
        question = payload.get("question")
        if not isinstance(session_id, str) or not session_id:
            raise HTTPException(status_code=400, detail="session_id is required")
        if not isinstance(question, str) or not question.strip():
            raise HTTPException(status_code=400, detail="question is required")
        loop = asyncio.get_running_loop()
        try:
            answer = await loop.run_in_executor(
                ask_executor,
                answer_question,
                store,
                llm_client,
                session_id,
                question,
            )
        except KeyError as error:
            raise HTTPException(status_code=404, detail="Session not found") from error
        return answer.to_dict()

    @app.websocket("/ws")
    async def websocket_endpoint(websocket: WebSocket):
        await hub.connect(websocket)
        await websocket.send_json({"type": "status", **manager.status()})
        try:
            while True:
                message = await websocket.receive_text()
                if message == "ping":
                    await websocket.send_json({"type": "pong"})
        except WebSocketDisconnect:
            hub.disconnect(websocket)
        finally:
            hub.disconnect(websocket)

    static_root = Path(__file__).resolve().parents[1] / "static"
    app.mount("/", StaticFiles(directory=str(static_root), html=True), name="static")

    return app


app = create_app(
    demo=os.getenv("FBSUBS_DEMO", "").strip().lower() in {"1", "true", "yes"}
)
