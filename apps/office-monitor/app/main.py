"""FastAPI application entrypoint for Smart Office AI Hub."""

from __future__ import annotations

import asyncio
import json
import logging
from contextlib import asynccontextmanager
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response, status
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .asr import ASREngine
from .auth import (
    clear_session_cookie,
    get_current_user,
    require_auth,
    set_session_cookie,
    verify_credentials,
)
from .config import get_settings
from .db import Database
from .nvr import NVRClient
from .summarizer import DailySummarizer
from .video import LiveStreamHub, PlaybackStreamManager
from .vision import PeopleDetector
from .workers import MonitorOrchestrator

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR / "static"


class LoginRequest(BaseModel):
    username: str
    password: str


class ChannelPatchRequest(BaseModel):
    name: str | None = Field(default=None, max_length=40)
    zone: str | None = Field(default=None, max_length=40)
    count_enabled: bool | None = None
    audio_enabled: bool | None = None


class SummaryRequest(BaseModel):
    date: str | None = None
    channel_id: int | None = None


class BackfillRequest(BaseModel):
    date: str | None = None
    channels: list[int] | None = None
    start_time: str = "00:00"
    end_time: str = "23:59"
    max_minutes_per_channel: int = Field(default=120, ge=1, le=720)


class ChatRequest(BaseModel):
    date: str | None = None
    question: str = Field(min_length=1, max_length=1000)
    channel_id: int | None = None


def _today_str() -> str:
    settings = get_settings()
    return datetime.now(settings.tz).strftime("%Y-%m-%d")


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    settings.resolve_session_secret()

    db = Database(settings.data_path / "office_monitor.db", settings.tz)
    db.seed_channels(settings.channel_ids)

    nvr = NVRClient(settings)
    detector = PeopleDetector(
        settings.models_path,
        conf=settings.yolo_conf,
        imgsz=settings.yolo_imgsz,
    )
    asr = ASREngine(
        settings.models_path,
        asr_api_url=settings.asr_api_url,
        asr_health_url=settings.asr_health_url,
        asr_timeout_sec=settings.asr_timeout_sec,
        vad_threshold=settings.audio_vad_threshold,
        min_speech_sec=settings.audio_min_speech_sec,
        max_speech_sec=settings.audio_max_speech_sec,
        min_rms=settings.audio_min_rms,
    )
    summarizer = DailySummarizer(settings)
    orchestrator = MonitorOrchestrator(settings, db, nvr, detector, asr, summarizer)
    video_hub = LiveStreamHub(nvr)
    playback_mgr = PlaybackStreamManager(nvr, settings)

    app.state.settings = settings
    app.state.db = db
    app.state.nvr = nvr
    app.state.detector = detector
    app.state.asr = asr
    app.state.summarizer = summarizer
    app.state.orchestrator = orchestrator
    app.state.video_hub = video_hub
    app.state.playback_mgr = playback_mgr

    loop = asyncio.get_running_loop()
    orchestrator.start(loop)
    logger.info("Smart Office AI Hub started")
    try:
        yield
    finally:
        logger.info("Stopping Smart Office AI Hub...")
        await video_hub.close_all()
        await playback_mgr.close_all()
        orchestrator.stop()
        db.close()


app = FastAPI(title="Smart Office AI Hub", version="1.0.0", lifespan=lifespan)
if (STATIC_DIR / "assets").exists():
    app.mount("/assets", StaticFiles(directory=str(STATIC_DIR / "assets")), name="assets")
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _resolve_safe_recording_path(data_dir: Path, recordings_root: Path, rel_path: str) -> Path:
    if not rel_path:
        raise HTTPException(status_code=404, detail="未找到音频文件")
    abs_path = (data_dir / rel_path).resolve()
    root_resolved = recordings_root.resolve()
    if not abs_path.is_relative_to(root_resolved) or not abs_path.is_file():
        raise HTTPException(status_code=404, detail="音频文件不存在")
    return abs_path


@app.get("/", include_in_schema=False)
def serve_index() -> FileResponse:
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/api/health")
def health(request: Request) -> dict[str, Any]:
    nvr: NVRClient = request.app.state.nvr
    detector: PeopleDetector = request.app.state.detector
    asr: ASREngine = request.app.state.asr
    summarizer: DailySummarizer = request.app.state.summarizer
    orchestrator: MonitorOrchestrator = request.app.state.orchestrator

    nvr_info = nvr.check_health()
    llm_info = summarizer.check_health()
    asr_info = asr.check_health()
    return {
        "status": "ok",
        "time": datetime.now(request.app.state.settings.tz).isoformat(timespec="seconds"),
        "nvr_reachable": nvr_info["reachable"],
        "nvr_model": nvr_info["model"],
        "llm_reachable": llm_info["reachable"],
        "llm_model": llm_info["model"],
        "yolo_loaded": detector.loaded,
        "yolo_model": detector.model_path_used,
        "asr_loaded": asr.loaded,
        "asr_reachable": asr_info["reachable"],
        "asr_model": asr_info["model"],
        "asr_url": asr_info["url"],
        "last_poll_at": orchestrator.latest_poll_at,
    }


@app.post("/api/auth/login")
def login(payload: LoginRequest, request: Request, response: Response) -> dict[str, Any]:
    if not verify_credentials(payload.username, payload.password):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="用户名或密码错误",
        )
    set_session_cookie(request, response, payload.username.strip())
    return {"authenticated": True, "username": payload.username.strip()}


@app.post("/api/auth/logout")
def logout(response: Response) -> dict[str, bool]:
    clear_session_cookie(response)
    return {"authenticated": False}


@app.get("/api/auth/me")
def me(user: str | None = Depends(get_current_user)) -> dict[str, Any]:
    return {"authenticated": bool(user), "username": user}


@app.get("/api/dashboard")
def get_dashboard(
    request: Request,
    date: str | None = Query(default=None),
    _: str = Depends(require_auth),
) -> dict[str, Any]:
    target_date = date or _today_str()
    db: Database = request.app.state.db
    orchestrator: MonitorOrchestrator = request.app.state.orchestrator
    nvr: NVRClient = request.app.state.nvr
    summarizer: DailySummarizer = request.app.state.summarizer
    detector: PeopleDetector = request.app.state.detector
    asr: ASREngine = request.app.state.asr

    channels = db.list_channels()
    live_state = orchestrator.get_live_channel_state()
    enriched_channels: list[dict[str, Any]] = []
    current_total = 0
    counted_channels = 0
    audio_active_channels = 0

    for ch in channels:
        cid = ch["channel_id"]
        st = live_state.get(cid, {})
        det = st.get("detection") or {"count": 0, "boxes": [], "inference_ms": 0, "error": ""}
        audio = st.get("audio") or {"state": "stopped", "last_audio_at": "", "last_error": ""}
        if ch["count_enabled"]:
            counted_channels += 1
            current_total += int(det.get("count", 0))
        if ch["audio_enabled"]:
            audio_active_channels += 1
        enriched_channels.append(
            {
                **ch,
                "count": det.get("count", 0),
                "boxes": det.get("boxes", []),
                "inference_ms": det.get("inference_ms", 0),
                "vision_error": det.get("error", ""),
                "sampled_at": det.get("sampled_at", orchestrator.latest_poll_at),
                "has_snapshot": st.get("has_snapshot", False),
                "audio_state": audio.get("state", "stopped"),
                "last_audio_at": audio.get("last_audio_at", ""),
                "audio_error": audio.get("last_error", ""),
            }
        )

    samples = db.list_occupancy_samples(target_date)
    counts_series = [s["total_count"] for s in samples]
    peak_count = max(counts_series) if counts_series else current_total
    avg_count = round(sum(counts_series) / len(counts_series), 1) if counts_series else float(current_total)

    transcripts = db.list_transcripts(target_date, limit=300)
    transcript_count = db.count_transcripts(target_date)
    recordings = db.list_audio_recordings(target_date, limit=200)
    recording_count = db.count_audio_recordings(target_date)
    latest_summary = db.get_latest_summary(target_date, scope="all")
    jobs = db.list_backfill_jobs(limit=10)

    nvr_health = nvr.check_health()
    llm_health = summarizer.check_health()
    asr_health = asr.check_health()

    return {
        "date": target_date,
        "today": _today_str(),
        "current_total": current_total,
        "counted_channels": counted_channels,
        "audio_active_channels": audio_active_channels,
        "peak_count": peak_count,
        "avg_count": avg_count,
        "last_poll_at": orchestrator.latest_poll_at,
        "poll_interval_seconds": request.app.state.settings.poll_interval_seconds,
        "channels": enriched_channels,
        "occupancy_history": samples,
        "transcript_count": transcript_count,
        "transcripts": transcripts,
        "recording_count": recording_count,
        "recordings": recordings,
        "latest_summary": latest_summary,
        "backfill_jobs": jobs,
        "system": {
            "nvr": nvr_health,
            "llm": llm_health,
            "asr": asr_health,
            "yolo_loaded": detector.loaded,
            "yolo_model": detector.model_path_used,
            "asr_loaded": asr.loaded,
        },
    }


@app.post("/api/occupancy/refresh")
def refresh_occupancy(request: Request, _: str = Depends(require_auth)) -> dict[str, Any]:
    orchestrator: MonitorOrchestrator = request.app.state.orchestrator
    return orchestrator.trigger_poll_now()


@app.get("/api/channels")
def list_channels(request: Request, _: str = Depends(require_auth)) -> list[dict[str, Any]]:
    db: Database = request.app.state.db
    return db.list_channels()


@app.patch("/api/channels/{channel_id}")
def patch_channel(
    channel_id: int,
    payload: ChannelPatchRequest,
    request: Request,
    _: str = Depends(require_auth),
) -> dict[str, Any]:
    db: Database = request.app.state.db
    orchestrator: MonitorOrchestrator = request.app.state.orchestrator

    updated = db.update_channel(
        channel_id,
        name=payload.name,
        zone=payload.zone,
        count_enabled=payload.count_enabled,
        audio_enabled=payload.audio_enabled,
    )
    if not updated:
        raise HTTPException(status_code=404, detail=f"Channel D{channel_id} not found")

    if payload.audio_enabled is not None:
        orchestrator.sync_audio_workers()

    return updated


@app.get("/api/channels/{channel_id}/snapshot.jpg")
def channel_snapshot(
    channel_id: int,
    request: Request,
    live: int = Query(default=0),
    _: str = Depends(require_auth),
) -> Response:
    orchestrator: MonitorOrchestrator = request.app.state.orchestrator
    try:
        jpg = orchestrator.get_snapshot(channel_id, live=bool(live))
        return Response(
            content=jpg,
            media_type="image/jpeg",
            headers={"Cache-Control": "no-store, max-age=0"},
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"获取通道 D{channel_id} 画面失败: {exc}")


def _validate_channel_id(channel_id: int, settings) -> None:
    if channel_id not in settings.channel_ids:
        raise HTTPException(status_code=404, detail=f"Channel D{channel_id} not found")


def _parse_local_datetime(start: str, settings) -> datetime:
    cleaned = start.strip()
    try:
        dt = datetime.fromisoformat(cleaned)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"无效的开始时间格式: {start}") from exc
    if dt.tzinfo is None:
        return dt.replace(tzinfo=settings.tz)
    return dt.astimezone(settings.tz)


@app.get("/api/channels/{channel_id}/live.mp4")
async def channel_live_video(
    channel_id: int,
    request: Request,
    quality: str = Query(default="grid"),
    audio: int = Query(default=0),
    _: str = Depends(require_auth),
) -> StreamingResponse:
    settings = request.app.state.settings
    _validate_channel_id(channel_id, settings)
    video_hub: LiveStreamHub = request.app.state.video_hub
    stream_iter = video_hub.stream(
        channel_id,
        quality="hd" if quality == "hd" else "grid",
        with_audio=bool(audio),
    )
    return StreamingResponse(
        stream_iter,
        media_type="video/mp4",
        headers={
            "Cache-Control": "no-store, no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/api/channels/{channel_id}/nvr-recordings")
async def channel_nvr_recordings(
    channel_id: int,
    request: Request,
    date: str | None = Query(default=None),
    _: str = Depends(require_auth),
) -> dict[str, Any]:
    settings = request.app.state.settings
    _validate_channel_id(channel_id, settings)
    target_date = date or _today_str()
    try:
        day_start = datetime.strptime(target_date, "%Y-%m-%d").replace(tzinfo=settings.tz)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="无效日期格式") from exc

    playback_mgr: PlaybackStreamManager = request.app.state.playback_mgr
    db: Database = request.app.state.db

    try:
        seg_info = await playback_mgr.get_day_segments(channel_id, target_date)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"查询 NVR 录像失败: {exc}") from exc

    transcripts = db.list_transcripts_chronological(target_date, channel_id=channel_id)
    markers: list[dict[str, Any]] = []
    for tx in transcripts:
        try:
            st = datetime.fromisoformat(tx["start_time"]).astimezone(settings.tz)
            start_sec = max(0, min(86399, int((st - day_start).total_seconds())))
        except Exception:
            continue
        markers.append(
            {
                "id": tx["id"],
                "start_time": tx["start_time"],
                "start_sec": start_sec,
                "duration_sec": float(tx.get("duration_sec") or 0.0),
                "text": tx["text"],
            }
        )

    return {
        "channel_id": channel_id,
        "date": target_date,
        "is_today": seg_info["is_today"],
        "now_sec": seg_info["now_sec"],
        "segments": seg_info["segments"],
        "transcript_markers": markers,
    }


@app.get("/api/channels/{channel_id}/playback.mp4")
async def channel_playback_video(
    channel_id: int,
    request: Request,
    start: str = Query(...),
    duration: int = Query(default=600, ge=10, le=3600),
    quality: str = Query(default="sd"),
    audio: int = Query(default=1),
    _: str = Depends(require_auth),
) -> StreamingResponse:
    settings = request.app.state.settings
    _validate_channel_id(channel_id, settings)
    start_dt = _parse_local_datetime(start, settings)
    playback_mgr: PlaybackStreamManager = request.app.state.playback_mgr
    stream_iter = playback_mgr.stream_playback(
        channel_id,
        start_dt,
        duration_sec=duration,
        quality="hd" if quality == "hd" else "sd",
        with_audio=bool(audio),
        is_disconnected=request.is_disconnected,
    )
    return StreamingResponse(
        stream_iter,
        media_type="video/mp4",
        headers={
            "Cache-Control": "no-store, no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/api/channels/{channel_id}/playback/clip.mp4")
async def channel_playback_clip(
    channel_id: int,
    request: Request,
    start: str = Query(...),
    duration: int = Query(default=30, ge=5, le=180),
    quality: str = Query(default="sd"),
    _: str = Depends(require_auth),
) -> StreamingResponse:
    settings = request.app.state.settings
    _validate_channel_id(channel_id, settings)
    start_dt = _parse_local_datetime(start, settings)
    filename = f"D{channel_id}_{start_dt.strftime('%Y%m%d_%H%M%S')}_{duration}s.mp4"
    playback_mgr: PlaybackStreamManager = request.app.state.playback_mgr
    stream_iter = playback_mgr.stream_playback(
        channel_id,
        start_dt,
        duration_sec=duration,
        quality="hd" if quality == "hd" else "sd",
        with_audio=True,
    )
    return StreamingResponse(
        stream_iter,
        media_type="video/mp4",
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
            "Cache-Control": "no-store, no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/api/transcripts")
def list_transcripts(
    request: Request,
    date: str | None = Query(default=None),
    channel_id: int | None = Query(default=None),
    q: str | None = Query(default=None),
    limit: int = Query(default=400, ge=1, le=2000),
    _: str = Depends(require_auth),
) -> dict[str, Any]:
    db: Database = request.app.state.db
    target_date = date or _today_str()
    items = db.list_transcripts(target_date, channel_id=channel_id, query=q, limit=limit)
    return {"date": target_date, "total": db.count_transcripts(target_date), "items": items}


@app.get("/api/recordings")
def list_recordings(
    request: Request,
    date: str | None = Query(default=None),
    channel_id: int | None = Query(default=None),
    limit: int = Query(default=200, ge=1, le=1000),
    _: str = Depends(require_auth),
) -> dict[str, Any]:
    db: Database = request.app.state.db
    target_date = date or _today_str()
    items = db.list_audio_recordings(target_date, channel_id=channel_id, limit=limit)
    return {"date": target_date, "total": db.count_audio_recordings(target_date), "items": items}


@app.get("/api/recordings/file/{recording_id}")
def get_recording_file(
    recording_id: int,
    request: Request,
    download: int = Query(default=0),
    _: str = Depends(require_auth),
) -> FileResponse:
    db: Database = request.app.state.db
    settings = request.app.state.settings
    rec = db.get_audio_recording(recording_id)
    if not rec:
        raise HTTPException(status_code=404, detail="录音记录不存在")
    abs_path = _resolve_safe_recording_path(
        settings.data_path, settings.recordings_path, rec["file_path"]
    )
    if download:
        return FileResponse(
            str(abs_path),
            media_type="audio/mpeg",
            filename=abs_path.name,
        )
    return FileResponse(str(abs_path), media_type="audio/mpeg")


@app.get("/api/recordings/clip/{transcript_id}")
def get_transcript_clip(
    transcript_id: int,
    request: Request,
    download: int = Query(default=0),
    _: str = Depends(require_auth),
) -> FileResponse:
    db: Database = request.app.state.db
    settings = request.app.state.settings
    tx = db.get_transcript(transcript_id)
    if not tx:
        raise HTTPException(status_code=404, detail="对话记录不存在")
    abs_path = _resolve_safe_recording_path(
        settings.data_path, settings.recordings_path, tx.get("audio_path", "")
    )
    if download:
        return FileResponse(
            str(abs_path),
            media_type="audio/wav",
            filename=abs_path.name,
        )
    return FileResponse(str(abs_path), media_type="audio/wav")


@app.post("/api/recordings/file/{recording_id}/transcribe")
async def transcribe_saved_recording(
    recording_id: int,
    request: Request,
    _: str = Depends(require_auth),
) -> dict[str, Any]:
    orchestrator: MonitorOrchestrator = request.app.state.orchestrator
    try:
        return await asyncio.to_thread(orchestrator.transcribe_recording_file, recording_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"录音识别失败: {exc}")


@app.get("/api/summaries")
def list_summaries(
    request: Request,
    date: str | None = Query(default=None),
    _: str = Depends(require_auth),
) -> dict[str, Any]:
    db: Database = request.app.state.db
    target_date = date or _today_str()
    items = db.list_summaries(target_date)
    return {"date": target_date, "items": items}


@app.post("/api/summaries/generate")
async def generate_summary(
    payload: SummaryRequest,
    request: Request,
    _: str = Depends(require_auth),
) -> dict[str, Any]:
    db: Database = request.app.state.db
    summarizer: DailySummarizer = request.app.state.summarizer
    orchestrator: MonitorOrchestrator = request.app.state.orchestrator

    target_date = payload.date or _today_str()
    scope = f"channel_{payload.channel_id}" if payload.channel_id else "all"
    transcripts = db.list_transcripts_chronological(target_date, channel_id=payload.channel_id)

    try:
        md, topics = await summarizer.generate_summary(target_date, transcripts, scope=scope)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"LLM 总结生成失败: {exc}")

    saved = db.insert_summary(
        date_str=target_date,
        scope=scope,
        summary_markdown=md,
        topics=topics,
        transcript_count=len(transcripts),
        model_name=request.app.state.settings.llm_model,
    )
    orchestrator.events.publish("summary", saved)
    return saved


@app.post("/api/backfill")
def start_backfill(
    payload: BackfillRequest,
    request: Request,
    _: str = Depends(require_auth),
) -> dict[str, Any]:
    db: Database = request.app.state.db
    orchestrator: MonitorOrchestrator = request.app.state.orchestrator
    target_date = payload.date or _today_str()

    if payload.channels:
        channels = payload.channels
    else:
        channels = [c["channel_id"] for c in db.list_channels() if c["audio_enabled"]]
        if not channels:
            channels = request.app.state.settings.channel_ids

    return orchestrator.start_backfill(
        date_str=target_date,
        channel_ids=channels,
        start_hhmm=payload.start_time,
        end_hhmm=payload.end_time,
        max_minutes_per_channel=payload.max_minutes_per_channel,
    )


@app.get("/api/backfill/jobs")
def list_backfill_jobs(request: Request, _: str = Depends(require_auth)) -> list[dict[str, Any]]:
    db: Database = request.app.state.db
    return db.list_backfill_jobs(limit=20)


@app.post("/api/chat")
async def chat_with_transcripts(
    payload: ChatRequest,
    request: Request,
    _: str = Depends(require_auth),
) -> dict[str, Any]:
    db: Database = request.app.state.db
    summarizer: DailySummarizer = request.app.state.summarizer
    target_date = payload.date or _today_str()
    transcripts = db.list_transcripts_chronological(target_date, channel_id=payload.channel_id)

    try:
        answer = await summarizer.answer_question(target_date, payload.question, transcripts)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"AI 问答失败: {exc}")

    return {
        "date": target_date,
        "question": payload.question,
        "answer": answer,
        "transcript_count": len(transcripts),
    }


@app.get("/api/events")
async def sse_events(request: Request, _: str = Depends(require_auth)) -> StreamingResponse:
    orchestrator: MonitorOrchestrator = request.app.state.orchestrator
    q = orchestrator.events.subscribe()

    async def event_stream():
        try:
            yield "event: ping\ndata: {}\n\n"
            while True:
                if await request.is_disconnected():
                    break
                try:
                    msg = await asyncio.wait_for(q.get(), timeout=20.0)
                    data_str = json.dumps(msg["data"], ensure_ascii=False)
                    yield f"event: {msg['event']}\ndata: {data_str}\n\n"
                except asyncio.TimeoutError:
                    yield "event: ping\ndata: {}\n\n"
        finally:
            orchestrator.events.unsubscribe(q)

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )
