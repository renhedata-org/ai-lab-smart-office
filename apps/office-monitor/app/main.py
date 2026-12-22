"""FastAPI application entrypoint for Smart Office AI Hub."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import math
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Literal

from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response, status
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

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
from .ffmpeg_hw import get_hw_caps
from .notifier import AlertNotifier, verify_alert_image_token
from .nvr import NVRClient
from .onnx_session import active_provider, session_providers
from .reid import PersonRecognitionEngine
from .safety import SafetyMonitorWorker
from .safety_models import FireSmokeDetector, PoseFallDetector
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


MAX_IGNORE_ZONES = 20
MIN_ZONE_POINTS = 3
MAX_ZONE_POINTS = 32


class ChannelPatchRequest(BaseModel):
    name: str | None = Field(default=None, max_length=40)
    zone: str | None = Field(default=None, max_length=40)
    count_enabled: bool | None = None
    audio_enabled: bool | None = None
    # Normalized polygons; boxes whose center falls inside are not counted
    ignore_zones: list[list[tuple[float, float]]] | None = None
    # Explicit null clears the per-channel override; omitted keeps it
    min_conf: float | None = Field(default=None, ge=0.05, le=0.95)

    @field_validator("ignore_zones")
    @classmethod
    def _validate_ignore_zones(
        cls, zones: list[list[tuple[float, float]]] | None
    ) -> list[list[list[float]]] | None:
        if zones is None:
            return None
        if len(zones) > MAX_IGNORE_ZONES:
            raise ValueError(f"最多支持 {MAX_IGNORE_ZONES} 个忽略区域")
        cleaned: list[list[list[float]]] = []
        for poly in zones:
            if not MIN_ZONE_POINTS <= len(poly) <= MAX_ZONE_POINTS:
                raise ValueError(f"每个忽略区域需要 {MIN_ZONE_POINTS}–{MAX_ZONE_POINTS} 个顶点")
            points: list[list[float]] = []
            for x, y in poly:
                if not (math.isfinite(x) and math.isfinite(y)):
                    raise ValueError("忽略区域坐标必须是有限数值")
                points.append([round(min(1.0, max(0.0, x)), 4), round(min(1.0, max(0.0, y)), 4)])
            cleaned.append(points)
        return cleaned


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


class PersonCreateRequest(BaseModel):
    name: str = Field(min_length=1, max_length=40)
    role: str = Field(default="同事", max_length=40)
    image_base64: str | None = None


class PersonPatchRequest(BaseModel):
    name: str | None = Field(default=None, max_length=40)
    role: str | None = Field(default=None, max_length=40)
    is_known: bool | None = None


class FaceUploadRequest(BaseModel):
    image_base64: str = Field(min_length=16)


class PresencePatchRequest(BaseModel):
    status: str = Field(pattern="^(in|out)$")


class PersonMergeRequest(BaseModel):
    source_id: int
    target_id: int


class DoorConfigUpdateRequest(BaseModel):
    channel_id: int = 6
    enabled: bool = True
    line_x1: float = 0.44
    line_y1: float = 0.57
    line_x2: float = 0.59
    line_y2: float = 0.35
    in_side: str = "positive"
    zone_channels: list[int] = Field(default_factory=lambda: [3, 7, 1, 2, 4, 8])
    face_threshold: float = 0.36
    reid_threshold: float = 0.50


class DoorBackfillRequest(BaseModel):
    date: str | None = None
    start_time: str = "08:00"
    end_time: str = "23:59"


class DoorEventPatchRequest(BaseModel):
    direction: Literal["in", "out"]


class TranscriptCleanupRequest(BaseModel):
    date: str | None = None


class SafetyWatchZoneModel(BaseModel):
    name: str = Field(default="守护区域", max_length=40)
    kind: Literal["trophy", "desk"] = "desk"
    points: list[tuple[float, float]] = Field(min_length=3, max_length=32)


class SafetyChannelZonesModel(BaseModel):
    fire_ignore_zones: list[list[tuple[float, float]]] = Field(default_factory=list, max_length=20)
    watch_zones: list[SafetyWatchZoneModel] = Field(default_factory=list, max_length=20)


class SafetyConfigUpdateRequest(BaseModel):
    enabled: bool | None = None
    channels: list[int] | None = None
    fire_enabled: bool | None = None
    fire_conf: float | None = Field(default=None, ge=0.15, le=0.95)
    smoke_conf: float | None = Field(default=None, ge=0.15, le=0.95)
    fire_confirm_frames: int | None = Field(default=None, ge=1, le=15)
    fall_enabled: bool | None = None
    fall_conf: float | None = Field(default=None, ge=0.15, le=0.95)
    fall_confirm_sec: float | None = Field(default=None, ge=0.5, le=20.0)
    trophy_enabled: bool | None = None
    trophy_channel_id: int | None = Field(default=None, ge=1, le=64)
    trophy_sensitivity: float | None = Field(default=None, ge=0.1, le=0.95)
    desk_drop_enabled: bool | None = None
    desk_drop_sensitivity: float | None = Field(default=None, ge=0.1, le=0.95)
    cooldown_sec: int | None = Field(default=None, ge=5, le=3600)
    bark_enabled: bool | None = None
    bark_server_url: str | None = Field(default=None, max_length=300)
    bark_device_key: str | None = Field(default=None, max_length=500)
    bark_group: str | None = Field(default=None, max_length=40)
    bark_ttl: int | None = Field(default=None, ge=60, le=86400)
    bark_critical_for_fire_fall: bool | None = None
    webhook_enabled: bool | None = None
    webhook_url: str | None = Field(default=None, max_length=500)
    webhook_secret: str | None = Field(default=None, max_length=200)
    public_base_url: str | None = Field(default=None, max_length=300)
    channel_zones: dict[str, SafetyChannelZonesModel] | None = None


class SafetyAlertPatchRequest(BaseModel):
    status: Literal["open", "acknowledged", "false_positive"]


class SafetyTestNotifyRequest(BaseModel):
    bark_enabled: bool | None = None
    bark_server_url: str | None = None
    bark_device_key: str | None = None
    bark_group: str | None = None
    bark_ttl: int | None = None
    bark_critical_for_fire_fall: bool | None = None
    webhook_enabled: bool | None = None
    webhook_url: str | None = None
    webhook_secret: str | None = None
    public_base_url: str | None = None


def _today_str() -> str:
    settings = get_settings()
    return datetime.now(settings.tz).strftime("%Y-%m-%d")


class SystemHealthCache:
    """NVR / LLM / ASR health probes cached for TTL_SEC; stale values refresh in the background."""

    TTL_SEC = 60.0

    def __init__(self, nvr: NVRClient, summarizer: DailySummarizer, asr: ASREngine) -> None:
        self._nvr = nvr
        self._summarizer = summarizer
        self._asr = asr
        self._lock = threading.Lock()
        self._first_probe_lock = threading.Lock()
        self._value: dict[str, dict[str, Any]] | None = None
        self._fetched_at = 0.0
        self._refreshing = False

    def _probe(self) -> dict[str, dict[str, Any]]:
        with ThreadPoolExecutor(max_workers=3, thread_name_prefix="health-probe") as pool:
            nvr_f = pool.submit(self._nvr.check_health)
            llm_f = pool.submit(self._summarizer.check_health)
            asr_f = pool.submit(self._asr.check_health)
            return {"nvr": nvr_f.result(), "llm": llm_f.result(), "asr": asr_f.result()}

    def _store(self, value: dict[str, dict[str, Any]]) -> None:
        with self._lock:
            self._value = value
            self._fetched_at = time.monotonic()

    def _refresh_in_background(self) -> None:
        try:
            self._store(self._probe())
        except Exception as exc:
            logger.warning("System health refresh failed: %s", exc)
        finally:
            with self._lock:
                self._refreshing = False

    def get(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            value = self._value
            stale = value is None or (time.monotonic() - self._fetched_at) >= self.TTL_SEC
            start_refresh = stale and value is not None and not self._refreshing
            if start_refresh:
                self._refreshing = True
        if value is None:
            # Only the very first request waits; concurrent first callers share one probe
            with self._first_probe_lock:
                with self._lock:
                    value = self._value
                if value is None:
                    value = self._probe()
                    self._store(value)
            return value
        if start_refresh:
            threading.Thread(
                target=self._refresh_in_background, name="health-refresh", daemon=True
            ).start()
        return value


def _channel_item(
    channel: dict[str, Any],
    live: dict[str, Any],
    orchestrator: MonitorOrchestrator,
) -> dict[str, Any]:
    """Build the ChannelItem shape shared by /api/dashboard and PATCH /api/channels/{id}."""
    det = live.get("detection") or {}
    audio = live.get("audio") or {"state": "stopped", "last_audio_at": "", "last_error": ""}
    return {
        **channel,
        "effective_min_conf": orchestrator.effective_min_conf(channel),
        "count": det.get("count", 0),
        "raw_count": det.get("raw_count", 0),
        "boxes": det.get("boxes", []),
        "ignored_boxes": det.get("ignored_boxes", []),
        "inference_ms": det.get("inference_ms", 0),
        "vision_error": det.get("error", ""),
        "sampled_at": det.get("sampled_at") or orchestrator.latest_poll_at,
        "has_snapshot": live.get("has_snapshot", False),
        "audio_state": audio.get("state", "stopped"),
        "last_audio_at": audio.get("last_audio_at", ""),
        "audio_error": audio.get("last_error", ""),
    }


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    settings.resolve_session_secret()
    # Probe NVDEC/NVENC once before any camera ffmpeg starts (blocking probe off the event loop)
    await asyncio.to_thread(get_hw_caps)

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
        min_silence_sec=settings.audio_min_silence_sec,
        min_speech_sec=settings.audio_min_speech_sec,
        max_speech_sec=settings.audio_max_speech_sec,
        min_rms=settings.audio_min_rms,
        vad_gain=settings.audio_vad_gain,
    )
    summarizer = DailySummarizer(settings)
    reid = PersonRecognitionEngine(settings, db)
    fire_detector = FireSmokeDetector(settings.models_path)
    pose_detector = PoseFallDetector(settings.models_path)
    notifier = AlertNotifier(settings)
    orchestrator = MonitorOrchestrator(settings, db, nvr, detector, asr, summarizer, reid=reid)
    safety_worker = SafetyMonitorWorker(
        settings,
        db,
        nvr,
        fire_detector,
        pose_detector,
        notifier,
        orchestrator.events,
        people_detector=detector,
    )
    orchestrator.safety_worker = safety_worker
    video_hub = LiveStreamHub(nvr)
    playback_mgr = PlaybackStreamManager(nvr, settings)
    health_cache = SystemHealthCache(nvr, summarizer, asr)

    app.state.settings = settings
    app.state.db = db
    app.state.nvr = nvr
    app.state.detector = detector
    app.state.asr = asr
    app.state.summarizer = summarizer
    app.state.reid = reid
    app.state.fire_detector = fire_detector
    app.state.pose_detector = pose_detector
    app.state.notifier = notifier
    app.state.safety_worker = safety_worker
    app.state.orchestrator = orchestrator
    app.state.video_hub = video_hub
    app.state.playback_mgr = playback_mgr
    app.state.health_cache = health_cache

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


class HashedAssetFiles(StaticFiles):
    """Vite emits content-hashed file names under /assets, so they never change in place."""

    async def get_response(self, path: str, scope: Any) -> Response:
        response = await super().get_response(path, scope)
        if response.status_code == 200:
            response.headers["Cache-Control"] = "public, max-age=31536000, immutable"
        return response


app = FastAPI(title="Smart Office AI Hub", version="1.0.0", lifespan=lifespan)
if (STATIC_DIR / "assets").exists():
    app.mount("/assets", HashedAssetFiles(directory=str(STATIC_DIR / "assets")), name="assets")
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
    # Always revalidate the entry page so a redeploy reaches clients immediately.
    return FileResponse(str(STATIC_DIR / "index.html"), headers={"Cache-Control": "no-cache"})


@app.get("/api/health")
def health(request: Request) -> dict[str, Any]:
    detector: PeopleDetector = request.app.state.detector
    asr: ASREngine = request.app.state.asr
    orchestrator: MonitorOrchestrator = request.app.state.orchestrator
    reid: PersonRecognitionEngine = request.app.state.reid

    system = request.app.state.health_cache.get()
    nvr_info = system["nvr"]
    llm_info = system["llm"]
    asr_info = system["asr"]
    door_status = orchestrator.door_worker.get_status() if orchestrator.door_worker else {"state": "disabled"}
    return {
        "status": "ok",
        "time": datetime.now(request.app.state.settings.tz).isoformat(timespec="seconds"),
        "nvr_reachable": nvr_info["reachable"],
        "nvr_model": nvr_info["model"],
        "llm_reachable": llm_info["reachable"],
        "llm_model": llm_info["model"],
        "yolo_loaded": detector.loaded,
        "yolo_model": detector.model_path_used,
        "face_loaded": reid.face_loaded,
        "reid_loaded": reid.reid_loaded,
        "fire_loaded": request.app.state.fire_detector.loaded,
        "pose_loaded": request.app.state.pose_detector.loaded,
        "inference_provider": active_provider(),
        "door_state": door_status.get("state", "stopped"),
        "safety_running_channels": request.app.state.safety_worker.get_status().get("running_channels", 0),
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
    detector: PeopleDetector = request.app.state.detector
    asr: ASREngine = request.app.state.asr

    channels = db.list_channels()
    live_state = orchestrator.get_live_channel_state()
    enriched_channels: list[dict[str, Any]] = []
    current_total = 0
    counted_channels = 0
    audio_active_channels = 0

    for ch in channels:
        item = _channel_item(ch, live_state.get(ch["channel_id"], {}), orchestrator)
        if ch["count_enabled"]:
            counted_channels += 1
            current_total += int(item["count"])
        if ch["audio_enabled"]:
            audio_active_channels += 1
        enriched_channels.append(item)

    samples = db.list_occupancy_samples(target_date)
    counts_series = [s["total_count"] for s in samples]
    peak_count = max(counts_series) if counts_series else current_total
    avg_count = round(sum(counts_series) / len(counts_series), 1) if counts_series else float(current_total)

    transcripts = db.list_transcripts(target_date, limit=300)
    db.enrich_transcripts_with_persons(target_date, transcripts)
    transcript_count = db.count_transcripts(target_date)
    recordings = db.list_audio_recordings(target_date, limit=200)
    recording_count = db.count_audio_recordings(target_date)
    latest_summary = db.get_latest_summary(target_date, scope="all")
    jobs = db.list_backfill_jobs(limit=10)
    people_overview = db.get_person_daily_overview(target_date)
    door_status = orchestrator.door_worker.get_status() if orchestrator.door_worker else {"state": "disabled"}
    safety_status = request.app.state.safety_worker.get_status()
    safety_today_alerts = db.count_safety_alerts(target_date)
    safety_open_alerts = db.count_safety_alerts(target_date, only_open=True)

    system_health = request.app.state.health_cache.get()

    return {
        "date": target_date,
        "today": _today_str(),
        "current_total": current_total,
        "real_in_office_count": people_overview["in_office_count"],
        "today_arrived_count": people_overview["today_arrived_count"],
        "in_office_persons": people_overview["in_office_persons"],
        "zone_presence": people_overview["zone_presence"],
        "door_status": door_status,
        "safety_status": safety_status,
        "safety_today_alerts": safety_today_alerts,
        "safety_open_alerts": safety_open_alerts,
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
            "nvr": system_health["nvr"],
            "llm": system_health["llm"],
            "asr": system_health["asr"],
            "yolo_loaded": detector.loaded,
            "yolo_model": detector.model_path_used,
            "asr_loaded": asr.loaded,
            "face_loaded": request.app.state.reid.face_loaded,
            "reid_loaded": request.app.state.reid.reid_loaded,
            "fire_loaded": request.app.state.fire_detector.loaded,
            "pose_loaded": request.app.state.pose_detector.loaded,
            "inference_provider": active_provider(),
            "inference_providers": session_providers(),
            "ffmpeg_nvdec": get_hw_caps().nvdec_ok,
            "ffmpeg_nvenc": get_hw_caps().nvenc_ok,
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

    fields = payload.model_fields_set
    update_kwargs: dict[str, Any] = {}
    if "ignore_zones" in fields and payload.ignore_zones is not None:
        update_kwargs["ignore_zones"] = payload.ignore_zones
    if "min_conf" in fields:
        update_kwargs["min_conf"] = payload.min_conf

    updated = db.update_channel(
        channel_id,
        name=payload.name,
        zone=payload.zone,
        count_enabled=payload.count_enabled,
        audio_enabled=payload.audio_enabled,
        **update_kwargs,
    )
    if not updated:
        raise HTTPException(status_code=404, detail=f"Channel D{channel_id} not found")

    if payload.audio_enabled is not None:
        orchestrator.sync_audio_workers()
    if update_kwargs:
        orchestrator.refilter_channel(channel_id)

    live = orchestrator.get_live_channel_state().get(channel_id, {})
    return _channel_item(updated, live, orchestrator)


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
        is_disconnected=request.is_disconnected,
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
    limit: int = Query(default=400, ge=1, le=10000),
    _: str = Depends(require_auth),
) -> dict[str, Any]:
    db: Database = request.app.state.db
    target_date = date or _today_str()
    items = db.list_transcripts(target_date, channel_id=channel_id, query=q, limit=limit)
    db.enrich_transcripts_with_persons(target_date, items)
    return {"date": target_date, "total": db.count_transcripts(target_date), "items": items}


@app.delete("/api/transcripts/{transcript_id}")
def delete_transcript_endpoint(
    transcript_id: int,
    request: Request,
    _: str = Depends(require_auth),
) -> dict[str, bool]:
    db: Database = request.app.state.db
    settings = request.app.state.settings
    audio_path = db.delete_transcript(transcript_id)
    if audio_path is None:
        raise HTTPException(status_code=404, detail="未找到该条转写记录")
    if audio_path:
        rec_root = settings.recordings_path.resolve()
        abs_p = (settings.data_path / audio_path).resolve()
        if abs_p.is_relative_to(rec_root) and abs_p.is_file():
            abs_p.unlink(missing_ok=True)
    return {"deleted": True}


@app.post("/api/transcripts/cleanup")
def cleanup_transcripts_endpoint(
    payload: TranscriptCleanupRequest,
    request: Request,
    _: str = Depends(require_auth),
) -> dict[str, Any]:
    db: Database = request.app.state.db
    settings = request.app.state.settings
    target_date = payload.date or _today_str()
    res = db.cleanup_noisy_transcripts(target_date)
    rec_root = settings.recordings_path.resolve()
    for rp in res.pop("deleted_paths", []):
        abs_p = (settings.data_path / rp).resolve()
        if abs_p.is_relative_to(rec_root) and abs_p.is_file():
            abs_p.unlink(missing_ok=True)
    return {"date": target_date, **res}


@app.get("/api/recordings")
def list_recordings(
    request: Request,
    date: str | None = Query(default=None),
    channel_id: int | None = Query(default=None),
    only_with_speech: bool = Query(default=False),
    limit: int = Query(default=200, ge=1, le=1000),
    _: str = Depends(require_auth),
) -> dict[str, Any]:
    db: Database = request.app.state.db
    target_date = date or _today_str()
    items = db.list_audio_recordings(
        target_date,
        channel_id=channel_id,
        only_with_speech=only_with_speech,
        limit=limit,
    )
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
    db.enrich_transcripts_with_persons(target_date, transcripts)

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
    db.enrich_transcripts_with_persons(target_date, transcripts)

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


def _decode_base64_image(raw_b64: str) -> bytes:
    cleaned = raw_b64.strip()
    if "," in cleaned and cleaned.lower().startswith("data:"):
        cleaned = cleaned.split(",", 1)[1]
    try:
        data = base64.b64decode(cleaned, validate=True)
    except Exception as exc:
        raise HTTPException(status_code=400, detail="无效的 Base64 图片数据") from exc
    if not data or len(data) > 12 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="图片大小无效（最大支持 12 MB）")
    return data


@app.get("/api/people/overview")
def people_overview(
    request: Request,
    date: str | None = Query(default=None),
    _: str = Depends(require_auth),
) -> dict[str, Any]:
    db: Database = request.app.state.db
    orchestrator: MonitorOrchestrator = request.app.state.orchestrator
    target_date = date or _today_str()
    ov = db.get_person_daily_overview(target_date)
    ov["door_config"] = db.get_door_config()
    ov["door_status"] = orchestrator.door_worker.get_status() if orchestrator.door_worker else {"state": "disabled"}
    return ov


@app.get("/api/people/door-config")
def get_door_config(request: Request, _: str = Depends(require_auth)) -> dict[str, Any]:
    db: Database = request.app.state.db
    return db.get_door_config()


@app.put("/api/people/door-config")
def put_door_config(
    payload: DoorConfigUpdateRequest,
    request: Request,
    _: str = Depends(require_auth),
) -> dict[str, Any]:
    db: Database = request.app.state.db
    orchestrator: MonitorOrchestrator = request.app.state.orchestrator
    saved = db.save_door_config(payload.model_dump())
    if orchestrator.door_worker:
        orchestrator.door_worker.reload_config()
    return saved


@app.post("/api/people/persons")
def create_person_profile(
    payload: PersonCreateRequest,
    request: Request,
    _: str = Depends(require_auth),
) -> dict[str, Any]:
    db: Database = request.app.state.db
    reid: PersonRecognitionEngine = request.app.state.reid
    orchestrator: MonitorOrchestrator = request.app.state.orchestrator
    created = db.create_person(payload.name, role=payload.role, is_known=True, status="out")
    if payload.image_base64:
        try:
            raw_bytes = _decode_base64_image(payload.image_base64)
            reid.save_uploaded_avatar_and_face(int(created["id"]), raw_bytes, source="manual_create")
        except Exception as exc:
            rel_paths = db.delete_person(int(created["id"]))
            for rp in rel_paths:
                abs_p = (request.app.state.settings.data_path / rp).resolve()
                if abs_p.is_file():
                    abs_p.unlink(missing_ok=True)
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    orchestrator.events.publish("person_update", {"person_id": created["id"]})
    return db.get_person(int(created["id"])) or created


@app.patch("/api/people/persons/{person_id}")
def patch_person_profile(
    person_id: int,
    payload: PersonPatchRequest,
    request: Request,
    _: str = Depends(require_auth),
) -> dict[str, Any]:
    db: Database = request.app.state.db
    orchestrator: MonitorOrchestrator = request.app.state.orchestrator
    # Naming a cluster marks it known by default unless explicitly overridden
    is_known = payload.is_known
    if is_known is None and payload.name is not None:
        is_known = True
    updated = db.update_person(
        person_id,
        name=payload.name,
        role=payload.role,
        is_known=is_known,
    )
    if not updated:
        raise HTTPException(status_code=404, detail="未找到该人物")
    orchestrator.events.publish("person_update", {"person_id": person_id})
    return updated


@app.post("/api/people/persons/{person_id}/faces")
def upload_person_face(
    person_id: int,
    payload: FaceUploadRequest,
    request: Request,
    _: str = Depends(require_auth),
) -> dict[str, Any]:
    db: Database = request.app.state.db
    reid: PersonRecognitionEngine = request.app.state.reid
    orchestrator: MonitorOrchestrator = request.app.state.orchestrator
    if not db.get_person(person_id):
        raise HTTPException(status_code=404, detail="未找到该人物")
    raw_bytes = _decode_base64_image(payload.image_base64)
    try:
        res = reid.save_uploaded_avatar_and_face(person_id, raw_bytes, source="manual_upload")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    db.update_person(person_id, is_known=True)
    orchestrator.events.publish("person_update", {"person_id": person_id})
    return res


@app.post("/api/people/persons/{person_id}/presence")
def update_person_presence(
    person_id: int,
    payload: PresencePatchRequest,
    request: Request,
    _: str = Depends(require_auth),
) -> dict[str, Any]:
    db: Database = request.app.state.db
    orchestrator: MonitorOrchestrator = request.app.state.orchestrator
    updated = db.set_person_presence_manual(person_id, payload.status)
    if not updated:
        raise HTTPException(status_code=404, detail="未找到该人物")
    orchestrator.events.publish("person_update", {"person_id": person_id})
    return updated


@app.post("/api/people/persons/merge")
def merge_persons_endpoint(
    payload: PersonMergeRequest,
    request: Request,
    _: str = Depends(require_auth),
) -> dict[str, Any]:
    db: Database = request.app.state.db
    orchestrator: MonitorOrchestrator = request.app.state.orchestrator
    merged = db.merge_persons(payload.source_id, payload.target_id)
    if not merged:
        raise HTTPException(status_code=404, detail="源人物或目标人物不存在")
    orchestrator.events.publish("person_update", {"person_id": payload.target_id})
    return merged


@app.delete("/api/people/persons/{person_id}")
def delete_person_endpoint(
    person_id: int,
    request: Request,
    _: str = Depends(require_auth),
) -> dict[str, bool]:
    db: Database = request.app.state.db
    settings = request.app.state.settings
    orchestrator: MonitorOrchestrator = request.app.state.orchestrator
    if not db.get_person(person_id):
        raise HTTPException(status_code=404, detail="未找到该人物")
    rel_paths = db.delete_person(person_id)
    persons_root = settings.persons_path.resolve()
    for rp in rel_paths:
        abs_p = (settings.data_path / rp).resolve()
        if abs_p.is_relative_to(persons_root) and abs_p.is_file():
            abs_p.unlink(missing_ok=True)
    orchestrator.events.publish("person_update", {"person_id": person_id})
    return {"deleted": True}


@app.patch("/api/people/events/{event_id}")
def patch_door_event_endpoint(
    event_id: int,
    payload: DoorEventPatchRequest,
    request: Request,
    _: str = Depends(require_auth),
) -> dict[str, Any]:
    db: Database = request.app.state.db
    orchestrator: MonitorOrchestrator = request.app.state.orchestrator
    updated = db.update_door_event_direction(event_id, payload.direction)
    if not updated:
        raise HTTPException(status_code=404, detail="未找到该出入记录")
    orchestrator.events.publish("person_update", {"person_id": updated["person_id"], "event_id": event_id})
    return updated


@app.delete("/api/people/events/{event_id}")
def delete_door_event_endpoint(
    event_id: int,
    request: Request,
    _: str = Depends(require_auth),
) -> dict[str, bool]:
    db: Database = request.app.state.db
    settings = request.app.state.settings
    orchestrator: MonitorOrchestrator = request.app.state.orchestrator
    res = db.delete_door_event(event_id)
    if not res:
        raise HTTPException(status_code=404, detail="未找到该出入记录")
    person_id, rel_paths = res
    persons_root = settings.persons_path.resolve()
    for rp in rel_paths:
        abs_p = (settings.data_path / rp).resolve()
        if abs_p.is_relative_to(persons_root) and abs_p.is_file():
            abs_p.unlink(missing_ok=True)
    orchestrator.events.publish("person_update", {"person_id": person_id, "event_id": event_id})
    return {"deleted": True}


@app.post("/api/people/backfill")
def start_door_backfill_endpoint(
    payload: DoorBackfillRequest,
    request: Request,
    _: str = Depends(require_auth),
) -> dict[str, Any]:
    orchestrator: MonitorOrchestrator = request.app.state.orchestrator
    if not orchestrator.door_worker:
        raise HTTPException(status_code=503, detail="大门分析引擎未启用")
    target_date = payload.date or _today_str()
    try:
        return orchestrator.door_worker.start_door_backfill(
            target_date,
            start_hhmm=payload.start_time,
            end_hhmm=payload.end_time,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post("/api/people/backfill/stop")
def stop_door_backfill_endpoint(
    request: Request,
    _: str = Depends(require_auth),
) -> dict[str, Any]:
    orchestrator: MonitorOrchestrator = request.app.state.orchestrator
    if not orchestrator.door_worker:
        raise HTTPException(status_code=503, detail="大门分析引擎未启用")
    return orchestrator.door_worker.stop_door_backfill()


@app.get("/api/people/images/{subpath:path}")
def get_person_image(
    subpath: str,
    request: Request,
    _: str = Depends(require_auth),
) -> FileResponse:
    settings = request.app.state.settings
    clean = subpath.lstrip("/")
    if clean.startswith("persons/"):
        clean = clean[len("persons/") :]
    abs_path = (settings.persons_path / clean).resolve()
    root_resolved = settings.persons_path.resolve()
    if not abs_path.is_relative_to(root_resolved) or not abs_path.is_file():
        raise HTTPException(status_code=404, detail="图片不存在")
    return FileResponse(str(abs_path), media_type="image/jpeg")


# ------------------------------------------------------------------
# Visual Safety Alerts (Fire/Smoke, Fall, Trophy Rack, Desk Drop)
# ------------------------------------------------------------------
def _safety_config_response(db: Database, settings) -> dict[str, Any]:
    cfg = db.get_safety_config()
    cfg["env_defaults"] = {
        "bark_server_url": settings.bark_server_url,
        "bark_device_key_set": bool((settings.bark_device_key or "").strip()),
        "bark_group": settings.bark_group,
        "bark_ttl": settings.bark_ttl,
        "webhook_url_set": bool((settings.webhook_url or "").strip()),
        "public_base_url": settings.public_base_url,
    }
    return cfg


@app.get("/api/safety/overview")
def safety_overview(
    request: Request,
    date: str | None = Query(default=None),
    channel_id: int | None = Query(default=None),
    alert_type: str | None = Query(default=None),
    status_filter: str | None = Query(default=None, alias="status"),
    limit: int = Query(default=200, ge=1, le=500),
    _: str = Depends(require_auth),
) -> dict[str, Any]:
    db: Database = request.app.state.db
    settings = request.app.state.settings
    safety_worker: SafetyMonitorWorker = request.app.state.safety_worker
    target_date = date or _today_str()
    alerts = db.list_safety_alerts(
        date_str=target_date,
        channel_id=channel_id,
        alert_type=alert_type or None,
        status=status_filter or None,
        limit=limit,
    )
    return {
        "date": target_date,
        "today_total": db.count_safety_alerts(target_date),
        "today_open": db.count_safety_alerts(target_date, only_open=True),
        "alerts": alerts,
        "config": _safety_config_response(db, settings),
        "status": safety_worker.get_status(),
    }


@app.get("/api/safety/config")
def get_safety_config_endpoint(
    request: Request,
    _: str = Depends(require_auth),
) -> dict[str, Any]:
    return _safety_config_response(request.app.state.db, request.app.state.settings)


@app.put("/api/safety/config")
def put_safety_config_endpoint(
    payload: SafetyConfigUpdateRequest,
    request: Request,
    _: str = Depends(require_auth),
) -> dict[str, Any]:
    db: Database = request.app.state.db
    settings = request.app.state.settings
    safety_worker: SafetyMonitorWorker = request.app.state.safety_worker
    patch = payload.model_dump(exclude_none=True)
    db.save_safety_config(patch)
    safety_worker.reload_config()
    return _safety_config_response(db, settings)


@app.post("/api/safety/test-notify")
async def test_safety_notify_endpoint(
    payload: SafetyTestNotifyRequest,
    request: Request,
    _: str = Depends(require_auth),
) -> dict[str, Any]:
    db: Database = request.app.state.db
    notifier: AlertNotifier = request.app.state.notifier
    cfg = db.get_safety_config()
    cfg.update(payload.model_dump(exclude_none=True))
    return await asyncio.to_thread(notifier.send_test, cfg)


@app.post("/api/safety/reset-baseline/{channel_id}")
def reset_safety_baseline_endpoint(
    channel_id: int,
    request: Request,
    _: str = Depends(require_auth),
) -> dict[str, Any]:
    _validate_channel_id(channel_id, request.app.state.settings)
    request.app.state.safety_worker.reset_baseline(channel_id)
    return {"ok": True, "channel_id": channel_id}


@app.get("/api/safety/alerts/{alert_id}")
def get_safety_alert_endpoint(
    alert_id: int,
    request: Request,
    _: str = Depends(require_auth),
) -> dict[str, Any]:
    alert = request.app.state.db.get_safety_alert(alert_id)
    if not alert:
        raise HTTPException(status_code=404, detail="未找到该条预警记录")
    return alert


@app.patch("/api/safety/alerts/{alert_id}")
def patch_safety_alert_endpoint(
    alert_id: int,
    payload: SafetyAlertPatchRequest,
    request: Request,
    _: str = Depends(require_auth),
) -> dict[str, Any]:
    db: Database = request.app.state.db
    orchestrator: MonitorOrchestrator = request.app.state.orchestrator
    updated = db.update_safety_alert_status(alert_id, payload.status)
    if not updated:
        raise HTTPException(status_code=404, detail="未找到该预警记录")
    orchestrator.events.publish("safety_alert_update", updated)
    return updated


@app.delete("/api/safety/alerts/{alert_id}")
def delete_safety_alert_endpoint(
    alert_id: int,
    request: Request,
    _: str = Depends(require_auth),
) -> dict[str, bool]:
    db: Database = request.app.state.db
    settings = request.app.state.settings
    orchestrator: MonitorOrchestrator = request.app.state.orchestrator
    snap = db.delete_safety_alert(alert_id)
    if snap is None:
        raise HTTPException(status_code=404, detail="未找到该预警记录")
    if snap:
        abs_p = (settings.data_path / snap).resolve()
        alerts_root = settings.alerts_path.resolve()
        if abs_p.is_relative_to(alerts_root) and abs_p.is_file():
            abs_p.unlink(missing_ok=True)
    orchestrator.events.publish("safety_alert_update", {"id": alert_id, "deleted": True})
    return {"deleted": True}


@app.get("/api/safety/alerts/{alert_id}/image.jpg")
def get_safety_alert_image(
    alert_id: int,
    request: Request,
    exp: int | None = Query(default=None),
    token: str | None = Query(default=None),
    user: str | None = Depends(get_current_user),
) -> FileResponse:
    settings = request.app.state.settings
    authorized = bool(user)
    if not authorized and exp is not None and token:
        secret = settings.resolve_session_secret()
        authorized = verify_alert_image_token(alert_id, exp, token, secret)
    if not authorized:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="未授权访问告警抓图")

    alert = request.app.state.db.get_safety_alert(alert_id)
    if not alert or not alert.get("snapshot_path"):
        raise HTTPException(status_code=404, detail="告警抓图不存在")
    abs_path = (settings.data_path / alert["snapshot_path"]).resolve()
    alerts_root = settings.alerts_path.resolve()
    if not abs_path.is_relative_to(alerts_root) or not abs_path.is_file():
        raise HTTPException(status_code=404, detail="告警抓图文件不存在")
    return FileResponse(str(abs_path), media_type="image/jpeg")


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
