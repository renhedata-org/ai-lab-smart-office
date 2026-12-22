"""Background workers: occupancy polling, live RTSP audio ASR, backfill jobs, and SSE bus."""

from __future__ import annotations

import asyncio
import logging
import re
import subprocess
import statistics
import threading
import time
import uuid
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .asr import ASREngine, normalize_speech_pcm
from .config import Settings
from .db import Database
from .entrance import EntranceMonitorWorker
from .nvr import AUDIO_FILTER_CHAIN, NVRClient, parse_nvr_timestamp
from .reid import PersonRecognitionEngine
from .summarizer import DailySummarizer
from .vision import PeopleDetector

logger = logging.getLogger(__name__)

_RTSP_CRED_RE = re.compile(r"rtsp://[^@\s]+@")

# Detector runs at this floor so per-channel thresholds can be re-applied without re-inference.
DETECTION_FLOOR_CONF = 0.15
COUNT_SMOOTHING_POLLS = 3


def _redact_creds(text: str) -> str:
    return _RTSP_CRED_RE.sub("rtsp://***@", text or "")


def _point_in_polygon(x: float, y: float, poly: list[list[float]]) -> bool:
    """Even-odd ray casting test on a normalized [[x, y], ...] polygon."""
    inside = False
    n = len(poly)
    j = n - 1
    for i in range(n):
        xi, yi = float(poly[i][0]), float(poly[i][1])
        xj, yj = float(poly[j][0]), float(poly[j][1])
        if (yi > y) != (yj > y):
            x_cross = xi + (y - yi) * (xj - xi) / (yj - yi)
            if x < x_cross:
                inside = not inside
        j = i
    return inside


def split_detection_boxes(
    boxes: list[dict[str, Any]],
    min_conf: float,
    ignore_zones: list[list[list[float]]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return (counted, ignored): boxes >= min_conf, split by whether their center is in an ignore zone."""
    counted: list[dict[str, Any]] = []
    ignored: list[dict[str, Any]] = []
    for box in boxes:
        if float(box.get("conf", 0.0)) < min_conf:
            continue
        cx = 0.5 * (box["x1"] + box["x2"])
        cy = 0.5 * (box["y1"] + box["y2"])
        if any(len(zone) >= 3 and _point_in_polygon(cx, cy, zone) for zone in ignore_zones):
            ignored.append(box)
        else:
            counted.append(box)
    return counted, ignored


class EventBus:
    """Thread-safe SSE fan-out hub bridging worker threads and async HTTP responses."""

    def __init__(self) -> None:
        self._loop: asyncio.AbstractEventLoop | None = None
        self._lock = threading.Lock()
        self._subscribers: set[asyncio.Queue] = set()

    def attach_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    def subscribe(self) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=100)
        with self._lock:
            self._subscribers.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue) -> None:
        with self._lock:
            self._subscribers.discard(q)

    def publish(self, event_type: str, data: dict[str, Any]) -> None:
        if self._loop is None or self._loop.is_closed():
            return
        msg = {"event": event_type, "data": data}
        with self._lock:
            subs = list(self._subscribers)
        for q in subs:
            self._loop.call_soon_threadsafe(self._try_put, q, msg)

    @staticmethod
    def _try_put(q: asyncio.Queue, msg: dict[str, Any]) -> None:
        if q.full():
            try:
                q.get_nowait()
            except asyncio.QueueEmpty:
                pass
        try:
            q.put_nowait(msg)
        except asyncio.QueueFull:
            pass


def _try_put_static_unused():
    pass


class _AudioRingBuffer:
    """Bounded PCM ring buffer indexed by cumulative monotonic sample offset."""

    def __init__(self, max_samples: int = 16000 * 90) -> None:
        self.max_samples = max_samples
        self.total_samples = 0
        self._base_sample = 0
        self._chunks: deque[np.ndarray] = deque()

    def append(self, chunk: np.ndarray) -> None:
        arr = np.ascontiguousarray(chunk, dtype=np.float32)
        if arr.size == 0:
            return
        self._chunks.append(arr)
        self.total_samples += arr.size
        while self.total_samples - self._base_sample > self.max_samples and len(self._chunks) > 1:
            head = self._chunks.popleft()
            self._base_sample += head.size

    def slice_range(self, start_sample: int, end_sample: int) -> np.ndarray:
        lo = max(self._base_sample, int(start_sample))
        hi = min(self.total_samples, int(end_sample))
        if hi <= lo:
            return np.empty(0, dtype=np.float32)
        parts: list[np.ndarray] = []
        cursor = self._base_sample
        for chunk in self._chunks:
            c_end = cursor + chunk.size
            if c_end <= lo:
                cursor = c_end
                continue
            if cursor >= hi:
                break
            s_off = max(0, lo - cursor)
            e_off = min(chunk.size, hi - cursor)
            if e_off > s_off:
                parts.append(chunk[s_off:e_off])
            cursor = c_end
        if not parts:
            return np.empty(0, dtype=np.float32)
        return parts[0].copy() if len(parts) == 1 else np.concatenate(parts)


@dataclass
class _PendingSpeechJob:
    channel_id: int
    channel_name: str
    start_dt: datetime
    end_dt: datetime
    duration_sec: float
    samples: np.ndarray
    raw_rms: float
    enqueued_mono: float
    source: str = "live"


class MonitorOrchestrator:
    """Coordinates NVR snapshot counting, live RTSP audio transcription, backfill, and AI summaries."""

    OPEN_OFFICE_CHANNELS = frozenset({1, 2, 3, 4, 6, 7, 8})
    CROSS_CHANNEL_HOLD_SEC = 1.8

    def __init__(
        self,
        settings: Settings,
        db: Database,
        nvr: NVRClient,
        detector: PeopleDetector,
        asr: ASREngine,
        summarizer: DailySummarizer,
        reid: PersonRecognitionEngine | None = None,
        safety_worker: Any | None = None,
    ) -> None:
        self.settings = settings
        self.db = db
        self.nvr = nvr
        self.detector = detector
        self.asr = asr
        self.summarizer = summarizer
        self.reid = reid
        self.safety_worker = safety_worker
        self.events = EventBus()
        self.door_worker = (
            EntranceMonitorWorker(settings, db, nvr, detector, reid, self.events)
            if reid is not None
            else None
        )
        self._poll_counter = 0
        self._last_day_reset = ""

        self._stop_event = threading.Event()
        self._poll_trigger = threading.Event()
        self._poll_lock = threading.Lock()

        # In-memory snapshot & detection cache
        self._cache_lock = threading.Lock()
        self.latest_snapshots: dict[int, bytes] = {}
        self.latest_detections: dict[int, dict[str, Any]] = {}
        # Last COUNT_SMOOTHING_POLLS raw (floor-conf) frames per channel, newest last
        self._raw_history: dict[int, deque[dict[str, Any]]] = {}
        self.latest_poll_at: str = ""
        self.channel_errors: dict[int, str] = {}

        # Live audio worker registry: channel_id -> (stop_event, thread)
        self._audio_lock = threading.Lock()
        self._audio_workers: dict[int, tuple[threading.Event, threading.Thread]] = {}
        self.audio_status: dict[int, dict[str, Any]] = {
            ch: {"state": "stopped", "last_audio_at": "", "last_error": ""}
            for ch in settings.channel_ids
        }

        # Active backfill tracking
        self._backfill_lock = threading.Lock()
        self._backfill_stops: dict[str, threading.Event] = {}

        self._occupancy_thread: threading.Thread | None = None
        self._scheduler_thread: threading.Thread | None = None
        self._asr_queue_lock = threading.Lock()
        self._pending_speech: list[_PendingSpeechJob] = []
        self._recent_speech_winners: list[tuple[int, float, float, float, float]] = []
        self._asr_executor: ThreadPoolExecutor | None = None
        self._asr_coord_thread: threading.Thread | None = None

    def start(self, loop: asyncio.AbstractEventLoop) -> None:
        self.events.attach_loop(loop)
        self._stop_event.clear()

        self._occupancy_thread = threading.Thread(
            target=self._occupancy_loop, name="occupancy-poller", daemon=True
        )
        self._occupancy_thread.start()

        self._scheduler_thread = threading.Thread(
            target=self._scheduler_loop, name="summary-scheduler", daemon=True
        )
        self._scheduler_thread.start()

        if self.settings.audio_live_enabled and self.asr.loaded:
            self._asr_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="asr-http")
            self._asr_coord_thread = threading.Thread(
                target=self._asr_coordinator_loop, name="asr-coordinator", daemon=True
            )
            self._asr_coord_thread.start()
            self.sync_audio_workers()

        if self.door_worker:
            self.door_worker.start()

        if self.safety_worker:
            self.safety_worker.start()

    def stop(self) -> None:
        self._stop_event.set()
        self._poll_trigger.set()

        if self.safety_worker:
            self.safety_worker.stop()

        if self.door_worker:
            self.door_worker.stop()

        with self._audio_lock:
            for ch, (ev, _) in list(self._audio_workers.items()):
                ev.set()
            workers = list(self._audio_workers.values())
            self._audio_workers.clear()

        for _, th in workers:
            th.join(timeout=4)

        with self._backfill_lock:
            for ev in self._backfill_stops.values():
                ev.set()

        if self._asr_coord_thread:
            self._asr_coord_thread.join(timeout=3)
        if self._asr_executor:
            self._asr_executor.shutdown(wait=False, cancel_futures=True)
            self._asr_executor = None
        if self._occupancy_thread:
            self._occupancy_thread.join(timeout=4)
        if self._scheduler_thread:
            self._scheduler_thread.join(timeout=4)

    # ------------------------------------------------------------------
    # Per-channel detection filtering (ignore zones, min confidence, smoothing)
    # ------------------------------------------------------------------
    def effective_min_conf(self, channel: dict[str, Any]) -> float:
        """Channel min-confidence override, or the global YOLO_CONF default."""
        override = channel.get("min_conf")
        return float(override) if override is not None else float(self.settings.yolo_conf)

    def _stale_after_sec(self) -> float:
        return 3.0 * float(self.settings.poll_interval_seconds)

    @staticmethod
    def _empty_detection(sampled_at: str, error: str) -> dict[str, Any]:
        return {
            "count": 0,
            "raw_count": 0,
            "boxes": [],
            "ignored_boxes": [],
            "inference_ms": 0,
            "sampled_at": sampled_at,
            "error": error,
            "width": 0,
            "height": 0,
        }

    def _build_channel_detection_locked(
        self, channel: dict[str, Any], history: deque[dict[str, Any]]
    ) -> dict[str, Any]:
        """Filter cached raw frames under the channel's current settings. Caller holds _cache_lock."""
        min_conf = self.effective_min_conf(channel)
        zones = channel.get("ignore_zones") or []
        latest = history[-1]
        counts: list[int] = []
        boxes: list[dict[str, Any]] = []
        ignored: list[dict[str, Any]] = []
        for frame in history:
            counted, frame_ignored = split_detection_boxes(frame["boxes"], min_conf, zones)
            counts.append(len(counted))
            if frame is latest:
                boxes, ignored = counted, frame_ignored
        return {
            "count": int(statistics.median_low(counts)),
            "raw_count": len(boxes),
            "boxes": boxes,
            "ignored_boxes": ignored,
            "inference_ms": latest["inference_ms"],
            "sampled_at": latest["sampled_at"],
            "error": "",
            "width": latest["width"],
            "height": latest["height"],
        }

    def refilter_channel(self, channel_id: int) -> dict[str, Any] | None:
        """Re-apply current channel settings to cached raw detections; returns the updated detection."""
        channel = self.db.get_channel(channel_id)
        if not channel:
            return None
        with self._cache_lock:
            history = self._raw_history.get(channel_id)
            current = self.latest_detections.get(channel_id)
            if not history:
                return dict(current) if current else None
            det = self._build_channel_detection_locked(channel, history)
            if current and current.get("error"):
                det["error"] = current["error"]
            self.latest_detections[channel_id] = det
        return dict(det)

    def _record_channel_failure(
        self, channel: dict[str, Any], sampled_at: str, error: str, now_mono: float
    ) -> dict[str, Any]:
        """Keep the last smoothed count only while it is fresh; otherwise report 0 with the error."""
        ch = channel["channel_id"]
        with self._cache_lock:
            history = self._raw_history.get(ch)
            if history and (now_mono - history[-1]["mono"]) < self._stale_after_sec():
                det = self._build_channel_detection_locked(channel, history)
                det["error"] = error
            else:
                self._raw_history.pop(ch, None)
                det = self._empty_detection(sampled_at, error)
            self.latest_detections[ch] = det
            self.channel_errors[ch] = error
        return det

    # ------------------------------------------------------------------
    # Occupancy polling
    # ------------------------------------------------------------------
    def _occupancy_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                self.poll_occupancy_once()
            except Exception as exc:
                logger.exception("Occupancy poll error: %s", exc)
            self._poll_trigger.wait(timeout=self.settings.poll_interval_seconds)
            self._poll_trigger.clear()

    def trigger_poll_now(self) -> dict[str, Any]:
        return self.poll_occupancy_once()

    def _identify_zone_people(
        self,
        *,
        bgr: np.ndarray,
        boxes: list[dict[str, Any]],
        channel: dict[str, Any],
        date_str: str,
        sampled_at: str,
        door_cfg: dict[str, Any],
    ) -> None:
        """Identify known / today's arrived people inside office zones (Scheme B)."""
        ch = channel["channel_id"]
        for box in boxes:
            feat = self.reid.extract_from_person_box(bgr, box)
            ident = self.reid.identify_zone_person(
                date_str=date_str,
                face_vec=feat["face_vec"],
                face_score=feat["face_score"],
                body_vec=feat["body_vec"],
                door_config=door_cfg,
            )
            if ident:
                box["person_id"] = ident["person_id"]
                box["person_name"] = ident["person_name"]
                self.db.record_zone_sighting(
                    person_id=ident["person_id"],
                    person_name=ident["person_name"],
                    channel_id=ch,
                    channel_name=channel.get("name", f"通道 D{ch}"),
                    zone=channel.get("zone", "办公区"),
                    date_str=date_str,
                    seen_at=sampled_at,
                    match_method=ident["match_method"],
                    match_score=ident["match_score"],
                    bbox=box,
                )

    @staticmethod
    def _carry_over_names(boxes: list[dict[str, Any]], prev_boxes: list[dict[str, Any]]) -> None:
        """Preserve previous recognized names on non-ReID poll ticks if boxes overlap."""
        named_prev = [pb for pb in prev_boxes if pb.get("person_name")]
        if not named_prev:
            return
        for box in boxes:
            b_cx = 0.5 * (box["x1"] + box["x2"])
            b_cy = 0.5 * (box["y1"] + box["y2"])
            for pb in named_prev:
                p_cx = 0.5 * (pb["x1"] + pb["x2"])
                p_cy = 0.5 * (pb["y1"] + pb["y2"])
                if abs(b_cx - p_cx) <= 0.08 and abs(b_cy - p_cy) <= 0.08:
                    box["person_id"] = pb["person_id"]
                    box["person_name"] = pb["person_name"]
                    break

    def poll_occupancy_once(self) -> dict[str, Any]:
        with self._poll_lock:
            channels = self.db.list_channels()
            channel_ids = [c["channel_id"] for c in channels]

            snapshots: dict[int, bytes] = {}
            fetch_errors: dict[int, str] = {}

            def _fetch(ch: int) -> tuple[int, bytes | None, str]:
                try:
                    return ch, self.nvr.fetch_snapshot(ch), ""
                except Exception as exc:
                    return ch, None, str(exc)

            with ThreadPoolExecutor(max_workers=4) as pool:
                for ch, jpg, err in pool.map(_fetch, channel_ids):
                    if jpg is not None:
                        snapshots[ch] = jpg
                    else:
                        fetch_errors[ch] = err

            now_dt = datetime.now(self.settings.tz)
            sampled_at = now_dt.isoformat(timespec="seconds")
            date_str = now_dt.strftime("%Y-%m-%d")

            if self._last_day_reset != date_str:
                try:
                    self.db.reset_stale_presence(date_str)
                except Exception as exc:
                    logger.warning("Reset stale presence failed: %s", exc)
                self._last_day_reset = date_str

            self._poll_counter += 1
            run_zone_reid = (
                self.reid is not None
                and self.settings.zone_reid_interval_polls > 0
                and (self._poll_counter % self.settings.zone_reid_interval_polls == 1)
            )
            door_cfg = self.db.get_door_config() if run_zone_reid else {}
            zone_channels = set(door_cfg.get("zone_channels") or [])

            channel_counts: dict[str, int] = {}
            detections: dict[str, Any] = {}
            total_count = 0

            for channel in channels:
                ch = channel["channel_id"]
                jpg = snapshots.get(ch)
                now_mono = time.monotonic()
                if jpg is None:
                    det = self._record_channel_failure(
                        channel, sampled_at, fetch_errors.get(ch) or "抓图失败", now_mono
                    )
                else:
                    try:
                        bgr = cv2.imdecode(np.frombuffer(jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
                        if bgr is None:
                            raise ValueError("Failed to decode JPEG image")
                        min_conf = self.effective_min_conf(channel)
                        raw = self.detector.detect_bgr(bgr, conf=min(DETECTION_FLOOR_CONF, min_conf))
                        frame = {
                            "boxes": raw["boxes"],
                            "inference_ms": raw["inference_ms"],
                            "width": raw["width"],
                            "height": raw["height"],
                            "sampled_at": sampled_at,
                            "mono": now_mono,
                        }
                        counted, _ = split_detection_boxes(
                            frame["boxes"], min_conf, channel.get("ignore_zones") or []
                        )
                        if run_zone_reid and ch in zone_channels:
                            if counted:
                                try:
                                    self._identify_zone_people(
                                        bgr=bgr,
                                        boxes=counted,
                                        channel=channel,
                                        date_str=date_str,
                                        sampled_at=sampled_at,
                                        door_cfg=door_cfg,
                                    )
                                except Exception as exc:
                                    logger.warning("Zone Re-ID failed on D%s: %s", ch, exc)
                        elif counted:
                            with self._cache_lock:
                                prev_hist = self._raw_history.get(ch)
                                prev_boxes = list(prev_hist[-1]["boxes"]) if prev_hist else []
                            self._carry_over_names(counted, prev_boxes)

                        with self._cache_lock:
                            hist = self._raw_history.get(ch)
                            if hist is None or (
                                hist and (now_mono - hist[-1]["mono"]) >= self._stale_after_sec()
                            ):
                                hist = deque(maxlen=COUNT_SMOOTHING_POLLS)
                                self._raw_history[ch] = hist
                            hist.append(frame)
                            det = self._build_channel_detection_locked(channel, hist)
                            self.latest_snapshots[ch] = jpg
                            self.latest_detections[ch] = det
                            self.channel_errors[ch] = ""
                    except Exception as exc:
                        with self._cache_lock:
                            self.latest_snapshots[ch] = jpg
                        det = self._record_channel_failure(channel, sampled_at, str(exc), now_mono)

                channel_counts[str(ch)] = det["count"]
                detections[str(ch)] = det
                if channel["count_enabled"]:
                    total_count += det["count"]

            with self._cache_lock:
                self.latest_poll_at = sampled_at

            sample_id = self.db.insert_occupancy_sample(
                sampled_at=sampled_at,
                date_str=date_str,
                total_count=total_count,
                channel_counts=channel_counts,
                detections=detections,
            )

            payload = {
                "sampled_at": sampled_at,
                "date_str": date_str,
                "total_count": total_count,
                "channel_counts": channel_counts,
                "sample": {
                    "id": sample_id,
                    "sampled_at": sampled_at,
                    "date_str": date_str,
                    "total_count": total_count,
                    "channel_counts": channel_counts,
                },
                "channels": [
                    {
                        "channel_id": int(ch_key),
                        "count": det["count"],
                        "raw_count": det["raw_count"],
                        "boxes": det["boxes"],
                        "ignored_boxes": det["ignored_boxes"],
                        "inference_ms": det["inference_ms"],
                        "vision_error": det["error"],
                        "sampled_at": det["sampled_at"],
                    }
                    for ch_key, det in detections.items()
                ],
            }
            self.events.publish("occupancy", payload)
            return payload

    def get_snapshot(self, channel_id: int, live: bool = False) -> bytes:
        if not live:
            with self._cache_lock:
                cached = self.latest_snapshots.get(channel_id)
            if cached:
                return cached
        jpg = self.nvr.fetch_snapshot(channel_id)
        with self._cache_lock:
            self.latest_snapshots[channel_id] = jpg
        return jpg

    def get_live_channel_state(self) -> dict[int, dict[str, Any]]:
        with self._cache_lock:
            dets = {k: dict(v) for k, v in self.latest_detections.items()}
            errs = dict(self.channel_errors)
            poll_at = self.latest_poll_at
            has_snapshot = set(self.latest_snapshots)
        out: dict[int, dict[str, Any]] = {}
        for ch in self.settings.channel_ids:
            det = dets.get(ch) or self._empty_detection(poll_at, errs.get(ch, ""))
            audio = self.audio_status.get(ch) or {"state": "stopped", "last_audio_at": "", "last_error": ""}
            out[ch] = {
                "detection": det,
                "audio": dict(audio),
                "has_snapshot": ch in has_snapshot,
                "last_poll_at": poll_at,
            }
        return out

    # ------------------------------------------------------------------
    # Live RTSP audio ASR workers
    # ------------------------------------------------------------------
    def sync_audio_workers(self) -> None:
        """Ensure live audio workers match current DB channel audio_enabled flags."""
        if not self.settings.audio_live_enabled or not self.asr.loaded or self._stop_event.is_set():
            return

        channels = self.db.list_channels()
        desired_on = {c["channel_id"] for c in channels if c["audio_enabled"]}

        with self._audio_lock:
            # Stop disabled channels
            for ch in list(self._audio_workers.keys()):
                if ch not in desired_on:
                    ev, th = self._audio_workers.pop(ch)
                    ev.set()
                    self.audio_status[ch] = {
                        "state": "stopped",
                        "last_audio_at": self.audio_status.get(ch, {}).get("last_audio_at", ""),
                        "last_error": "",
                    }
                    logger.info("Stopped live audio worker for D%s", ch)

            # Start newly enabled channels with 0.5s stagger
            to_start = [ch for ch in sorted(desired_on) if ch not in self._audio_workers]

        for idx, ch in enumerate(to_start):
            if self._stop_event.is_set():
                break
            if idx > 0:
                time.sleep(0.5)
            with self._audio_lock:
                if ch in self._audio_workers:
                    continue
                ev = threading.Event()
                th = threading.Thread(
                    target=self._audio_worker_loop,
                    args=(ch, ev),
                    name=f"audio-d{ch}",
                    daemon=True,
                )
                self._audio_workers[ch] = (ev, th)
                self.audio_status[ch] = {
                    "state": "connecting",
                    "last_audio_at": self.audio_status.get(ch, {}).get("last_audio_at", ""),
                    "last_error": "",
                }
                th.start()

    def _audio_worker_loop(self, channel_id: int, ch_stop: threading.Event) -> None:
        backoff = 2.0
        chunk_samples = 512
        chunk_bytes = chunk_samples * 4

        while not self._stop_event.is_set() and not ch_stop.is_set():
            rtsp_url = self.nvr.build_live_rtsp_url(channel_id, substream=True)
            cmd = [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-rtsp_transport",
                "tcp",
                "-timeout",
                "10000000",
                "-i",
                rtsp_url,
                "-vn",
                "-af",
                AUDIO_FILTER_CHAIN,
                "-ar",
                "16000",
                "-ac",
                "1",
                "-f",
                "f32le",
                "pipe:1",
            ]
            proc: subprocess.Popen | None = None
            try:
                proc = subprocess.Popen(
                    cmd,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                )
                vad = self.asr.create_vad()
                self.audio_status[channel_id] = {
                    "state": "listening",
                    "last_audio_at": self.audio_status.get(channel_id, {}).get("last_audio_at", ""),
                    "last_error": "",
                }
                backoff = 2.0

                assert proc.stdout is not None
                ring = _AudioRingBuffer(max_samples=16000 * 90)
                rec_chunks: list[np.ndarray] = []
                rec_samples = 0
                rec_speech_sec = 0.0
                rec_start_dt = datetime.now(self.settings.tz)
                seg_limit_samples = self.settings.recording_segment_seconds * 16000
                pad_pre = int(0.30 * 16000)
                pad_post = int(0.35 * 16000)
                ch_info = self.db.get_channel(channel_id)
                ch_name = ch_info["name"] if ch_info else f"通道 D{channel_id}"

                while not self._stop_event.is_set() and not ch_stop.is_set():
                    buf = proc.stdout.read(chunk_bytes)
                    if not buf or len(buf) < chunk_bytes:
                        break
                    samples = np.frombuffer(buf, dtype=np.float32)
                    if not np.all(np.isfinite(samples)) or float(np.max(np.abs(samples))) > 1.5:
                        continue
                    clean_chunk = np.ascontiguousarray(samples, dtype=np.float32)
                    ring.append(clean_chunk)
                    vad_chunk = np.ascontiguousarray(
                        np.clip(clean_chunk * self.asr.vad_gain, -0.95, 0.95),
                        dtype=np.float32,
                    )
                    vad.accept_waveform(vad_chunk)
                    now_rec_dt = datetime.now(self.settings.tz)

                    if self.settings.recordings_enabled:
                        if rec_chunks and now_rec_dt.strftime("%Y-%m-%d") != rec_start_dt.strftime("%Y-%m-%d"):
                            if not self.settings.audio_skip_silent_recordings or rec_speech_sec >= 0.8:
                                self._flush_continuous_async(
                                    channel_id, rec_start_dt, now_rec_dt, rec_chunks, source="live"
                                )
                            rec_chunks = []
                            rec_samples = 0
                            rec_speech_sec = 0.0
                            rec_start_dt = now_rec_dt
                        rec_chunks.append(clean_chunk.copy())
                        rec_samples += clean_chunk.size
                        if rec_samples >= seg_limit_samples:
                            if not self.settings.audio_skip_silent_recordings or rec_speech_sec >= 0.8:
                                self._flush_continuous_async(
                                    channel_id, rec_start_dt, now_rec_dt, rec_chunks, source="live"
                                )
                            rec_chunks = []
                            rec_samples = 0
                            rec_speech_sec = 0.0
                            rec_start_dt = now_rec_dt

                    while not vad.empty():
                        seg = vad.front
                        vad.pop()
                        seg_raw_len = len(seg.samples)
                        slice_start = seg.start - pad_pre
                        slice_end = seg.start + seg_raw_len + pad_post
                        clean_slice = ring.slice_range(slice_start, slice_end)
                        if clean_slice.size < int(0.4 * 16000):
                            continue
                        raw_rms = float(np.sqrt(np.mean(np.square(clean_slice, dtype=np.float64))))
                        raw_peak = float(np.max(np.abs(clean_slice)))
                        if not np.isfinite(raw_rms) or raw_rms < self.asr.min_rms or raw_peak < 0.055:
                            continue

                        dur_sec = float(clean_slice.size) / 16000.0
                        tail_lag = max(0.0, float(ring.total_samples - min(ring.total_samples, slice_end)) / 16000.0)
                        end_dt = now_rec_dt - timedelta(seconds=tail_lag)
                        start_dt = end_dt - timedelta(seconds=dur_sec)
                        rec_speech_sec += dur_sec

                        job = _PendingSpeechJob(
                            channel_id=channel_id,
                            channel_name=ch_name,
                            start_dt=start_dt,
                            end_dt=end_dt,
                            duration_sec=dur_sec,
                            samples=clean_slice,
                            raw_rms=raw_rms,
                            enqueued_mono=time.monotonic(),
                            source="live",
                        )
                        with self._asr_queue_lock:
                            if len(self._pending_speech) >= 64:
                                self._pending_speech.pop(0)
                            self._pending_speech.append(job)

                if self.settings.recordings_enabled and rec_chunks:
                    if not self.settings.audio_skip_silent_recordings or rec_speech_sec >= 0.8:
                        self._flush_continuous_recording(
                            channel_id,
                            rec_start_dt,
                            datetime.now(self.settings.tz),
                            rec_chunks,
                            source="live",
                        )

                stderr_msg = ""
                if proc.stderr:
                    try:
                        stderr_msg = proc.stderr.read().decode("utf-8", errors="ignore").strip()
                    except Exception:
                        pass
                if not ch_stop.is_set() and not self._stop_event.is_set():
                    err_text = _redact_creds(stderr_msg) or "RTSP 音频流中断，准备重连"
                    self.audio_status[channel_id] = {
                        "state": "reconnecting",
                        "last_audio_at": self.audio_status.get(channel_id, {}).get("last_audio_at", ""),
                        "last_error": err_text[:200],
                    }
                    logger.warning("Audio stream D%s ended (%s); reconnecting in %.1fs", channel_id, err_text, backoff)
            except Exception as exc:
                if not ch_stop.is_set() and not self._stop_event.is_set():
                    err_clean = _redact_creds(str(exc))
                    self.audio_status[channel_id] = {
                        "state": "reconnecting",
                        "last_audio_at": self.audio_status.get(channel_id, {}).get("last_audio_at", ""),
                        "last_error": err_clean[:200],
                    }
                    logger.warning("Audio worker D%s error: %s", channel_id, err_clean)
            finally:
                if proc is not None and proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        proc.kill()

            if ch_stop.is_set() or self._stop_event.is_set():
                break
            ch_stop.wait(timeout=backoff)
            backoff = min(backoff * 1.8, 30.0)

        self.audio_status[channel_id] = {
            "state": "stopped",
            "last_audio_at": self.audio_status.get(channel_id, {}).get("last_audio_at", ""),
            "last_error": "",
        }

    # ------------------------------------------------------------------
    # Async cross-channel ASR coordinator
    # ------------------------------------------------------------------
    @staticmethod
    def _intervals_overlap(s1: float, e1: float, s2: float, e2: float) -> bool:
        dur_min = max(0.5, min(max(0.1, e1 - s1), max(0.1, e2 - s2)))
        ov = min(e1, e2) - max(s1, s2)
        return (ov / dur_min) >= 0.40 or abs(s1 - s2) <= 1.8

    def _asr_coordinator_loop(self) -> None:
        while not self._stop_event.is_set():
            now_mono = time.monotonic()
            ready: list[_PendingSpeechJob] = []
            with self._asr_queue_lock:
                self._recent_speech_winners = [
                    w for w in self._recent_speech_winners if (now_mono - w[4]) <= 12.0
                ]
                pending_snapshot = list(self._pending_speech)
                still_waiting: list[_PendingSpeechJob] = []
                for job in self._pending_speech:
                    if (now_mono - job.enqueued_mono) >= self.CROSS_CHANNEL_HOLD_SEC:
                        ready.append(job)
                    else:
                        still_waiting.append(job)
                self._pending_speech = still_waiting
                recent_snapshot = list(self._recent_speech_winners)

            for job in ready:
                if self._stop_event.is_set():
                    break
                suppress = False
                if job.channel_id in self.OPEN_OFFICE_CHANNELS:
                    js = job.start_dt.timestamp()
                    je = job.end_dt.timestamp()
                    for other in pending_snapshot:
                        if other is job or other.channel_id == job.channel_id:
                            continue
                        if other.channel_id not in self.OPEN_OFFICE_CHANNELS:
                            continue
                        if self._intervals_overlap(js, je, other.start_dt.timestamp(), other.end_dt.timestamp()):
                            if other.raw_rms > job.raw_rms * 1.10 and job.raw_rms < 0.070:
                                suppress = True
                                break
                    if not suppress:
                        for w_ch, ws, we, w_rms, _ in recent_snapshot:
                            if w_ch == job.channel_id or w_ch not in self.OPEN_OFFICE_CHANNELS:
                                continue
                            if self._intervals_overlap(js, je, ws, we):
                                if w_rms > job.raw_rms * 1.10 and job.raw_rms < 0.070:
                                    suppress = True
                                    break
                if suppress:
                    logger.debug(
                        "Suppressed far-mic echo D%s (rms=%.4f)",
                        job.channel_id,
                        job.raw_rms,
                    )
                    continue

                with self._asr_queue_lock:
                    self._recent_speech_winners.append(
                        (
                            job.channel_id,
                            job.start_dt.timestamp(),
                            job.end_dt.timestamp(),
                            job.raw_rms,
                            now_mono,
                        )
                    )
                if self._asr_executor is not None:
                    self._asr_executor.submit(self._process_speech_job, job)

            self._stop_event.wait(timeout=0.25)

    def _process_speech_job(self, job: _PendingSpeechJob) -> None:
        try:
            result = self.asr.transcribe_samples(job.samples, 16000)
            if not result.text:
                return
            audio_path = self._save_speech_clip(
                job.start_dt.strftime("%Y-%m-%d"), job.channel_id, job.start_dt, result.wav_bytes
            )
            ch_info = self.db.get_channel(job.channel_id)
            ch_name = ch_info["name"] if ch_info else job.channel_name
            row = self.db.insert_transcript_dedup(
                channel_id=job.channel_id,
                channel_name=ch_name,
                date_str=job.start_dt.strftime("%Y-%m-%d"),
                start_time=job.start_dt.isoformat(timespec="seconds"),
                end_time=job.end_dt.isoformat(timespec="seconds"),
                duration_sec=job.duration_sec,
                text=result.text,
                source=job.source,
                audio_rms=result.raw_rms,
                audio_path=audio_path,
                confidence=result.confidence,
            )
            now_iso = datetime.now(self.settings.tz).isoformat(timespec="seconds")
            self.audio_status[job.channel_id] = {
                "state": "listening",
                "last_audio_at": now_iso,
                "last_error": "",
            }
            if row:
                self.events.publish("transcript", row)
        except Exception as exc:
            logger.warning("Async ASR job error on D%s: %s", job.channel_id, _redact_creds(str(exc)))

    # ------------------------------------------------------------------
    # Audio clip & continuous MP3 recording helpers
    # ------------------------------------------------------------------
    def _save_speech_clip(
        self, date_str: str, channel_id: int, start_dt: datetime, wav_bytes: bytes
    ) -> str:
        if not self.settings.recording_save_clips or not wav_bytes:
            return ""
        rel_dir = Path("recordings") / date_str / "clips" / f"d{channel_id}"
        abs_dir = self.settings.data_path / rel_dir
        abs_dir.mkdir(parents=True, exist_ok=True)
        fname = f"{start_dt.strftime('%H%M%S')}_{uuid.uuid4().hex[:6]}.wav"
        abs_file = abs_dir / fname
        abs_file.write_bytes(wav_bytes)
        return str(rel_dir / fname)

    def _flush_continuous_recording(
        self,
        channel_id: int,
        start_dt: datetime,
        end_dt: datetime,
        pcm_chunks: list[np.ndarray],
        *,
        source: str = "live",
    ) -> dict[str, Any] | None:
        if not self.settings.recordings_enabled or not pcm_chunks:
            return None
        total_samples = sum(c.size for c in pcm_chunks)
        dur_sec = float(total_samples) / 16000.0
        if dur_sec < 5.0:
            return None

        pcm = np.concatenate(pcm_chunks)
        pcm_norm = normalize_speech_pcm(pcm, target_rms=0.075, max_peak=0.85, max_gain=5.0)
        pcm16 = (np.clip(pcm_norm, -1.0, 1.0) * 32767.0).astype(np.int16)

        date_str = start_dt.strftime("%Y-%m-%d")
        rel_dir = Path("recordings") / date_str / "continuous" / f"d{channel_id}"
        abs_dir = self.settings.data_path / rel_dir
        abs_dir.mkdir(parents=True, exist_ok=True)
        fname = f"{start_dt.strftime('%H%M%S')}_{end_dt.strftime('%H%M%S')}_{uuid.uuid4().hex[:4]}.mp3"
        abs_file = abs_dir / fname

        try:
            proc = subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-f",
                    "s16le",
                    "-ar",
                    "16000",
                    "-ac",
                    "1",
                    "-i",
                    "pipe:0",
                    "-c:a",
                    "libmp3lame",
                    "-b:a",
                    "48k",
                    str(abs_file),
                ],
                input=pcm16.tobytes(),
                capture_output=True,
                timeout=60,
                check=True,
            )
            _ = proc
        except Exception as exc:
            logger.warning("Failed to encode continuous MP3 for D%s: %s", channel_id, exc)
            return None

        size_bytes = abs_file.stat().st_size if abs_file.exists() else 0
        ch_info = self.db.get_channel(channel_id)
        ch_name = ch_info["name"] if ch_info else f"通道 D{channel_id}"
        rec = self.db.insert_audio_recording(
            channel_id=channel_id,
            channel_name=ch_name,
            date_str=date_str,
            start_time=start_dt.isoformat(timespec="seconds"),
            end_time=end_dt.isoformat(timespec="seconds"),
            duration_sec=dur_sec,
            file_path=str(rel_dir / fname),
            size_bytes=size_bytes,
            source=source,
        )
        self.events.publish("recording", rec)
        return rec

    def _flush_continuous_async(
        self,
        channel_id: int,
        start_dt: datetime,
        end_dt: datetime,
        pcm_chunks: list[np.ndarray],
        *,
        source: str = "live",
    ) -> None:
        if not self.settings.recordings_enabled or not pcm_chunks:
            return
        th = threading.Thread(
            target=self._flush_continuous_recording,
            args=(channel_id, start_dt, end_dt, pcm_chunks),
            kwargs={"source": source},
            daemon=True,
        )
        th.start()

    def transcribe_recording_file(self, recording_id: int) -> dict[str, Any]:
        """Run Silero VAD + FunASR-Nano over an existing saved MP3 recording."""
        rec = self.db.get_audio_recording(recording_id)
        if not rec:
            raise FileNotFoundError(f"Recording {recording_id} not found")
        abs_file = (self.settings.data_path / rec["file_path"]).resolve()
        if not abs_file.exists():
            raise FileNotFoundError(f"Recording file missing: {rec['file_path']}")

        start_dt = datetime.fromisoformat(rec["start_time"])
        proc = subprocess.Popen(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(abs_file),
                "-ar",
                "16000",
                "-ac",
                "1",
                "-f",
                "f32le",
                "pipe:1",
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        vad = self.asr.create_vad()
        ring = _AudioRingBuffer(max_samples=16000 * 90)
        pending = np.empty(0, dtype=np.float32)
        added = 0
        try:
            assert proc.stdout is not None
            while True:
                buf = proc.stdout.read(512 * 4 * 10)
                if not buf:
                    break
                valid_len = (len(buf) // 4) * 4
                if valid_len <= 0:
                    continue
                pcm = np.frombuffer(buf[:valid_len], dtype=np.float32).copy()
                pending = np.concatenate([pending, pcm])
                while pending.size >= 512:
                    win = pending[:512]
                    pending = pending[512:]
                    if not np.all(np.isfinite(win)) or float(np.max(np.abs(win))) > 1.5:
                        continue
                    clean_win = np.ascontiguousarray(win, dtype=np.float32)
                    ring.append(clean_win)
                    win_rms = float(np.sqrt(np.mean(np.square(clean_win, dtype=np.float64))))
                    gain = self.asr.vad_gain if win_rms < 0.12 else 1.0
                    vad.accept_waveform(np.ascontiguousarray(np.clip(clean_win * gain, -0.95, 0.95), dtype=np.float32))
                    seg_added, _ = self._drain_vad_to_db(
                        vad,
                        ring,
                        rec["channel_id"],
                        rec["channel_name"],
                        start_dt,
                        start_dt - timedelta(seconds=1),
                        datetime.fromisoformat(rec["end_time"]) + timedelta(seconds=5),
                        source="recording",
                    )
                    added += seg_added
            vad.flush()
            seg_added, _ = self._drain_vad_to_db(
                vad,
                ring,
                rec["channel_id"],
                rec["channel_name"],
                start_dt,
                start_dt - timedelta(seconds=1),
                datetime.fromisoformat(rec["end_time"]) + timedelta(seconds=5),
                source="recording",
            )
            added += seg_added
        finally:
            if proc.poll() is None:
                proc.terminate()
            proc.wait(timeout=5)
        return {"recording_id": recording_id, "transcripts_added": added}

    # ------------------------------------------------------------------
    # Historical NVR recording backfill
    # ------------------------------------------------------------------
    def start_backfill(
        self,
        *,
        date_str: str,
        channel_ids: list[int],
        start_hhmm: str = "00:00",
        end_hhmm: str = "23:59",
        max_minutes_per_channel: int = 120,
    ) -> dict[str, Any]:
        job_id = uuid.uuid4().hex[:12]
        job = self.db.create_backfill_job(job_id, date_str, channel_ids)
        stop_ev = threading.Event()
        with self._backfill_lock:
            self._backfill_stops[job_id] = stop_ev

        th = threading.Thread(
            target=self._run_backfill_job,
            args=(job_id, date_str, channel_ids, start_hhmm, end_hhmm, max_minutes_per_channel, stop_ev),
            name=f"backfill-{job_id}",
            daemon=True,
        )
        th.start()
        return job

    def _run_backfill_job(
        self,
        job_id: str,
        date_str: str,
        channel_ids: list[int],
        start_hhmm: str,
        end_hhmm: str,
        max_minutes_per_channel: int,
        stop_ev: threading.Event,
    ) -> None:
        try:
            start_dt = datetime.strptime(f"{date_str} {start_hhmm}", "%Y-%m-%d %H:%M").replace(
                tzinfo=self.settings.tz
            )
            end_dt = datetime.strptime(f"{date_str} {end_hhmm}", "%Y-%m-%d %H:%M").replace(
                tzinfo=self.settings.tz, second=59
            )
            now_dt = datetime.now(self.settings.tz)
            if end_dt > now_dt:
                end_dt = now_dt

            self.db.update_backfill_job(
                job_id, status="running", progress_text="正在检索 NVR 历史录像片段..."
            )
            self._publish_job(job_id)

            channel_segments: list[tuple[int, list[dict[str, Any]]]] = []
            total_segments = 0
            for ch in channel_ids:
                if stop_ev.is_set() or self._stop_event.is_set():
                    break
                segs = self.nvr.search_recordings(ch, start_dt, end_dt)
                # Process newest recordings first so recent discussions show up right away
                segs.reverse()
                channel_segments.append((ch, segs))
                total_segments += len(segs)

            self.db.update_backfill_job(
                job_id,
                segments_total=total_segments,
                progress_text=f"共找到 {total_segments} 个录像片段，开始提取语音转写...",
            )
            self._publish_job(job_id)

            segments_done = 0
            transcripts_added = 0
            max_sec_budget = max(60, max_minutes_per_channel * 60)

            for ch, segs in channel_segments:
                if stop_ev.is_set() or self._stop_event.is_set():
                    break
                ch_info = self.db.get_channel(ch)
                ch_name = ch_info["name"] if ch_info else f"通道 D{ch}"
                remaining_sec_for_ch = max_sec_budget

                for seg in segs:
                    if stop_ev.is_set() or self._stop_event.is_set() or remaining_sec_for_ch <= 0:
                        break
                    seg_start_local = parse_nvr_timestamp(seg["start_time_nvr"], self.settings.tz)
                    seg_end_local = parse_nvr_timestamp(seg["end_time_nvr"], self.settings.tz)
                    clip_start = max(seg_start_local, start_dt)
                    clip_end = min(seg_end_local, end_dt)
                    if clip_end <= clip_start:
                        segments_done += 1
                        continue
                    skip_seconds = max(0, int((clip_start - seg_start_local).total_seconds()))
                    clip_dur = max(1.0, (clip_end - clip_start).total_seconds())
                    cap_sec = int(min(clip_dur, remaining_sec_for_ch))

                    self.db.update_backfill_job(
                        job_id,
                        progress_text=f"正在转写 {ch_name} ({clip_start.strftime('%H:%M')}–{clip_end.strftime('%H:%M')})",
                    )
                    self._publish_job(job_id)

                    vad = self.asr.create_vad()
                    ring = _AudioRingBuffer(max_samples=16000 * 90)
                    sample_cursor = 0
                    pending_buf = np.empty(0, dtype=np.float32)
                    seg_pcm_chunks: list[np.ndarray] = []
                    seg_speech_sec = 0.0

                    for pcm in self.nvr.stream_recording_audio_pcm(
                        seg["playback_uri"],
                        skip_seconds=skip_seconds,
                        max_seconds=cap_sec,
                        stop_event=stop_ev,
                    ):
                        if stop_ev.is_set() or self._stop_event.is_set():
                            break
                        if self.settings.recordings_enabled and pcm.size > 0:
                            seg_pcm_chunks.append(np.clip(pcm, -1.0, 1.0))
                        pending_buf = np.concatenate([pending_buf, pcm])
                        while pending_buf.size >= 512:
                            win = pending_buf[:512]
                            pending_buf = pending_buf[512:]
                            if not np.all(np.isfinite(win)) or float(np.max(np.abs(win))) > 1.5:
                                ring.append(np.zeros(512, dtype=np.float32))
                                sample_cursor += 512
                                continue
                            clean_win = np.ascontiguousarray(win, dtype=np.float32)
                            ring.append(clean_win)
                            vad.accept_waveform(
                                np.ascontiguousarray(np.clip(clean_win * self.asr.vad_gain, -0.95, 0.95), dtype=np.float32)
                            )
                            sample_cursor += 512
                            seg_added, seg_sp = self._drain_vad_to_db(
                                vad, ring, ch, ch_name, clip_start, start_dt, end_dt
                            )
                            transcripts_added += seg_added
                            seg_speech_sec += seg_sp

                    vad.flush()
                    seg_added, seg_sp = self._drain_vad_to_db(
                        vad, ring, ch, ch_name, clip_start, start_dt, end_dt
                    )
                    transcripts_added += seg_added
                    seg_speech_sec += seg_sp

                    if self.settings.recordings_enabled and seg_pcm_chunks:
                        if not self.settings.audio_skip_silent_recordings or seg_speech_sec >= 0.8:
                            actual_end = clip_start + timedelta(seconds=float(sample_cursor) / 16000.0)
                            self._flush_continuous_recording(
                                ch, clip_start, actual_end, seg_pcm_chunks, source="backfill"
                            )

                    processed_sec = max(1, int(sample_cursor / 16000.0))
                    remaining_sec_for_ch = max(0, remaining_sec_for_ch - processed_sec)
                    segments_done += 1
                    self.db.update_backfill_job(
                        job_id,
                        segments_done=segments_done,
                        transcripts_added=transcripts_added,
                    )
                    self._publish_job(job_id)

            finished_at = datetime.now(self.settings.tz).isoformat(timespec="seconds")
            self.db.update_backfill_job(
                job_id,
                status="completed",
                progress_text=f"回溯完成：处理 {segments_done}/{total_segments} 个片段，新增 {transcripts_added} 条转写",
                finished_at=finished_at,
            )
            self._publish_job(job_id)

            if transcripts_added > 0:
                self._generate_summary_sync(date_str)
        except Exception as exc:
            logger.exception("Backfill job %s failed: %s", job_id, exc)
            self.db.update_backfill_job(
                job_id,
                status="failed",
                error=str(exc),
                progress_text=f"回溯失败：{exc}",
                finished_at=datetime.now(self.settings.tz).isoformat(timespec="seconds"),
            )
            self._publish_job(job_id)
        finally:
            with self._backfill_lock:
                self._backfill_stops.pop(job_id, None)

    def _drain_vad_to_db(
        self,
        vad,
        ring: _AudioRingBuffer,
        channel_id: int,
        channel_name: str,
        clip_start: datetime,
        window_start: datetime,
        window_end: datetime,
        source: str = "backfill",
    ) -> tuple[int, float]:
        added = 0
        speech_sec = 0.0
        pad_pre = int(0.30 * 16000)
        pad_post = int(0.35 * 16000)
        while not vad.empty():
            vseg = vad.front
            vad.pop()
            seg_raw_len = len(vseg.samples)
            s_lo = max(0, vseg.start - pad_pre)
            s_hi = vseg.start + seg_raw_len + pad_post
            seg_samples = ring.slice_range(s_lo, s_hi)
            if seg_samples.size < int(0.4 * 16000):
                continue
            speech_start_dt = clip_start + timedelta(seconds=float(s_lo) / 16000.0)
            if speech_start_dt < window_start or speech_start_dt > window_end:
                continue
            dur_s = float(seg_samples.size) / 16000.0
            speech_end_dt = speech_start_dt + timedelta(seconds=dur_s)
            result = self.asr.transcribe_samples(seg_samples, 16000)
            if not result.text:
                continue
            speech_sec += dur_s
            audio_path = self._save_speech_clip(
                speech_start_dt.strftime("%Y-%m-%d"), channel_id, speech_start_dt, result.wav_bytes
            )
            row = self.db.insert_transcript_dedup(
                channel_id=channel_id,
                channel_name=channel_name,
                date_str=speech_start_dt.strftime("%Y-%m-%d"),
                start_time=speech_start_dt.isoformat(timespec="seconds"),
                end_time=speech_end_dt.isoformat(timespec="seconds"),
                duration_sec=dur_s,
                text=result.text,
                source=source,
                audio_rms=result.raw_rms,
                audio_path=audio_path,
                confidence=result.confidence,
            )
            if row:
                added += 1
                self.events.publish("transcript", row)
        return added, speech_sec

    def _publish_job(self, job_id: str) -> None:
        job = self.db.get_backfill_job(job_id)
        if job:
            self.events.publish("backfill", job)

    # ------------------------------------------------------------------
    # Auto summary & retention scheduler
    # ------------------------------------------------------------------
    def _generate_summary_sync(self, date_str: str, scope: str = "all") -> dict[str, Any] | None:
        try:
            transcripts = self.db.list_transcripts_chronological(date_str)
            if not transcripts:
                return None
            self.db.enrich_transcripts_with_persons(date_str, transcripts)
            md, topics = asyncio.run(self.summarizer.generate_summary(date_str, transcripts, scope=scope))
            saved = self.db.insert_summary(
                date_str=date_str,
                scope=scope,
                summary_markdown=md,
                topics=topics,
                transcript_count=len(transcripts),
                model_name=self.settings.llm_model,
            )
            self.events.publish("summary", saved)
            return saved
        except Exception as exc:
            logger.warning("Auto summary generation failed: %s", exc)
            return None

    def _scheduler_loop(self) -> None:
        last_prune_date = ""
        interval_min = self.settings.summary_auto_interval_minutes
        sleep_sec = max(60, interval_min * 60) if interval_min > 0 else 3600

        while not self._stop_event.wait(timeout=sleep_sec):
            today = datetime.now(self.settings.tz).strftime("%Y-%m-%d")
            if last_prune_date != today:
                try:
                    self.db.prune_old_records(
                        self.settings.retention_days,
                        recordings_root=self.settings.recordings_path,
                    )
                    last_prune_date = today
                except Exception as exc:
                    logger.warning("Prune failed: %s", exc)

            if interval_min > 0:
                cnt = self.db.count_transcripts(today)
                latest = self.db.get_latest_summary(today, scope="all")
                if cnt > 0 and (latest is None or latest["transcript_count"] < cnt):
                    self._generate_summary_sync(today, scope="all")
