"""D6 main-door bidirectional person tracking (YOLO + greedy IoU tracker) & NVR door backfill."""

from __future__ import annotations

import contextlib
import logging
import re
import subprocess
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any
from xml.sax.saxutils import escape as xml_escape

import cv2
import httpx
import numpy as np

from .config import Settings
from .db import Database
from .ffmpeg_hw import hw_decode_input_args
from .nvr import NVRClient, parse_nvr_timestamp
from .reid import PersonRecognitionEngine
from .vision import PeopleDetector

logger = logging.getLogger(__name__)

_RTSP_CRED_RE = re.compile(r"rtsp://[^@\s]+@")


def _redact(text: str) -> str:
    return _RTSP_CRED_RE.sub("rtsp://***@", text or "")


def _bbox_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0.0:
        return 0.0
    area_a = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / (area_a + area_b - inter + 1e-6)


def _line_dist_and_proj(
    px: float,
    py: float,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
) -> tuple[float, float]:
    """Return scale-invariant signed distance to door segment and normalized projection t."""
    vx = x2 - x1
    vy = y2 - y1
    len_sq = vx * vx + vy * vy
    if len_sq < 1e-8:
        return 0.0, 0.5
    cross = vx * (py - y1) - vy * (px - x1)
    proj = ((px - x1) * vx + (py - y1) * vy) / len_sq
    return cross / (len_sq ** 0.5), proj


# Per-track feature samples kept for aggregation: (quality, unit vector, crop), best first.
_Sample = tuple[float, np.ndarray, np.ndarray | None]
_TRACK_TOP_K = 3


def _keep_top(samples: list[_Sample], quality: float, vec: np.ndarray, crop: np.ndarray | None) -> None:
    """Insert a sample, keeping only the _TRACK_TOP_K best by quality (crops are copied off the frame buffer)."""
    if len(samples) >= _TRACK_TOP_K and quality <= samples[-1][0]:
        return
    samples.append((quality, vec, crop.copy() if crop is not None else None))
    samples.sort(key=lambda s: s[0], reverse=True)
    del samples[_TRACK_TOP_K:]


def _mean_unit(samples: list[_Sample]) -> np.ndarray | None:
    """L2-normalized mean of the kept unit vectors."""
    if not samples:
        return None
    mean = np.mean([s[1] for s in samples], axis=0)
    norm = float(np.linalg.norm(mean))
    if norm <= 1e-9 or not np.isfinite(norm):
        return samples[0][1]
    return (mean / norm).astype(np.float32)


@dataclass
class _Track:
    track_id: int
    bbox: tuple[float, float, float, float]
    first_seen_ts: float
    last_seen_ts: float
    hits: int = 1
    misses: int = 0
    door_side: int = 0
    door_side_hits: int = 0
    door_anchor_dist: float = 0.0
    door_anchor_proj: float = 0.5
    opp_side_streak: int = 0
    opp_max_depth: float = 0.0
    opp_first_ts: float = 0.0
    opp_first_dt: datetime = field(default_factory=lambda: datetime.now())
    opp_last_dist: float = 0.0
    opp_last_proj: float = 0.5
    pending_direction: str = ""
    crossed_ts: float = 0.0
    last_emitted_ts: float = -1e9
    face_samples: list[_Sample] = field(default_factory=list)
    body_samples: list[_Sample] = field(default_factory=list)
    emitted_at_wall: datetime = field(default_factory=lambda: datetime.now())


class DoorTrackManager:
    """Tracks people across frames and emits directional IN/OUT events across D6 door line."""

    DEAD_BAND = 0.008
    CORRIDOR_PROJ_MIN = -0.20
    CORRIDOR_PROJ_MAX = 1.20
    CORRIDOR_MAX_DIST = 0.16
    CROSS_PROJ_MIN = -0.15
    CROSS_PROJ_MAX = 1.15
    FAST_VANISH_MIN_DEPTH = 0.008
    REARM_COOLDOWN_SEC = 1.0

    def __init__(self, door_config: dict[str, Any], reid: PersonRecognitionEngine) -> None:
        self.cfg = door_config
        self.reid = reid
        self._next_id = 1
        self._tracks: dict[int, _Track] = {}
        self._recent_person_events: dict[tuple[int, str], float] = {}

    def update_config(self, door_config: dict[str, Any]) -> None:
        self.cfg = door_config

    def _side_sign(self, foot_x: float, foot_y: float) -> tuple[int, float, float]:
        sdist, proj = _line_dist_and_proj(
            foot_x,
            foot_y,
            float(self.cfg["line_x1"]),
            float(self.cfg["line_y1"]),
            float(self.cfg["line_x2"]),
            float(self.cfg["line_y2"]),
        )
        # Dead-band around line to suppress pixel jitter
        if abs(sdist) < self.DEAD_BAND:
            return 0, sdist, proj
        return (1 if sdist > 0 else -1), sdist, proj

    def _in_corridor(self, sdist: float, proj: float) -> bool:
        return (
            self.CORRIDOR_PROJ_MIN <= proj <= self.CORRIDOR_PROJ_MAX
            and abs(sdist) <= self.CORRIDOR_MAX_DIST
        )

    def _direction_from_sides(self, start_side: int, end_side: int) -> str | None:
        if start_side == 0 or end_side == 0 or start_side == end_side:
            return None
        in_sign = 1 if self.cfg.get("in_side", "positive") == "positive" else -1
        return "in" if end_side == in_sign else "out"

    def _rearm_track_after_emit(self, tr: _Track, frame_ts: float) -> None:
        """Flip anchor to the destination side so immediate exit->re-entry or entry->exit re-triggers."""
        tr.door_side = -tr.door_side
        tr.door_side_hits = max(1, tr.opp_side_streak)
        tr.door_anchor_dist = tr.opp_last_dist
        tr.door_anchor_proj = tr.opp_last_proj
        tr.opp_side_streak = 0
        tr.opp_max_depth = 0.0
        tr.pending_direction = ""
        tr.last_emitted_ts = frame_ts
        tr.face_samples = []

    def step(
        self,
        frame_bgr: np.ndarray,
        boxes: list[dict[str, float]],
        *,
        frame_ts: float,
        frame_dt: datetime,
        min_body_height: float = 0.12,
    ) -> list[dict[str, Any]]:
        """Update tracker with current frame detections and return finalized crossing payloads."""
        # Filter tiny distant boxes inside D6 lobby (only keep realistic foreground/doorway persons)
        filtered = [
            b for b in boxes
            if (b["y2"] - b["y1"]) >= min_body_height and (b["x2"] - b["x1"]) >= 0.03
        ]

        track_ids = list(self._tracks.keys())
        unmatched_tracks = set(track_ids)
        unmatched_dets = set(range(len(filtered)))
        pairs: list[tuple[float, int, int]] = []

        for tid in track_ids:
            tr_cand = self._tracks[tid]
            tb = tr_cand.bbox
            tcx = 0.5 * (tb[0] + tb[2])
            tcy = 0.5 * (tb[1] + tb[3])
            for di, db in enumerate(filtered):
                det_b = (db["x1"], db["y1"], db["x2"], db["y2"])
                iou = _bbox_iou(tb, det_b)
                dcx = 0.5 * (db["x1"] + db["x2"])
                dcy = 0.5 * (db["y1"] + db["y2"])
                dist = float(np.hypot(dcx - tcx, dcy - tcy))
                if iou >= 0.18 or dist <= 0.12:
                    score = iou + max(0.0, 0.25 - dist) - 0.05 * tr_cand.misses
                    pairs.append((score, tid, di))

        pairs.sort(key=lambda x: x[0], reverse=True)
        matched_map: dict[int, int] = {}
        for _, tid, di in pairs:
            if tid in unmatched_tracks and di in unmatched_dets:
                matched_map[tid] = di
                unmatched_tracks.remove(tid)
                unmatched_dets.remove(di)

        events_out: list[dict[str, Any]] = []

        for tid, di in matched_map.items():
            tr = self._tracks[tid]
            det = filtered[di]
            tr.bbox = (det["x1"], det["y1"], det["x2"], det["y2"])
            tr.last_seen_ts = frame_ts
            tr.hits += 1
            tr.misses = 0
            self._sample_track_features(tr, frame_bgr, det)
            self._check_crossing(tr, frame_ts, frame_dt)

        for di in unmatched_dets:
            det = filtered[di]
            foot_x = 0.5 * (det["x1"] + det["x2"])
            foot_y = det["y2"] - 0.04 * (det["y2"] - det["y1"])
            side, sdist, proj = self._side_sign(foot_x, foot_y)
            in_corridor = side != 0 and self._in_corridor(sdist, proj)
            tid = self._next_id
            self._next_id += 1
            tr = _Track(
                track_id=tid,
                bbox=(det["x1"], det["y1"], det["x2"], det["y2"]),
                first_seen_ts=frame_ts,
                last_seen_ts=frame_ts,
                door_side=side if in_corridor else 0,
                door_side_hits=1 if in_corridor else 0,
                door_anchor_dist=sdist if in_corridor else 0.0,
                door_anchor_proj=proj if in_corridor else 0.5,
            )
            self._sample_track_features(tr, frame_bgr, det)
            self._tracks[tid] = tr

        for tid in list(unmatched_tracks):
            tr = self._tracks[tid]
            tr.misses += 1

        # Emit pending crossings after short grace window (0.8s) to capture cleanest frontal face,
        # OR immediately if track vanishes cleanly after crossing (including 1-frame fast vanish on exit).
        for tid in list(self._tracks.keys()):
            tr = self._tracks[tid]
            if (
                not tr.pending_direction
                and tr.misses >= 3
                and tr.door_side != 0
                and tr.door_side_hits >= 2
                and tr.opp_side_streak >= 1
                and tr.opp_max_depth >= self.FAST_VANISH_MIN_DEPTH
            ):
                direction = self._direction_from_sides(tr.door_side, -tr.door_side)
                if direction:
                    tr.pending_direction = direction
                    tr.crossed_ts = tr.opp_first_ts
                    tr.emitted_at_wall = tr.opp_first_dt

            ready_to_emit = False
            if tr.pending_direction:
                if (frame_ts - tr.crossed_ts) >= 0.8 or tr.misses >= 3:
                    ready_to_emit = True

            if ready_to_emit:
                events_out.append(self._finalize_track_event(tr))
                self._rearm_track_after_emit(tr, frame_ts)

            if tr.misses >= 10:
                del self._tracks[tid]

        return events_out

    def flush_all(self) -> list[dict[str, Any]]:
        """Flush any pending crossed tracks when stopping or finishing a backfill segment."""
        out: list[dict[str, Any]] = []
        for tr in list(self._tracks.values()):
            if (
                not tr.pending_direction
                and tr.door_side != 0
                and tr.door_side_hits >= 2
                and tr.opp_side_streak >= 1
                and tr.opp_max_depth >= self.FAST_VANISH_MIN_DEPTH
            ):
                direction = self._direction_from_sides(tr.door_side, -tr.door_side)
                if direction:
                    tr.pending_direction = direction
                    tr.crossed_ts = tr.opp_first_ts
                    tr.emitted_at_wall = tr.opp_first_dt
            if tr.pending_direction:
                out.append(self._finalize_track_event(tr))
        self._tracks.clear()
        return out

    def _sample_track_features(self, tr: _Track, frame_bgr: np.ndarray, det: dict[str, float]) -> None:
        # Only run heavy Face + Re-ID extraction near the doorway ROI (avoids clipped bottom-edge closeups)
        cx = 0.5 * (det["x1"] + det["x2"])
        cy = 0.5 * (det["y1"] + det["y2"])
        in_door_zone = 0.28 <= cx <= 0.76 and 0.16 <= cy <= 0.80
        if not in_door_zone:
            return
        best_face_score = tr.face_samples[0][0] if tr.face_samples else 0.0
        if tr.hits > 3 and (tr.hits % 2 != 0) and best_face_score >= 0.72:
            return

        feat = self.reid.extract_from_person_box(frame_bgr, det)
        bw = det["x2"] - det["x1"]
        bh = det["y2"] - det["y1"]
        area = bw * bh
        clipped = det["y2"] >= 0.96 or det["y1"] <= 0.03 or det["x1"] <= 0.03 or det["x2"] >= 0.97
        body_q = (
            min(area, 0.09)
            * (0.35 if clipped else 1.0)
            * (1.2 if (0.22 <= bh <= 0.68 and not clipped) else 0.75)
        )
        if feat["face_vec"] is not None:
            _keep_top(tr.face_samples, float(feat["face_score"]), feat["face_vec"], feat["face_crop"])
        if feat["body_vec"] is not None:
            _keep_top(tr.body_samples, body_q, feat["body_vec"], feat["body_crop"])

    def _check_crossing(self, tr: _Track, frame_ts: float, frame_dt: datetime) -> None:
        if tr.pending_direction or tr.hits < 2:
            return
        bx1, by1, bx2, by2 = tr.bbox
        foot_x = 0.5 * (bx1 + bx2)
        foot_y = by2 - 0.04 * (by2 - by1)
        side, sdist, proj = self._side_sign(foot_x, foot_y)
        if side == 0:
            return

        in_corridor = self._in_corridor(sdist, proj)
        if tr.door_side == 0:
            if in_corridor:
                tr.door_side = side
                tr.door_side_hits = 1
                tr.door_anchor_dist = sdist
                tr.door_anchor_proj = proj
            return

        if side == tr.door_side:
            if in_corridor:
                tr.door_side_hits += 1
                tr.door_anchor_dist = sdist
                tr.door_anchor_proj = proj
                tr.opp_side_streak = 0
                tr.opp_max_depth = 0.0
            elif proj < -0.60 or proj > 1.60 or abs(sdist) > 0.25:
                tr.door_side = 0
                tr.door_side_hits = 0
                tr.opp_side_streak = 0
                tr.opp_max_depth = 0.0
            return

        # Foot is now on the opposite side of tr.door_side
        if (frame_ts - tr.last_emitted_ts) < self.REARM_COOLDOWN_SEC:
            return

        denom = abs(tr.door_anchor_dist) + abs(sdist)
        t_cross = (
            (abs(tr.door_anchor_dist) * proj + abs(sdist) * tr.door_anchor_proj) / denom
            if denom > 1e-6
            else proj
        )
        if not (self.CROSS_PROJ_MIN <= t_cross <= self.CROSS_PROJ_MAX and abs(sdist) <= self.CORRIDOR_MAX_DIST):
            if proj < -0.60 or proj > 1.60:
                tr.door_side = 0
                tr.door_side_hits = 0
                tr.opp_side_streak = 0
                tr.opp_max_depth = 0.0
            return

        if tr.opp_side_streak == 0:
            tr.opp_first_ts = frame_ts
            tr.opp_first_dt = frame_dt
            tr.opp_max_depth = abs(sdist)
        else:
            tr.opp_max_depth = max(tr.opp_max_depth, abs(sdist))
        tr.opp_side_streak += 1
        tr.opp_last_dist = sdist
        tr.opp_last_proj = proj

        if tr.opp_side_streak >= 2:
            direction = self._direction_from_sides(tr.door_side, side)
            if direction:
                tr.pending_direction = direction
                tr.crossed_ts = tr.opp_first_ts
                tr.emitted_at_wall = tr.opp_first_dt

    def _finalize_track_event(self, tr: _Track) -> dict[str, Any]:
        return {
            "track_id": tr.track_id,
            "direction": tr.pending_direction,
            "event_dt": tr.emitted_at_wall,
            "face_vec": _mean_unit(tr.face_samples),
            "face_score": tr.face_samples[0][0] if tr.face_samples else 0.0,
            "face_crop": tr.face_samples[0][2] if tr.face_samples else None,
            "body_vec": _mean_unit(tr.body_samples),
            "body_crop": tr.body_samples[0][2] if tr.body_samples else None,
        }

    def should_record_person_event(self, person_id: int, direction: str, event_ts: float) -> bool:
        """15-second cooldown per (person_id, direction) to suppress flickering."""
        key = (person_id, direction)
        last = self._recent_person_events.get(key)
        if last is not None and abs(event_ts - last) < 15.0:
            return False
        self._recent_person_events[key] = event_ts
        return True


class EntranceMonitorWorker:
    """Runs D6 live 4MP door-crossing monitor and optional historical D6 backfill."""

    # Door frames are decoded at 1080p so faces carry enough pixels for ArcFace.
    FRAME_W = 1920
    FRAME_H = 1080
    FRAME_BYTES = FRAME_W * FRAME_H * 3

    def __init__(
        self,
        settings: Settings,
        db: Database,
        nvr: NVRClient,
        detector: PeopleDetector,
        reid: PersonRecognitionEngine,
        events_bus,
    ) -> None:
        self.settings = settings
        self.db = db
        self.nvr = nvr
        self.detector = detector
        self.reid = reid
        self.events = events_bus

        self._stop_event = threading.Event()
        self._backfill_stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._backfill_thread: threading.Thread | None = None
        self._cfg_lock = threading.Lock()
        self._door_config = self.db.get_door_config()
        self._state = "stopped"
        self._last_error = ""
        self._last_frame_at = ""
        self._backfill_status: dict[str, Any] = {"running": False, "text": "", "events_added": 0}

    def start(self) -> None:
        if not self.settings.door_analysis_enabled or not self.detector.loaded:
            self._state = "disabled"
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._live_loop, name="door-d6-worker", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        self._backfill_stop.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=5)
        if self._backfill_thread and self._backfill_thread.is_alive():
            self._backfill_thread.join(timeout=3)
        self._state = "stopped"

    def reload_config(self) -> dict[str, Any]:
        with self._cfg_lock:
            self._door_config = self.db.get_door_config()
            return dict(self._door_config)

    def get_status(self) -> dict[str, Any]:
        return {
            "state": self._state,
            "channel_id": int(self._door_config.get("channel_id", 6)),
            "enabled": bool(self._door_config.get("enabled", True)),
            "last_frame_at": self._last_frame_at,
            "last_error": self._last_error,
            "backfill": dict(self._backfill_status),
        }

    def _emit_identified_events(
        self,
        raw_events: list[dict[str, Any]],
        tracker: DoorTrackManager,
        door_cfg: dict[str, Any],
        *,
        is_backfill: bool = False,
        base_ts: float | None = None,
    ) -> int:
        today_str = datetime.now(self.settings.tz).strftime("%Y-%m-%d")
        added = 0
        ch_id = int(door_cfg.get("channel_id", 6))
        for raw in raw_events:
            ev_dt = raw["event_dt"]
            date_str = ev_dt.strftime("%Y-%m-%d")
            ident = self.reid.identify_door_crossing(
                direction=raw["direction"],
                date_str=date_str,
                event_dt=ev_dt,
                face_vec=raw["face_vec"],
                face_score=raw["face_score"],
                face_crop=raw["face_crop"],
                body_vec=raw["body_vec"],
                body_crop=raw["body_crop"],
                door_config=door_cfg,
            )
            ev_ts = ev_dt.timestamp()
            if not tracker.should_record_person_event(ident["person_id"], raw["direction"], ev_ts):
                continue

            saved = self.db.insert_door_event(
                person_id=ident["person_id"],
                person_name=ident["person_name"],
                date_str=date_str,
                event_time=ev_dt.isoformat(timespec="seconds"),
                channel_id=ch_id,
                direction=raw["direction"],
                match_method=ident["match_method"],
                match_score=ident["match_score"],
                snapshot_path=ident["snapshot_path"],
                face_path=ident["face_path"],
                track_id=raw["track_id"],
                update_person_state=(not is_backfill) or (date_str == today_str),
            )
            added += 1
            self.events.publish("door_event", saved)
            self.events.publish("person_update", {"person_id": ident["person_id"], "date_str": date_str})
            logger.info(
                "Door D%s %s: %s (id=%s, %s %.2f)",
                ch_id,
                raw["direction"].upper(),
                ident["person_name"],
                ident["person_id"],
                ident["match_method"],
                ident["match_score"],
            )
        return added

    def _live_loop(self) -> None:
        while not self._stop_event.is_set():
            with self._cfg_lock:
                cfg = dict(self._door_config)
            if not cfg.get("enabled", True):
                self._state = "paused"
                self._stop_event.wait(timeout=3.0)
                continue

            ch_id = int(cfg.get("channel_id", 6))
            rtsp_url = self.nvr.build_live_rtsp_url(ch_id, substream=False)
            cmd = [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-rtsp_transport",
                "tcp",
                "-timeout",
                "10000000",
                *hw_decode_input_args(),
                "-i",
                rtsp_url,
                "-an",
                "-vf",
                f"fps={self.settings.door_fps},scale={self.FRAME_W}:{self.FRAME_H}",
                "-pix_fmt",
                "bgr24",
                "-f",
                "rawvideo",
                "pipe:1",
            ]
            proc: subprocess.Popen[bytes] | None = None
            tracker = DoorTrackManager(cfg, self.reid)
            frame_idx = 0
            try:
                self._state = "connecting"
                proc = subprocess.Popen(
                    cmd,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                )
                assert proc.stdout is not None
                while not self._stop_event.is_set():
                    with self._cfg_lock:
                        latest_cfg = dict(self._door_config)
                    if not latest_cfg.get("enabled", True) or int(latest_cfg.get("channel_id", 6)) != ch_id:
                        break
                    tracker.update_config(latest_cfg)

                    buf = proc.stdout.read(self.FRAME_BYTES)
                    if not buf or len(buf) < self.FRAME_BYTES:
                        break

                    frame_idx += 1
                    # Skip first 3 frames (~0.6s) to discard HEVC warm-up artifacts
                    if frame_idx <= 3:
                        continue

                    frame = np.frombuffer(buf, dtype=np.uint8).reshape((self.FRAME_H, self.FRAME_W, 3))
                    if float(frame[::8, ::8].std()) < 8.0:
                        continue

                    self._state = "running"
                    self._last_error = ""
                    now_dt = datetime.now(self.settings.tz)
                    self._last_frame_at = now_dt.isoformat(timespec="seconds")

                    det = self.detector.detect_bgr(frame, conf=0.30, imgsz=640)
                    raw_events = tracker.step(
                        frame,
                        det["boxes"],
                        frame_ts=time.monotonic(),
                        frame_dt=now_dt,
                    )
                    if raw_events:
                        self._emit_identified_events(raw_events, tracker, latest_cfg)

            except Exception as exc:
                self._last_error = _redact(str(exc))
                logger.warning("Door worker error: %s", self._last_error)
            finally:
                if proc is not None and proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                if proc is not None and proc.stderr is not None and proc.returncode not in (0, None, -15):
                    err = _redact(proc.stderr.read().decode("utf-8", "replace").strip())
                    if err:
                        self._last_error = err

            if not self._stop_event.is_set():
                self._state = "reconnecting"
                self._stop_event.wait(timeout=3.0)

    def start_door_backfill(self, date_str: str, start_hhmm: str = "08:00", end_hhmm: str = "23:59") -> dict[str, Any]:
        if self._backfill_thread and self._backfill_thread.is_alive():
            raise RuntimeError("门禁历史回溯任务正在运行，请稍候完成")

        self._backfill_stop.clear()
        self._backfill_status = {"running": True, "text": "正在检索 D6 NVR 录像...", "events_added": 0}
        self._backfill_thread = threading.Thread(
            target=self._run_door_backfill,
            args=(date_str, start_hhmm, end_hhmm),
            name="door-backfill",
            daemon=True,
        )
        self._backfill_thread.start()
        return dict(self._backfill_status)

    def stop_door_backfill(self) -> dict[str, Any]:
        self._backfill_stop.set()
        if self._backfill_thread and self._backfill_thread.is_alive():
            self._backfill_status = {
                **self._backfill_status,
                "text": "正在停止 D6 历史回溯...",
            }
        return dict(self._backfill_status)

    def _run_door_backfill(self, date_str: str, start_hhmm: str, end_hhmm: str) -> None:
        try:
            with self._cfg_lock:
                cfg = dict(self._door_config)
            ch_id = int(cfg.get("channel_id", 6))

            start_dt = datetime.strptime(f"{date_str} {start_hhmm}", "%Y-%m-%d %H:%M").replace(tzinfo=self.settings.tz)
            end_dt = datetime.strptime(f"{date_str} {end_hhmm}", "%Y-%m-%d %H:%M").replace(
                tzinfo=self.settings.tz, second=59
            )
            now_dt = datetime.now(self.settings.tz)
            if end_dt > now_dt:
                end_dt = now_dt

            segs = self.nvr.search_recordings(ch_id, start_dt, end_dt)
            segs.sort(key=lambda s: s.get("start_time_nvr", ""))
            if not segs:
                self._backfill_status = {"running": False, "text": "所选时段未查到 D6 NVR 录像", "events_added": 0}
                return

            total_added = 0
            for idx, seg in enumerate(segs, 1):
                if self._stop_event.is_set() or self._backfill_stop.is_set():
                    break
                seg_start = parse_nvr_timestamp(seg["start_time_nvr"], self.settings.tz)
                seg_end = parse_nvr_timestamp(seg["end_time_nvr"], self.settings.tz)
                clip_start = max(seg_start, start_dt)
                clip_end = min(seg_end, end_dt)
                if clip_end <= clip_start:
                    continue

                skip_sec = max(0, int((clip_start - seg_start).total_seconds()))
                dur_sec = max(5, int((clip_end - clip_start).total_seconds()))
                self._backfill_status = {
                    "running": True,
                    "text": f"正在准备分段 {idx}/{len(segs)} ({clip_start.strftime('%H:%M')}–{clip_end.strftime('%H:%M')})",
                    "events_added": total_added,
                }

                total_added += self._process_backfill_segment(
                    seg["playback_uri"],
                    ch_id,
                    clip_start,
                    clip_end,
                    skip_sec,
                    dur_sec,
                    cfg,
                    seg_idx=idx,
                    total_segs=len(segs),
                    events_before=total_added,
                )

            stopped_early = self._backfill_stop.is_set()
            self._backfill_status = {
                "running": False,
                "text": f"D6 大门回溯{'已停止' if stopped_early else '完成'}，共新增/匹配 {total_added} 条出入事件",
                "events_added": total_added,
            }
            self.events.publish("person_update", {"date_str": date_str, "backfill_done": True})
        except Exception as exc:
            logger.exception("Door backfill failed: %s", exc)
            self._backfill_status = {"running": False, "text": f"门禁回溯失败：{exc}", "events_added": 0}

    def _process_backfill_segment(
        self,
        playback_uri: str,
        ch_id: int,
        clip_start: datetime,
        clip_end: datetime,
        skip_sec: int,
        dur_sec: int,
        cfg: dict[str, Any],
        *,
        seg_idx: int,
        total_segs: int,
        events_before: int,
    ) -> int:
        # When only a short slice deep inside a large NVR segment is requested,
        # RTSP playback seeks on the NVR in ~1s instead of decoding hours of prior footage.
        prefer_rtsp = skip_sec > 300 and dur_sec < max(120, int(skip_sec / 4))

        if not prefer_rtsp:
            download_url = f"{self.nvr.base_url}/ISAPI/ContentMgmt/download"
            xml_body = (
                '<?xml version="1.0" encoding="utf-8"?>'
                f"<downloadRequest><playbackURI>{xml_escape(playback_uri)}</playbackURI></downloadRequest>"
            )
            try:
                with self.nvr._new_client(timeout=httpx.Timeout(15.0, read=120.0)) as client:
                    with client.stream(
                        "POST",
                        download_url,
                        content=xml_body.encode("utf-8"),
                        headers={"Content-Type": "application/xml"},
                    ) as resp:
                        if resp.status_code >= 400:
                            raise RuntimeError(f"ISAPI download HTTP {resp.status_code}")

                        # NVDEC does the heavy lifting; the CPU fallback keeps a multi-threaded decoder
                        decode_args = hw_decode_input_args() or ["-threads", "8"]
                        cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", *decode_args, "-i", "pipe:0", "-an"]
                        if skip_sec > 0:
                            cmd += ["-ss", str(skip_sec)]
                        cmd += [
                            "-t",
                            str(dur_sec),
                            "-vf",
                            f"fps=2,scale={self.FRAME_W}:{self.FRAME_H}",
                            "-pix_fmt",
                            "bgr24",
                            "-f",
                            "rawvideo",
                            "pipe:1",
                        ]
                        proc = subprocess.Popen(
                            cmd,
                            stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE,
                        )

                        def _pump() -> None:
                            try:
                                assert proc.stdin is not None
                                for chunk in resp.iter_bytes(chunk_size=65536):
                                    if self._stop_event.is_set() or self._backfill_stop.is_set() or proc.poll() is not None:
                                        break
                                    if chunk:
                                        proc.stdin.write(chunk)
                            except (BrokenPipeError, OSError):
                                pass
                            finally:
                                with contextlib.suppress(OSError):
                                    if proc.stdin:
                                        proc.stdin.close()

                        pump_th = threading.Thread(target=_pump, daemon=True)
                        pump_th.start()
                        added = self._consume_raw_frames(
                            proc,
                            clip_start,
                            clip_end,
                            cfg,
                            fps=2.0,
                            seg_idx=seg_idx,
                            total_segs=total_segs,
                            events_before=events_before,
                        )
                        pump_th.join(timeout=3)
                        return added
            except Exception as exc:
                logger.info("Door backfill HTTP /download fallback to RTSP (%s)", exc)

        pb_url = self.nvr.build_playback_rtsp_url(ch_id, clip_start, clip_end)
        hw_args = hw_decode_input_args()
        cmd = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            *(hw_args or ["-threads", "4"]),
            "-rtsp_transport",
            "tcp",
            "-timeout",
            "10000000",
            "-i",
            pb_url,
            "-an",
            "-t",
            str(dur_sec),
            "-vf",
            f"fps=3,scale={self.FRAME_W}:{self.FRAME_H}",
            "-pix_fmt",
            "bgr24",
            "-f",
            "rawvideo",
            "pipe:1",
        ]
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        return self._consume_raw_frames(
            proc,
            clip_start,
            clip_end,
            cfg,
            fps=3.0,
            seg_idx=seg_idx,
            total_segs=total_segs,
            events_before=events_before,
        )

    def _consume_raw_frames(
        self,
        proc: subprocess.Popen[bytes],
        clip_start: datetime,
        clip_end: datetime,
        cfg: dict[str, Any],
        *,
        fps: float,
        seg_idx: int,
        total_segs: int,
        events_before: int,
    ) -> int:
        tracker = DoorTrackManager(cfg, self.reid)
        total_added = 0
        f_idx = 0
        end_label = clip_end.strftime("%H:%M")
        try:
            assert proc.stdout is not None
            while not self._stop_event.is_set() and not self._backfill_stop.is_set():
                buf = proc.stdout.read(self.FRAME_BYTES)
                if not buf or len(buf) < self.FRAME_BYTES:
                    break
                f_idx += 1
                if f_idx <= 2:
                    continue
                sim_offset = float(f_idx) / fps
                frame_dt = clip_start + timedelta(seconds=sim_offset)
                if f_idx % 15 == 0:
                    self._backfill_status = {
                        "running": True,
                        "text": f"正在分析 D6 录像 {frame_dt.strftime('%H:%M:%S')} / {end_label}（分段 {seg_idx}/{total_segs}）",
                        "events_added": events_before + total_added,
                    }

                # Skip every other frame when no active tracks are in the doorway ROI
                if not tracker._tracks and (f_idx % 2 == 1):
                    continue

                frame = np.frombuffer(buf, dtype=np.uint8).reshape((self.FRAME_H, self.FRAME_W, 3))
                if float(frame[::8, ::8].std()) < 8.0:
                    continue

                det = self.detector.detect_bgr(frame, conf=0.30, imgsz=640)
                raw_events = tracker.step(
                    frame,
                    det["boxes"],
                    frame_ts=sim_offset,
                    frame_dt=frame_dt,
                )
                if raw_events:
                    total_added += self._emit_identified_events(raw_events, tracker, cfg, is_backfill=True)
                    self._backfill_status = {
                        "running": True,
                        "text": f"正在分析 D6 录像 {frame_dt.strftime('%H:%M:%S')} / {end_label}（分段 {seg_idx}/{total_segs}）",
                        "events_added": events_before + total_added,
                    }
            leftover = tracker.flush_all()
            if leftover:
                total_added += self._emit_identified_events(leftover, tracker, cfg, is_backfill=True)
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    proc.kill()
        return total_added
