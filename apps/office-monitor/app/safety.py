"""Stateful visual safety monitor: Fire/Smoke, Person Fall, Trophy Rack, and Desk Drop."""

from __future__ import annotations

import logging
import math
import re
import subprocess
import threading
import time
import uuid
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from .config import Settings
from .db import Database
from .notifier import AlertNotifier
from .nvr import NVRClient
from .safety_models import FireSmokeDetector, PoseFallDetector, analyze_pose_fall

logger = logging.getLogger(__name__)

_RTSP_CRED_RE = re.compile(r"rtsp://[^@\s]+@")


def _redact(text: str) -> str:
    return _RTSP_CRED_RE.sub("rtsp://***@", text or "")


# ------------------------------------------------------------------
# Pure geometry helpers (testable without cv2/numpy)
# ------------------------------------------------------------------
def point_in_polygon(x: float, y: float, poly: list[list[float]]) -> bool:
    """Even-odd ray casting test on normalized [[x, y], ...] polygon."""
    inside = False
    n = len(poly)
    if n < 3:
        return False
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


def box_center(box: dict[str, Any]) -> tuple[float, float]:
    return (0.5 * (float(box["x1"]) + float(box["x2"])), 0.5 * (float(box["y1"]) + float(box["y2"])))


def box_area(box: dict[str, Any]) -> float:
    return max(0.0, float(box["x2"]) - float(box["x1"])) * max(0.0, float(box["y2"]) - float(box["y1"]))


def bbox_iou(a: dict[str, Any], b: dict[str, Any]) -> float:
    ax1, ay1, ax2, ay2 = float(a["x1"]), float(a["y1"]), float(a["x2"]), float(a["y2"])
    bx1, by1, bx2, by2 = float(b["x1"]), float(b["y1"]), float(b["x2"]), float(b["y2"])
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    aa = max(1e-6, (ax2 - ax1) * (ay2 - ay1))
    ab = max(1e-6, (bx2 - bx1) * (by2 - by1))
    return inter / (aa + ab - inter + 1e-6)


def box_in_any_polygon(box: dict[str, Any], polys: list[list[list[float]]]) -> bool:
    cx, cy = box_center(box)
    return any(len(poly) >= 3 and point_in_polygon(cx, cy, poly) for poly in polys)


def polygon_to_mask(poly: list[list[float]], width: int, height: int):
    import cv2
    import numpy as np

    mask = np.zeros((height, width), dtype=np.uint8)
    if len(poly) < 3:
        return mask
    pts = np.array(
        [[int(round(float(p[0]) * width)), int(round(float(p[1]) * height))] for p in poly],
        dtype=np.int32,
    )
    cv2.fillPoly(mask, [pts], 255)
    return mask


# ------------------------------------------------------------------
# Fire / Smoke temporal confirmation filter
# ------------------------------------------------------------------
@dataclass
class _FireCluster:
    label: str
    bbox: dict[str, float]
    hits: deque[tuple[float, float, float, float, float]] = field(default_factory=lambda: deque(maxlen=20))
    # (ts, conf, cx, cy, area)
    dynamic_hits: int = 0
    last_ts: float = 0.0
    last_alert_ts: float = -1e9


class FireSmokeTemporalFilter:
    """Suppresses single-frame glitches and static orange/red office items."""

    WINDOW_SEC = 8.0

    def __init__(self) -> None:
        self._clusters: list[_FireCluster] = []

    def reset(self) -> None:
        self._clusters.clear()

    def update(
        self,
        detections: list[dict[str, Any]],
        *,
        now_ts: float,
        fire_ignore_zones: list[list[list[float]]],
        confirm_frames: int = 4,
        frame_diff_fn=None,
    ) -> list[dict[str, Any]]:
        """Process one batch of raw detections and return confirmed fire/smoke alerts."""
        confirm_n = max(1, int(confirm_frames))
        # Prune stale clusters
        self._clusters = [c for c in self._clusters if (now_ts - c.last_ts) <= self.WINDOW_SEC]

        emitted: list[dict[str, Any]] = []
        for det in detections:
            label = "smoke" if det.get("label") == "smoke" else "fire"
            area = box_area(det)
            if area < 0.0005:
                continue
            if box_in_any_polygon(det, fire_ignore_zones):
                continue

            conf = float(det.get("conf", 0.0))
            cx, cy = box_center(det)
            matched: _FireCluster | None = None
            best_score = 0.0
            for c in self._clusters:
                if c.label != label:
                    continue
                iou = bbox_iou(c.bbox, det)
                pcx, pcy = box_center(c.bbox)
                dist = math.hypot(cx - pcx, cy - pcy)
                if iou >= 0.20 or dist <= 0.12:
                    score = iou + max(0.0, 0.2 - dist)
                    if score > best_score:
                        best_score = score
                        matched = c

            if matched is None:
                matched = _FireCluster(
                    label=label,
                    bbox={k: float(det[k]) for k in ("x1", "y1", "x2", "y2")},
                    last_ts=now_ts,
                )
                self._clusters.append(matched)

            # Check dynamic flicker/growth to filter static red/orange objects (e.g. bag/hydrant/lamps)
            is_dynamic = conf >= 0.78
            if not is_dynamic and matched.hits:
                _, _, pcx, pcy, parea = matched.hits[-1]
                pos_delta = math.hypot(cx - pcx, cy - pcy)
                area_ratio = abs(area - parea) / max(parea, 1e-6)
                if pos_delta >= 0.015 or area_ratio >= 0.08:
                    is_dynamic = True
            if not is_dynamic and frame_diff_fn is not None:
                try:
                    if float(frame_diff_fn(det)) >= 3.5:
                        is_dynamic = True
                except Exception:
                    pass

            if is_dynamic:
                matched.dynamic_hits += 1

            matched.hits.append((now_ts, conf, cx, cy, area))
            matched.bbox = {k: float(det[k]) for k in ("x1", "y1", "x2", "y2")}
            matched.last_ts = now_ts

            recent = [h for h in matched.hits if (now_ts - h[0]) <= self.WINDOW_SEC]
            if (
                len(recent) >= confirm_n
                and (matched.dynamic_hits >= 1 or conf >= 0.78)
                and (now_ts - matched.last_alert_ts) >= self.WINDOW_SEC
            ):
                avg_conf = sum(h[1] for h in recent) / len(recent)
                matched.last_alert_ts = now_ts
                emitted.append(
                    {
                        "alert_type": label,
                        "severity": "critical" if label == "fire" else "warning",
                        "title": "检测到疑似明火" if label == "fire" else "检测到疑似烟雾",
                        "summary": f"连续 {len(recent)} 帧检测到{('明火' if label == 'fire' else '烟雾')}特征（动态变化确认）",
                        "confidence": round(max(conf, avg_conf), 3),
                        "zone_name": "",
                        "bbox": [matched.bbox],
                        "meta": {"hits": len(recent), "dynamic_hits": matched.dynamic_hits},
                    }
                )
        return emitted


# ------------------------------------------------------------------
# Person fall tracker (pure state machine, testable without cv2)
# ------------------------------------------------------------------
@dataclass
class _PoseTrack:
    track_id: int
    bbox: dict[str, float]
    last_ts: float
    misses: int = 0
    history: deque[tuple[float, float | None, float, bool]] = field(default_factory=lambda: deque(maxlen=30))
    # (ts, head_y, aspect_ratio, is_fallen_pose)
    first_fallen_ts: float | None = None
    had_rapid_drop: bool = False
    alerted: bool = False


class PersonFallTracker:
    """Tracks pose detections and emits ``person_fall`` only after sustained fallen posture."""

    def __init__(self) -> None:
        self._next_id = 1
        self._tracks: dict[int, _PoseTrack] = {}

    def reset(self) -> None:
        self._tracks.clear()

    def update(
        self,
        detections: list[dict[str, Any]],
        *,
        now_ts: float,
        ignore_zones: list[list[list[float]]] | None = None,
        confirm_sec: float = 3.5,
    ) -> list[dict[str, Any]]:
        zones = ignore_zones or []
        valid = [d for d in detections if not box_in_any_polygon(d, zones)]

        track_ids = list(self._tracks.keys())
        unmatched_t = set(track_ids)
        unmatched_d = set(range(len(valid)))
        pairs: list[tuple[float, int, int]] = []

        for tid in track_ids:
            tr = self._tracks[tid]
            tcx, tcy = box_center(tr.bbox)
            for di, det in enumerate(valid):
                iou = bbox_iou(tr.bbox, det)
                dcx, dcy = box_center(det)
                dist = math.hypot(dcx - tcx, dcy - tcy)
                if iou >= 0.15 or dist <= 0.14:
                    pairs.append((iou + max(0.0, 0.25 - dist), tid, di))

        pairs.sort(key=lambda x: x[0], reverse=True)
        matched: list[tuple[int, int]] = []
        for _, tid, di in pairs:
            if tid in unmatched_t and di in unmatched_d:
                matched.append((tid, di))
                unmatched_t.remove(tid)
                unmatched_d.remove(di)

        emitted: list[dict[str, Any]] = []

        def _apply_pose(tr: _PoseTrack, det: dict[str, Any]) -> None:
            pose = det if "is_fallen_pose" in det else analyze_pose_fall(det)
            is_fallen = bool(pose.get("is_fallen_pose"))
            ar = float(pose.get("aspect_ratio", 0.0))
            head_y = pose.get("head_y")
            tr.bbox = {k: float(det[k]) for k in ("x1", "y1", "x2", "y2")}
            tr.last_ts = now_ts
            tr.misses = 0

            # Detect rapid drop in last 1.5s
            if is_fallen:
                for pts, phead, par, pfall in tr.history:
                    if (now_ts - pts) <= 1.8 and not pfall:
                        if par < 0.90 and ar >= 1.20:
                            tr.had_rapid_drop = True
                        if phead is not None and head_y is not None and (float(head_y) - float(phead)) >= 0.10:
                            tr.had_rapid_drop = True
                if tr.first_fallen_ts is None:
                    tr.first_fallen_ts = now_ts
            else:
                tr.first_fallen_ts = None
                tr.had_rapid_drop = False
                tr.alerted = False

            tr.history.append((now_ts, float(head_y) if head_y is not None else None, ar, is_fallen))

            if is_fallen and tr.first_fallen_ts is not None and not tr.alerted:
                fallen_dur = now_ts - tr.first_fallen_ts
                threshold = float(confirm_sec) if tr.had_rapid_drop else (float(confirm_sec) + 1.5)
                if fallen_dur >= threshold:
                    tr.alerted = True
                    emitted.append(
                        {
                            "alert_type": "person_fall",
                            "severity": "critical",
                            "title": "检测到人员疑似跌倒",
                            "summary": (
                                f"人员保持倒地姿态已持续 {fallen_dur:.1f} 秒"
                                + ("（检测到快速下坠）" if tr.had_rapid_drop else "（静止倒地确认）")
                            ),
                            "confidence": round(float(det.get("conf", 0.6)), 3),
                            "zone_name": "",
                            "bbox": [tr.bbox],
                            "meta": {
                                "track_id": tr.track_id,
                                "fallen_sec": round(fallen_dur, 1),
                                "had_rapid_drop": tr.had_rapid_drop,
                                "torso_angle_deg": pose.get("torso_angle_deg"),
                                "aspect_ratio": ar,
                                "reason": pose.get("reason", ""),
                            },
                        }
                    )

        for tid, di in matched:
            _apply_pose(self._tracks[tid], valid[di])

        for di in unmatched_d:
            tid = self._next_id
            self._next_id += 1
            tr = _PoseTrack(
                track_id=tid,
                bbox={k: float(valid[di][k]) for k in ("x1", "y1", "x2", "y2")},
                last_ts=now_ts,
            )
            self._tracks[tid] = tr
            _apply_pose(tr, valid[di])

        for tid in list(unmatched_t):
            tr = self._tracks[tid]
            tr.misses += 1
            if (now_ts - tr.last_ts) > 4.0:
                del self._tracks[tid]

        return emitted


# ------------------------------------------------------------------
# Trophy / plaque rack watcher (D2 showcase baseline + fall trigger)
# ------------------------------------------------------------------
class TrophyRackWatcher:
    """Monitors fixed display racks (e.g. D2 trophy/plaque shelf) via baseline diff + drop motion."""

    def __init__(self, zone_name: str, polygon: list[list[float]]) -> None:
        self.zone_name = zone_name
        self.polygon = polygon
        self._mask = None
        self._roi_area = 1
        self._ref_gray = None
        self._ref_edge = None
        self._prev_gray = None
        self._last_person_ts = -1e9
        self._change_since_ts: float | None = None
        self._last_drop_motion_ts = -1e9
        self._last_alert_ts = -1e9
        self._prev_frame_mean: float | None = None
        self._last_motion_center: tuple[float, float] | None = None

    def reset_baseline(self) -> None:
        self._ref_gray = None
        self._ref_edge = None
        self._prev_gray = None
        self._change_since_ts = None
        self._last_drop_motion_ts = -1e9
        self._last_motion_center = None

    def _ensure_mask(self, h: int, w: int) -> None:
        if self._mask is None or self._mask.shape != (h, w):
            self._mask = polygon_to_mask(self.polygon, w, h)
            self._roi_area = max(1, int((self._mask > 0).sum()))
            self.reset_baseline()

    def _person_overlaps_roi(self, person_boxes: list[dict[str, Any]]) -> bool:
        xs = [p[0] for p in self.polygon]
        ys = [p[1] for p in self.polygon]
        pad = 0.04
        rx1, rx2 = max(0.0, min(xs) - pad), min(1.0, max(xs) + pad)
        ry1, ry2 = max(0.0, min(ys) - pad), min(1.0, max(ys) + pad)
        roi_box = {"x1": rx1, "y1": ry1, "x2": rx2, "y2": ry2}
        return any(bbox_iou(roi_box, pb) > 0.02 for pb in person_boxes)

    def _normalize_gray(self, gray):
        import cv2
        import numpy as np

        g = cv2.GaussianBlur(gray, (5, 5), 0).astype(np.float32)
        vals = g[self._mask > 0]
        mean = float(vals.mean()) if vals.size else float(g.mean())
        return g - mean

    def update(
        self,
        frame_bgr,
        *,
        now_ts: float,
        person_boxes: list[dict[str, Any]],
        sensitivity: float = 0.55,
    ) -> dict[str, Any] | None:
        import cv2
        import numpy as np

        h, w = frame_bgr.shape[:2]
        self._ensure_mask(h, w)
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        frame_mean = float(gray.mean())

        # Global lighting flip guard (lights toggled / day-night switch)
        if self._prev_frame_mean is not None and abs(frame_mean - self._prev_frame_mean) > 22.0:
            self._prev_frame_mean = frame_mean
            self.reset_baseline()
            return None
        self._prev_frame_mean = frame_mean

        norm_g = self._normalize_gray(gray)
        sx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        sy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        edge = cv2.magnitude(sx, sy)

        if self._ref_gray is None or self._ref_edge is None:
            self._ref_gray = norm_g.copy()
            self._ref_edge = edge.copy()
            self._prev_gray = gray.copy()
            return None

        person_present = self._person_overlaps_roi(person_boxes)
        if person_present:
            self._last_person_ts = now_ts

        # Frame-to-frame motion inside ROI
        roi_motion_val = 0.0
        if self._prev_gray is not None:
            fdiff = cv2.absdiff(gray, self._prev_gray)
            fdiff_roi = cv2.bitwise_and(fdiff, fdiff, mask=self._mask)
            roi_motion_val = float(fdiff_roi[self._mask > 0].mean())

            # Path A: detect fast downward blob inside ROI when no person overlaps
            if not person_present:
                _, th = cv2.threshold(fdiff_roi, 24, 255, cv2.THRESH_BINARY)
                contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                best_blob = None
                best_area = 0.0
                for cnt in contours:
                    area = cv2.contourArea(cnt)
                    if area < self._roi_area * 0.002 or area > self._roi_area * 0.45:
                        continue
                    if area > best_area:
                        x, y, bw, bh = cv2.boundingRect(cnt)
                        best_area = area
                        best_blob = ((x + bw * 0.5) / w, (y + bh * 0.5) / h)
                if best_blob is not None:
                    if self._last_motion_center is not None:
                        dx = best_blob[0] - self._last_motion_center[0]
                        dy = best_blob[1] - self._last_motion_center[1]
                        if dy >= 0.025 and dy >= 1.3 * abs(dx):
                            self._last_drop_motion_ts = now_ts
                    self._last_motion_center = best_blob
                else:
                    self._last_motion_center = None

        self._prev_gray = gray.copy()

        # Skip structural check while a person is right in front of the rack
        if person_present:
            self._change_since_ts = None
            return None

        # Structural diff against baseline
        sens = max(0.1, min(0.95, float(sensitivity)))
        diff_thresh = 34.0 - sens * 18.0  # sens=0.55 -> ~24.1
        edge_thresh = 70.0 - sens * 34.0  # sens=0.55 -> ~51.3
        min_blob_ratio = max(0.0018, 0.007 - sens * 0.006)

        gdiff = np.abs(norm_g - self._ref_gray)
        ediff = np.abs(edge - self._ref_edge)
        changed = ((gdiff > diff_thresh) & (ediff > edge_thresh * 0.55)) | (ediff > edge_thresh * 1.15)
        changed_u8 = np.where((self._mask > 0) & changed, 255, 0).astype(np.uint8)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        changed_u8 = cv2.morphologyEx(changed_u8, cv2.MORPH_OPEN, kernel)
        changed_u8 = cv2.morphologyEx(changed_u8, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(changed_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        biggest_box = None
        biggest_area = 0.0
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area >= self._roi_area * min_blob_ratio and area > biggest_area:
                biggest_area = area
                x, y, bw, bh = cv2.boundingRect(cnt)
                biggest_box = {
                    "x1": round(x / w, 4),
                    "y1": round(y / h, 4),
                    "x2": round((x + bw) / w, 4),
                    "y2": round((y + bh) / h, 4),
                }

        calm_since_person = (now_ts - self._last_person_ts) >= 3.0
        if biggest_box is not None and calm_since_person:
            if self._change_since_ts is None:
                self._change_since_ts = now_ts
            changed_dur = now_ts - self._change_since_ts
            fast_drop_hit = (now_ts - self._last_drop_motion_ts) <= 1.4 and changed_dur >= 0.4
            static_shift_hit = changed_dur >= 3.0
            if (fast_drop_hit or static_shift_hit) and (now_ts - self._last_alert_ts) >= 5.0:
                self._last_alert_ts = now_ts
                self._change_since_ts = None
                ratio = biggest_area / self._roi_area
                conf = min(0.95, 0.58 + ratio * 4.0)
                # Re-anchor baseline after alerting so the displaced state won't loop forever
                self._ref_gray = norm_g.copy()
                self._ref_edge = edge.copy()
                return {
                    "alert_type": "trophy_drop",
                    "severity": "warning",
                    "title": f"{self.zone_name}异常变动",
                    "summary": (
                        "检测到快速下坠运动并伴随展架结构变化"
                        if fast_drop_hit
                        else f"检测到展示架出现持续缺块/倾倒变化（约占区域 {ratio * 100:.1f}%）"
                    ),
                    "confidence": round(conf, 3),
                    "zone_name": self.zone_name,
                    "bbox": [biggest_box],
                    "meta": {
                        "mode": "fast_drop" if fast_drop_hit else "baseline_diff",
                        "changed_ratio": round(ratio, 4),
                    },
                }
        else:
            self._change_since_ts = None
            # Slowly adapt baseline when scene is calm and person-free
            if roi_motion_val < 2.2 and calm_since_person:
                cv2.accumulateWeighted(norm_g, self._ref_gray, 0.005)
                cv2.accumulateWeighted(edge, self._ref_edge, 0.005)
        return None


# ------------------------------------------------------------------
# Desk object drop watcher
# ------------------------------------------------------------------
@dataclass
class _DropTrack:
    track_id: int
    points: deque[tuple[float, float, float, dict[str, float], float, float]] = field(
        default_factory=lambda: deque(maxlen=15)
    )
    # (ts, cx, cy, bbox, norm_area, edge_gain)
    down_streak: int = 0
    misses: int = 0
    alerted: bool = False


class DeskDropWatcher:
    """Detects fast downward-falling non-person objects inside desk/table ROIs."""

    def __init__(self, zone_name: str, polygon: list[list[float]] | None = None) -> None:
        self.zone_name = zone_name
        self.polygon = polygon
        self._mask = None
        self._mog = None
        self._next_id = 1
        self._tracks: dict[int, _DropTrack] = {}
        self._last_alert_ts = -1e9
        self._frames_seen = 0
        self._person_history: deque[tuple[float, list[dict[str, Any]]]] = deque(maxlen=12)

    def reset_baseline(self) -> None:
        self._mog = None
        self._tracks.clear()
        self._frames_seen = 0
        self._person_history.clear()

    def _ensure_init(self, h: int, w: int) -> None:
        import cv2

        if self._mog is None:
            self._mog = cv2.createBackgroundSubtractorMOG2(history=250, varThreshold=36, detectShadows=True)
            self._mog.setShadowThreshold(0.55)
        if self.polygon and (self._mask is None or self._mask.shape != (h, w)):
            self._mask = polygon_to_mask(self.polygon, w, h)

    @staticmethod
    def is_shadow_or_reflection(*, luma_ratio: float, delta_chroma: float, edge_gain: float) -> bool:
        """Pure filter rejecting cast shadows and soft glossy reflections."""
        if edge_gain < 22.0 and delta_chroma < 10.0:
            return True
        if 0.40 <= luma_ratio <= 0.96 and delta_chroma < 14.0 and edge_gain < 36.0:
            return True
        return False

    @staticmethod
    def evaluate_drop_track(
        *,
        points: list[tuple[float, float, float, dict[str, float], float, float]],
        down_streak: int,
        sensitivity: float,
        near_person_corridor: bool,
    ) -> tuple[bool, dict[str, Any]]:
        """Evaluate whether a tracked blob exhibits physically plausible free-fall drop kinematics."""
        sens = max(0.1, min(0.95, float(sensitivity)))
        min_dy = 0.13 - sens * 0.06  # sens=0.50 -> 0.10
        min_vel = 0.36 - sens * 0.18  # sens=0.50 -> 0.27 /s
        min_dt = 0.18
        max_dt = 0.95

        if len(points) < 3 or down_streak < 2:
            return False, {}

        t0, x0, y0, _, _, _ = points[0]
        t1, x1, y1, _, _, _ = points[-1]
        dt = t1 - t0
        total_dy = y1 - y0
        total_dx = abs(x1 - x0)
        vel = total_dy / max(0.05, dt)
        avg_edge = sum(float(p[5]) for p in points) / len(points)

        meta = {
            "total_dy": round(total_dy, 4),
            "total_dx": round(total_dx, 4),
            "velocity": round(vel, 3),
            "duration_sec": round(dt, 2),
            "edge_gain": round(avg_edge, 1),
        }

        if not (min_dt <= dt <= max_dt):
            return False, meta
        if total_dy < min_dy or total_dy < 2.0 * total_dx or vel < min_vel:
            return False, meta
        if near_person_corridor and (vel < max(min_vel * 1.35, 0.36) or avg_edge < 45.0):
            return False, meta
        return True, meta

    @staticmethod
    def _box_in_person_corridor(box: dict[str, float], recent_person_boxes: list[dict[str, Any]]) -> bool:
        """Return True if box sits beside or just below a person's torso/legs (shadow/reflection zone)."""
        cx, cy = box_center(box)
        for pb in recent_person_boxes:
            px1, py1, px2, py2 = float(pb["x1"]), float(pb["y1"]), float(pb["x2"]), float(pb["y2"])
            ph = max(0.0, py2 - py1)
            if (px1 - 0.15) <= cx <= (px2 + 0.15) and (py1 + 0.25 * ph) <= cy <= (py2 + 0.18 * ph):
                return True
        return False

    def update(
        self,
        frame_bgr,
        *,
        now_ts: float,
        person_boxes: list[dict[str, Any]],
        ignore_zones: list[list[list[float]]] | None = None,
        sensitivity: float = 0.50,
    ) -> dict[str, Any] | None:
        import cv2
        import numpy as np

        h, w = frame_bgr.shape[:2]
        self._ensure_init(h, w)
        raw_fg = self._mog.apply(frame_bgr, learningRate=0.015)
        self._frames_seen += 1

        self._person_history.append((now_ts, list(person_boxes)))
        while self._person_history and (now_ts - self._person_history[0][0]) > 1.0:
            self._person_history.popleft()

        # Background warmup guard
        if self._frames_seen < 25:
            return None

        # Strict non-shadow foreground (ignore MOG2 shadow value 127)
        fg = np.where(raw_fg > 200, 255, 0).astype(np.uint8)

        # Global lighting glitch guard
        if float((fg > 0).mean()) > 0.20:
            self._tracks.clear()
            return None

        if self._mask is not None:
            fg = cv2.bitwise_and(fg, fg, mask=self._mask)

        # Mask out current person boxes generously
        for pb in person_boxes:
            pw = float(pb["x2"]) - float(pb["x1"])
            ph = float(pb["y2"]) - float(pb["y1"])
            pad_x = max(0.03, pw * 0.25)
            pad_top = max(0.02, ph * 0.12)
            pad_bot = max(0.03, ph * 0.18)
            px1 = max(0, int((float(pb["x1"]) - pad_x) * w))
            py1 = max(0, int((float(pb["y1"]) - pad_top) * h))
            px2 = min(w, int((float(pb["x2"]) + pad_x) * w))
            py2 = min(h, int((float(pb["y2"]) + pad_bot) * h))
            fg[py1:py2, px1:px2] = 0

        # Mask out recent person trails (<= 0.8s) to suppress walking ghost blobs
        recent_persons: list[dict[str, Any]] = []
        for ts, pbs in self._person_history:
            if (now_ts - ts) <= 0.8:
                recent_persons.extend(pbs)
                for pb in pbs:
                    pw = float(pb["x2"]) - float(pb["x1"])
                    ph = float(pb["y2"]) - float(pb["y1"])
                    pad_x = max(0.02, pw * 0.16)
                    pad_top = max(0.015, ph * 0.10)
                    pad_bot = max(0.02, ph * 0.12)
                    px1 = max(0, int((float(pb["x1"]) - pad_x) * w))
                    py1 = max(0, int((float(pb["y1"]) - pad_top) * h))
                    px2 = min(w, int((float(pb["x2"]) + pad_x) * w))
                    py2 = min(h, int((float(pb["y2"]) + pad_bot) * h))
                    fg[py1:py2, px1:px2] = 0

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, kernel)
        contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        bg_bgr = self._mog.getBackgroundImage()
        frame_area = float(w * h)
        zones = ignore_zones or []
        cands: list[tuple[float, float, dict[str, float], float, float]] = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            norm_area = area / frame_area
            if norm_area < 0.0005 or norm_area > 0.035:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            box = {
                "x1": round(x / w, 4),
                "y1": round(y / h, 4),
                "x2": round((x + bw) / w, 4),
                "y2": round((y + bh) / h, 4),
            }
            if zones and box_in_any_polygon(box, zones):
                continue

            edge_gain = 60.0
            if bg_bgr is not None and bw > 0 and bh > 0:
                p_cur = frame_bgr[y : y + bh, x : x + bw]
                p_bg = bg_bgr[y : y + bh, x : x + bw]
                cur_ycc = cv2.cvtColor(p_cur, cv2.COLOR_BGR2YCrCb).astype(np.float32)
                bg_ycc = cv2.cvtColor(p_bg, cv2.COLOR_BGR2YCrCb).astype(np.float32)
                cur_y = float(cur_ycc[:, :, 0].mean())
                bg_y = max(1.0, float(bg_ycc[:, :, 0].mean()))
                luma_ratio = cur_y / bg_y
                d_cr = float(np.abs(cur_ycc[:, :, 1] - bg_ycc[:, :, 1]).mean())
                d_cb = float(np.abs(cur_ycc[:, :, 2] - bg_ycc[:, :, 2]).mean())
                delta_chroma = math.hypot(d_cr, d_cb)

                cur_g = cv2.cvtColor(p_cur, cv2.COLOR_BGR2GRAY)
                bg_g = cv2.cvtColor(p_bg, cv2.COLOR_BGR2GRAY)
                cur_mag = cv2.magnitude(
                    cv2.Sobel(cur_g, cv2.CV_32F, 1, 0, ksize=3),
                    cv2.Sobel(cur_g, cv2.CV_32F, 0, 1, ksize=3),
                )
                bg_mag = cv2.magnitude(
                    cv2.Sobel(bg_g, cv2.CV_32F, 1, 0, ksize=3),
                    cv2.Sobel(bg_g, cv2.CV_32F, 0, 1, ksize=3),
                )
                edge_gain = float(np.abs(cur_mag - bg_mag).mean())

                if self.is_shadow_or_reflection(
                    luma_ratio=luma_ratio,
                    delta_chroma=delta_chroma,
                    edge_gain=edge_gain,
                ):
                    continue

            cx, cy = box_center(box)
            cands.append((cx, cy, box, norm_area, edge_gain))

        unmatched_t = set(self._tracks.keys())
        unmatched_c = set(range(len(cands)))
        pairs: list[tuple[float, int, int]] = []
        for tid in unmatched_t:
            tr = self._tracks[tid]
            if not tr.points:
                continue
            _, px, py, _, prev_area, _ = tr.points[-1]
            for ci, (cx, cy, _, norm_area, _) in enumerate(cands):
                dx = cx - px
                dy = cy - py
                dist = math.hypot(dx, dy)
                area_ratio = norm_area / max(prev_area, 1e-6)
                if dist <= 0.18 and dy >= -0.015 and 0.25 <= area_ratio <= 4.0:
                    pairs.append((-dist, tid, ci))
        pairs.sort(key=lambda x: x[0], reverse=True)
        emitted: dict[str, Any] | None = None

        matched_t: set[int] = set()
        for _, tid, ci in pairs:
            if tid in matched_t or ci not in unmatched_c:
                continue
            matched_t.add(tid)
            unmatched_t.discard(tid)
            unmatched_c.discard(ci)
            tr = self._tracks[tid]
            cx, cy, box, norm_area, edge_gain = cands[ci]
            _, _, py, _, _, _ = tr.points[-1]
            if cy > py + 0.015:
                tr.down_streak += 1
            else:
                tr.down_streak = max(0, tr.down_streak - 1)
            tr.points.append((now_ts, cx, cy, box, norm_area, edge_gain))
            tr.misses = 0

            if (
                emitted is None
                and not tr.alerted
                and (now_ts - self._last_alert_ts) >= 5.0
            ):
                start_box = tr.points[0][3]
                end_box = tr.points[-1][3]
                near_corridor = self._box_in_person_corridor(start_box, recent_persons) or self._box_in_person_corridor(
                    end_box, recent_persons
                )
                passed, meta = self.evaluate_drop_track(
                    points=list(tr.points),
                    down_streak=tr.down_streak,
                    sensitivity=sensitivity,
                    near_person_corridor=near_corridor,
                )
                if passed:
                    tr.alerted = True
                    self._last_alert_ts = now_ts
                    total_dy = float(meta["total_dy"])
                    vel = float(meta["velocity"])
                    conf = min(0.90, 0.50 + total_dy * 3.0)
                    emitted = {
                        "alert_type": "desk_drop",
                        "severity": "warning",
                        "title": f"{self.zone_name}物品疑似跌落",
                        "summary": f"检测到非人体目标垂直快速下落（位移 {total_dy * 100:.1f}% 画面高度，速度 {vel:.2f}/s）",
                        "confidence": round(conf, 3),
                        "zone_name": self.zone_name,
                        "bbox": [end_box],
                        "meta": meta,
                    }

        for ci in unmatched_c:
            cx, cy, box, norm_area, edge_gain = cands[ci]
            tid = self._next_id
            self._next_id += 1
            tr = _DropTrack(track_id=tid)
            tr.points.append((now_ts, cx, cy, box, norm_area, edge_gain))
            self._tracks[tid] = tr

        for tid in list(unmatched_t):
            tr = self._tracks[tid]
            tr.misses += 1
            if tr.misses >= 3 or (tr.points and (now_ts - tr.points[-1][0]) > 1.2):
                del self._tracks[tid]

        return emitted


# ------------------------------------------------------------------
# Frame annotation helper
# ------------------------------------------------------------------
def _annotate_alert_frame(frame_bgr, boxes: list[dict[str, Any]], alert_type: str) -> bytes:
    import cv2

    canvas = frame_bgr.copy()
    h, w = canvas.shape[:2]
    color_map = {
        "fire": (30, 30, 235),
        "smoke": (60, 165, 245),
        "person_fall": (20, 60, 240),
        "trophy_drop": (0, 180, 245),
        "desk_drop": (245, 160, 30),
    }
    label_map = {
        "fire": "FIRE",
        "smoke": "SMOKE",
        "person_fall": "FALL",
        "trophy_drop": "TROPHY",
        "desk_drop": "DROP",
    }
    color = color_map.get(alert_type, (0, 180, 255))
    tag = label_map.get(alert_type, "ALERT")
    for b in boxes:
        x1 = int(round(max(0.0, min(1.0, float(b.get("x1", 0)))) * w))
        y1 = int(round(max(0.0, min(1.0, float(b.get("y1", 0)))) * h))
        x2 = int(round(max(0.0, min(1.0, float(b.get("x2", 0)))) * w))
        y2 = int(round(max(0.0, min(1.0, float(b.get("y2", 0)))) * h))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        ty = max(18, y1 - 6)
        cv2.putText(canvas, tag, (x1, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
    ok, buf = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    return buf.tobytes() if ok else b""


# ------------------------------------------------------------------
# Background multi-channel safety worker
# ------------------------------------------------------------------
class SafetyMonitorWorker:
    """Runs RTSP substream safety analysis across all enabled channels."""

    SUB_W = 768
    SUB_H = 432
    FRAME_BYTES = SUB_W * SUB_H * 3

    def __init__(
        self,
        settings: Settings,
        db: Database,
        nvr: NVRClient,
        fire_detector: FireSmokeDetector,
        pose_detector: PoseFallDetector,
        notifier: AlertNotifier,
        events_bus,
        people_detector: Any | None = None,
    ) -> None:
        self.settings = settings
        self.db = db
        self.nvr = nvr
        self.fire_detector = fire_detector
        self.pose_detector = pose_detector
        self.notifier = notifier
        self.events = events_bus
        self.people_detector = people_detector

        self._cfg_lock = threading.Lock()
        self._cfg = self.db.get_safety_config()
        self._stop_event = threading.Event()
        self._workers_lock = threading.Lock()
        self._workers: dict[int, tuple[threading.Event, threading.Thread]] = {}
        self._reset_flags: dict[int, threading.Event] = {}
        self._channel_status: dict[int, dict[str, Any]] = {}
        self._cooldown_lock = threading.Lock()
        self._last_alert_ts: dict[tuple[int, str], float] = {}
        self._push_executor: ThreadPoolExecutor | None = None

    def start(self) -> None:
        if not self.settings.safety_enabled:
            logger.info("Safety monitor disabled by SAFETY_ENABLED=false")
            return
        self._stop_event.clear()
        self._push_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="safety-push")
        self.sync_workers()

    def stop(self) -> None:
        self._stop_event.set()
        with self._workers_lock:
            entries = list(self._workers.values())
            self._workers.clear()
        for ev, _ in entries:
            ev.set()
        for _, th in entries:
            th.join(timeout=4)
        if self._push_executor:
            self._push_executor.shutdown(wait=False, cancel_futures=True)
            self._push_executor = None

    def reload_config(self) -> dict[str, Any]:
        with self._cfg_lock:
            self._cfg = self.db.get_safety_config()
            cfg = dict(self._cfg)
        if self.settings.safety_enabled and not self._stop_event.is_set():
            self.sync_workers()
        return cfg

    def reset_baseline(self, channel_id: int) -> None:
        with self._workers_lock:
            ev = self._reset_flags.setdefault(int(channel_id), threading.Event())
            ev.set()

    def get_status(self) -> dict[str, Any]:
        with self._cfg_lock:
            enabled = bool(self._cfg.get("enabled", True)) and self.settings.safety_enabled
            channels = list(self._cfg.get("channels") or [])
        with self._workers_lock:
            ch_states = {str(ch): dict(st) for ch, st in self._channel_status.items()}
            running = sum(1 for st in ch_states.values() if st.get("state") == "running")
        return {
            "enabled": enabled,
            "configured_channels": channels,
            "running_channels": running,
            "fire_loaded": self.fire_detector.loaded,
            "fire_model": self.fire_detector.model_path_used,
            "pose_loaded": self.pose_detector.loaded,
            "pose_model": self.pose_detector.model_path_used,
            "channels": ch_states,
        }

    def sync_workers(self) -> None:
        with self._cfg_lock:
            enabled = bool(self._cfg.get("enabled", True)) and self.settings.safety_enabled
            desired = set(int(c) for c in (self._cfg.get("channels") or [])) if enabled else set()
            valid = set(self.settings.channel_ids)
            desired &= valid

        with self._workers_lock:
            for ch in list(self._workers.keys()):
                if ch not in desired:
                    ev, _ = self._workers.pop(ch)
                    ev.set()
                    self._channel_status[ch] = {
                        "state": "stopped",
                        "last_frame_at": self._channel_status.get(ch, {}).get("last_frame_at", ""),
                        "last_error": "",
                    }
            to_start = [ch for ch in sorted(desired) if ch not in self._workers]

        for idx, ch in enumerate(to_start):
            if self._stop_event.is_set():
                break
            if idx > 0:
                time.sleep(0.4)
            with self._workers_lock:
                if ch in self._workers:
                    continue
                ev = threading.Event()
                self._reset_flags.setdefault(ch, threading.Event())
                th = threading.Thread(
                    target=self._channel_loop,
                    args=(ch, ev),
                    name=f"safety-d{ch}",
                    daemon=True,
                )
                self._workers[ch] = (ev, th)
                self._channel_status[ch] = {
                    "state": "connecting",
                    "last_frame_at": self._channel_status.get(ch, {}).get("last_frame_at", ""),
                    "last_error": "",
                }
                th.start()

    def _emit_alert(self, channel_id: int, frame_bgr, event_data: dict[str, Any], cfg: dict[str, Any]) -> None:
        alert_type = str(event_data["alert_type"])
        cooldown = max(5.0, float(cfg.get("cooldown_sec", 60)))
        now_mono = time.monotonic()
        key = (channel_id, alert_type)
        with self._cooldown_lock:
            if (now_mono - self._last_alert_ts.get(key, -1e9)) < cooldown:
                return
            self._last_alert_ts[key] = now_mono

        now_dt = datetime.now(self.settings.tz)
        date_str = now_dt.strftime("%Y-%m-%d")
        event_time = now_dt.isoformat(timespec="seconds")
        ch_info = self.db.get_channel(channel_id)
        ch_name = ch_info["name"] if ch_info else f"通道 D{channel_id}"

        snap_rel = ""
        try:
            jpg = _annotate_alert_frame(frame_bgr, event_data.get("bbox") or [], alert_type)
            if jpg:
                day_dir = self.settings.alerts_path / date_str
                day_dir.mkdir(parents=True, exist_ok=True)
                fname = f"d{channel_id}_{alert_type}_{now_dt.strftime('%H%M%S')}_{uuid.uuid4().hex[:6]}.jpg"
                (day_dir / fname).write_bytes(jpg)
                snap_rel = f"alerts/{date_str}/{fname}"
        except Exception as exc:
            logger.warning("Save safety alert snapshot failed on D%s: %s", channel_id, exc)

        saved = self.db.insert_safety_alert(
            date_str=date_str,
            event_time=event_time,
            channel_id=channel_id,
            channel_name=ch_name,
            alert_type=alert_type,
            severity=str(event_data.get("severity") or "warning"),
            title=str(event_data.get("title") or alert_type),
            summary=str(event_data.get("summary") or ""),
            confidence=float(event_data.get("confidence") or 0.0),
            zone_name=str(event_data.get("zone_name") or ""),
            bbox=event_data.get("bbox") or [],
            meta=event_data.get("meta") or {},
            snapshot_path=snap_rel,
            status="open",
            push_status="pending",
            push_detail="",
        )
        self.events.publish("safety_alert", saved)
        logger.warning(
            "Safety alert #%s D%s [%s]: %s (conf=%.2f)",
            saved["id"],
            channel_id,
            alert_type,
            saved["title"],
            saved["confidence"],
        )

        if self._push_executor:
            self._push_executor.submit(self._dispatch_push, saved, dict(cfg))

    def _dispatch_push(self, alert: dict[str, Any], cfg: dict[str, Any]) -> None:
        try:
            push_status, push_detail = self.notifier.send_alert(alert, cfg)
        except Exception as exc:
            push_status, push_detail = "failed", str(exc)
        updated = self.db.update_safety_alert_push(int(alert["id"]), push_status, push_detail)
        if updated:
            self.events.publish("safety_alert_update", updated)

    def _overlaps_yolo_person(self, frame_bgr, boxes: list[dict[str, Any]]) -> bool:
        """Secondary person-overlap verification via PeopleDetector before emitting object-drop alerts."""
        if not boxes or self.people_detector is None or not getattr(self.people_detector, "loaded", False):
            return False
        try:
            res = self.people_detector.detect_bgr(frame_bgr, conf=0.22, imgsz=640)
            pboxes = res.get("boxes") or []
        except Exception as exc:
            logger.debug("Safety secondary YOLO verify failed: %s", exc)
            return False
        for ab in boxes:
            cx, cy = box_center(ab)
            for pb in pboxes:
                if bbox_iou(ab, pb) >= 0.05:
                    return True
                px1, py1, px2, py2 = float(pb["x1"]), float(pb["y1"]), float(pb["x2"]), float(pb["y2"])
                pw = px2 - px1
                ph = py2 - py1
                if (px1 - pw * 0.18) <= cx <= (px2 + pw * 0.18) and (py1 - ph * 0.10) <= cy <= (py2 + ph * 0.15):
                    return True
        return False

    def _channel_loop(self, channel_id: int, ch_stop: threading.Event) -> None:
        import cv2
        import numpy as np

        fire_filter = FireSmokeTemporalFilter()
        fall_tracker = PersonFallTracker()
        trophy_watchers: dict[str, TrophyRackWatcher] = {}
        desk_watchers: dict[str, DeskDropWatcher] = {}
        reset_ev = self._reset_flags.setdefault(channel_id, threading.Event())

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
                "-threads",
                "1",
                "-i",
                rtsp_url,
                "-an",
                "-vf",
                f"fps={self.settings.safety_fps},scale={self.SUB_W}:{self.SUB_H}",
                "-pix_fmt",
                "bgr24",
                "-f",
                "rawvideo",
                "pipe:1",
            ]
            proc: subprocess.Popen[bytes] | None = None
            prev_gray = None
            last_fire_ts = 0.0
            last_pose_ts = 0.0
            last_person_boxes: list[dict[str, Any]] = []
            frame_idx = 0

            try:
                self._channel_status[channel_id] = {
                    "state": "connecting",
                    "last_frame_at": self._channel_status.get(channel_id, {}).get("last_frame_at", ""),
                    "last_error": "",
                }
                proc = subprocess.Popen(
                    cmd,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                )
                assert proc.stdout is not None
                while not self._stop_event.is_set() and not ch_stop.is_set():
                    buf = proc.stdout.read(self.FRAME_BYTES)
                    if not buf or len(buf) < self.FRAME_BYTES:
                        break
                    frame_idx += 1
                    if frame_idx <= 2:
                        continue

                    frame = np.frombuffer(buf, dtype=np.uint8).reshape((self.SUB_H, self.SUB_W, 3))
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    now_ts = time.monotonic()
                    now_iso = datetime.now(self.settings.tz).isoformat(timespec="seconds")
                    self._channel_status[channel_id] = {
                        "state": "running",
                        "last_frame_at": now_iso,
                        "last_error": "",
                    }

                    if reset_ev.is_set():
                        reset_ev.clear()
                        fire_filter.reset()
                        fall_tracker.reset()
                        for w in trophy_watchers.values():
                            w.reset_baseline()
                        for w in desk_watchers.values():
                            w.reset_baseline()

                    with self._cfg_lock:
                        cfg = dict(self._cfg)
                    ch_zones_map = cfg.get("channel_zones") or {}
                    ch_zones = ch_zones_map.get(str(channel_id)) or {}
                    fire_ignores = ch_zones.get("fire_ignore_zones") or []
                    watch_zones = ch_zones.get("watch_zones") or []
                    ch_row = self.db.get_channel(channel_id)
                    person_ignores = (ch_row.get("ignore_zones") if ch_row else None) or []

                    # Motion gating for GPU savings on quiet frames
                    motion_mean = 99.0
                    if prev_gray is not None:
                        motion_mean = float(cv2.absdiff(gray, prev_gray).mean())
                    is_calm = motion_mean < 1.8

                    # 1. Fire / Smoke detection
                    fire_interval = (
                        max(2.0, self.settings.safety_fire_interval_sec)
                        if is_calm
                        else self.settings.safety_fire_interval_sec
                    )
                    if (
                        cfg.get("fire_enabled", True)
                        and self.fire_detector.loaded
                        and (now_ts - last_fire_ts) >= fire_interval
                    ):
                        last_fire_ts = now_ts
                        raw_fire = self.fire_detector.detect_bgr(
                            frame,
                            fire_conf=float(cfg.get("fire_conf", 0.45)),
                            smoke_conf=float(cfg.get("smoke_conf", 0.42)),
                        )

                        def _box_diff(box: dict[str, Any]) -> float:
                            if prev_gray is None:
                                return 0.0
                            x1 = max(0, int(float(box["x1"]) * self.SUB_W))
                            y1 = max(0, int(float(box["y1"]) * self.SUB_H))
                            x2 = min(self.SUB_W, int(float(box["x2"]) * self.SUB_W))
                            y2 = min(self.SUB_H, int(float(box["y2"]) * self.SUB_H))
                            if x2 <= x1 or y2 <= y1:
                                return 0.0
                            return float(cv2.absdiff(gray[y1:y2, x1:x2], prev_gray[y1:y2, x1:x2]).mean())

                        for alert_ev in fire_filter.update(
                            raw_fire,
                            now_ts=now_ts,
                            fire_ignore_zones=fire_ignores,
                            confirm_frames=int(cfg.get("fire_confirm_frames", 4)),
                            frame_diff_fn=_box_diff,
                        ):
                            self._emit_alert(channel_id, frame, alert_ev, cfg)

                    # 2. Person Fall detection (also supplies fresh person bboxes to trophy/desk watchers)
                    fall_conf = float(cfg.get("fall_conf", 0.45))
                    pose_interval = 2.0 if is_calm else self.settings.safety_pose_interval_sec
                    watch_active = bool(watch_zones) and (
                        bool(cfg.get("desk_drop_enabled", True)) or bool(cfg.get("trophy_enabled", True))
                    )
                    need_pose = self.pose_detector.loaded and (
                        cfg.get("fall_enabled", True) or watch_active
                    ) and (
                        (now_ts - last_pose_ts) >= pose_interval
                        or (watch_active and motion_mean >= 1.0)
                    )
                    if need_pose:
                        last_pose_ts = now_ts
                        pose_dets = self.pose_detector.detect_bgr(
                            frame, conf=min(0.25, fall_conf)
                        )
                        last_person_boxes = pose_dets
                        if cfg.get("fall_enabled", True):
                            fall_dets = [d for d in pose_dets if float(d.get("conf", 0.0)) >= fall_conf]
                            for alert_ev in fall_tracker.update(
                                fall_dets,
                                now_ts=now_ts,
                                ignore_zones=person_ignores,
                                confirm_sec=float(cfg.get("fall_confirm_sec", 3.5)),
                            ):
                                self._emit_alert(channel_id, frame, alert_ev, cfg)

                    # 3. Trophy / plaque rack monitoring (e.g. D2)
                    trophy_zones = [z for z in watch_zones if z.get("kind") == "trophy"]
                    active_trophy_keys = set()
                    if cfg.get("trophy_enabled", True) and trophy_zones:
                        for idx, z in enumerate(trophy_zones):
                            key = f"{idx}:{z.get('name', '')}"
                            active_trophy_keys.add(key)
                            watcher = trophy_watchers.get(key)
                            if watcher is None or watcher.polygon != z.get("points"):
                                watcher = TrophyRackWatcher(str(z.get("name") or "奖杯/展架区"), z["points"])
                                trophy_watchers[key] = watcher
                            ev = watcher.update(
                                frame,
                                now_ts=now_ts,
                                person_boxes=last_person_boxes,
                                sensitivity=float(cfg.get("trophy_sensitivity", 0.55)),
                            )
                            if ev:
                                if self._overlaps_yolo_person(frame, ev.get("bbox") or []):
                                    logger.info("Suppressed trophy_drop on D%s due to YOLO person overlap", channel_id)
                                else:
                                    self._emit_alert(channel_id, frame, ev, cfg)
                    for k in list(trophy_watchers.keys()):
                        if k not in active_trophy_keys:
                            trophy_watchers.pop(k, None)

                    # 4. Desk object drop monitoring
                    desk_zones = [z for z in watch_zones if z.get("kind") == "desk"]
                    active_desk_keys = set()
                    if cfg.get("desk_drop_enabled", True) and desk_zones:
                        for idx, z in enumerate(desk_zones):
                            key = f"{idx}:{z.get('name', '')}"
                            active_desk_keys.add(key)
                            watcher = desk_watchers.get(key)
                            if watcher is None or watcher.polygon != z.get("points"):
                                watcher = DeskDropWatcher(str(z.get("name") or "桌面守护区"), z["points"])
                                desk_watchers[key] = watcher
                            ev = watcher.update(
                                frame,
                                now_ts=now_ts,
                                person_boxes=last_person_boxes,
                                ignore_zones=person_ignores,
                                sensitivity=float(cfg.get("desk_drop_sensitivity", 0.50)),
                            )
                            if ev:
                                if self._overlaps_yolo_person(frame, ev.get("bbox") or []):
                                    logger.info("Suppressed desk_drop on D%s due to YOLO person overlap", channel_id)
                                else:
                                    self._emit_alert(channel_id, frame, ev, cfg)
                    for k in list(desk_watchers.keys()):
                        if k not in active_desk_keys:
                            desk_watchers.pop(k, None)

                    prev_gray = gray
            except Exception as exc:
                err_txt = _redact(str(exc))
                logger.warning("Safety worker D%s error: %s", channel_id, err_txt)
                self._channel_status[channel_id] = {
                    "state": "reconnecting",
                    "last_frame_at": self._channel_status.get(channel_id, {}).get("last_frame_at", ""),
                    "last_error": err_txt,
                }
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
                        self._channel_status[channel_id] = {
                            "state": "reconnecting",
                            "last_frame_at": self._channel_status.get(channel_id, {}).get("last_frame_at", ""),
                            "last_error": err,
                        }

            if not self._stop_event.is_set() and not ch_stop.is_set():
                ch_stop.wait(timeout=3.0)
