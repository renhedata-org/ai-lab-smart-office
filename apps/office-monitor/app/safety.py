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
    last_ts: float
    hits: deque[tuple[float, float]] = field(default_factory=lambda: deque(maxlen=20))  # (ts, conf)
    alerted_ts: float | None = None
    alerted_area: float = 0.0


class FireSmokeTemporalFilter:
    """Turns repeated fire/smoke detections at one place into a single alert per event."""

    WINDOW_SEC = 8.0
    # One continuous event alerts once, then again only if it keeps going or clearly grows
    EPISODE_GAP_SEC = 90.0
    REALERT_SEC = 600.0
    GROWTH_RATIO = 2.0
    GROWTH_REALERT_SEC = 30.0

    def __init__(self) -> None:
        self._clusters: list[_FireCluster] = []

    def reset(self) -> None:
        self._clusters.clear()

    def _should_alert(self, cluster: _FireCluster, area: float, now_ts: float) -> bool:
        if cluster.alerted_ts is None:
            return True
        since = now_ts - cluster.alerted_ts
        return since >= self.REALERT_SEC or (
            since >= self.GROWTH_REALERT_SEC and area >= cluster.alerted_area * self.GROWTH_RATIO
        )

    def update(
        self,
        detections: list[dict[str, Any]],
        *,
        now_ts: float,
        fire_ignore_zones: list[list[list[float]]],
        confirm_frames: int = 3,
    ) -> list[dict[str, Any]]:
        """Process one batch of raw detections and return confirmed fire/smoke alerts."""
        confirm_n = max(1, int(confirm_frames))
        self._clusters = [
            c
            for c in self._clusters
            if (now_ts - c.last_ts) <= (self.WINDOW_SEC if c.alerted_ts is None else self.EPISODE_GAP_SEC)
        ]

        emitted: list[dict[str, Any]] = []
        for det in detections:
            label = "smoke" if det.get("label") == "smoke" else "fire"
            area = box_area(det)
            if area < 0.0005 or box_in_any_polygon(det, fire_ignore_zones):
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

            bbox = {k: float(det[k]) for k in ("x1", "y1", "x2", "y2")}
            if matched is None:
                matched = _FireCluster(label=label, bbox=bbox, last_ts=now_ts)
                self._clusters.append(matched)
            matched.bbox = bbox
            matched.last_ts = now_ts
            matched.hits.append((now_ts, conf))

            recent = [h for h in matched.hits if (now_ts - h[0]) <= self.WINDOW_SEC]
            if len(recent) < confirm_n or not self._should_alert(matched, area, now_ts):
                continue
            matched.alerted_ts = now_ts
            matched.alerted_area = area
            name = "明火" if label == "fire" else "烟雾"
            emitted.append(
                {
                    "alert_type": label,
                    "severity": "critical" if label == "fire" else "warning",
                    "title": f"检测到疑似{name}",
                    "summary": f"{self.WINDOW_SEC:.0f} 秒内 {len(recent)} 次检测到持续变化的{name}特征",
                    "confidence": round(sum(h[1] for h in recent) / len(recent), 3),
                    "zone_name": "",
                    "bbox": [bbox],
                    "meta": {"hits": len(recent), "change": det.get("change")},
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
# Trophy / plaque rack watcher
# ------------------------------------------------------------------
@dataclass
class _RackReference:
    """Appearance of an intact rack under one lighting state."""

    gray: Any
    last_used_ts: float


class TrophyRackWatcher:
    """Reports items that go missing from, or tip over on, a fixed display rack.

    Metal plaques reflect every lamp, so brightness and edges change whenever the light does. The rack is
    therefore compared by local structure (zero-mean normalized correlation, immune to brightness and
    contrast) against references kept per lighting state.
    """

    SAMPLE_SEC = 0.5
    MEDIAN_SAMPLES = 5
    WINDOW_PX = 15
    MIN_TEXTURE_STD = 6.0
    MAX_CORRELATION = 0.45
    SATURATED = 248
    # Median gray difference over the rack: a lamp shifts most of it, a missing item only a corner
    SAME_LIGHT_DIFF = 6.0
    MAX_REFERENCES = 6
    CONFIRM_SEC = 6.0
    PERSON_CLEAR_SEC = 3.0
    ADAPT_RATE = 0.03

    def __init__(self, zone_name: str, polygon: list[list[float]]) -> None:
        self.zone_name = zone_name
        self.polygon = polygon
        self._shape: tuple[int, int] | None = None
        self._crop: tuple[int, int, int, int] = (0, 0, 0, 0)
        self._mask = None
        self._roi_area = 1
        self._samples: deque[Any] = deque(maxlen=self.MEDIAN_SAMPLES)
        self._refs: list[_RackReference] = []
        self._last_sample_ts = -1e9
        self._last_person_ts = -1e9
        self._pending_since: float | None = None
        self._pending_box: dict[str, float] | None = None

    def reset_baseline(self) -> None:
        self._samples.clear()
        self._refs.clear()
        self._pending_since = None
        self._pending_box = None

    def _ensure_mask(self, h: int, w: int) -> None:
        if self._shape == (h, w):
            return
        self._shape = (h, w)
        full = polygon_to_mask(self.polygon, w, h)
        pad = self.WINDOW_PX
        x1 = max(0, int(min(p[0] for p in self.polygon) * w) - pad)
        x2 = min(w, int(max(p[0] for p in self.polygon) * w) + pad)
        y1 = max(0, int(min(p[1] for p in self.polygon) * h) - pad)
        y2 = min(h, int(max(p[1] for p in self.polygon) * h) + pad)
        self._crop = (x1, y1, x2, y2)
        self._mask = full[y1:y2, x1:x2] > 0
        self._roi_area = max(1, int(self._mask.sum()))
        self.reset_baseline()

    def _person_near(self, person_boxes: list[dict[str, Any]]) -> bool:
        pad = 0.04
        rx1, rx2 = min(p[0] for p in self.polygon) - pad, max(p[0] for p in self.polygon) + pad
        ry1, ry2 = min(p[1] for p in self.polygon) - pad, max(p[1] for p in self.polygon) + pad
        return any(
            float(b["x1"]) < rx2 and float(b["x2"]) > rx1 and float(b["y1"]) < ry2 and float(b["y2"]) > ry1
            for b in person_boxes
        )

    def _reference_for(self, cur) -> _RackReference | None:
        import numpy as np

        best: _RackReference | None = None
        best_diff = self.SAME_LIGHT_DIFF
        for ref in self._refs:
            diff = float(np.median(np.abs(cur - ref.gray)[self._mask]))
            if diff <= best_diff:
                best, best_diff = ref, diff
        return best

    def _changed_mask(self, cur, ref):
        import cv2
        import numpy as np

        k = (self.WINDOW_PX, self.WINDOW_PX)
        mc, mr = cv2.blur(cur, k), cv2.blur(ref, k)
        std_c = np.sqrt(np.maximum(cv2.blur(cur * cur, k) - mc * mc, 0.0))
        std_r = np.sqrt(np.maximum(cv2.blur(ref * ref, k) - mr * mr, 0.0))
        textured = (std_r >= self.MIN_TEXTURE_STD) & self._mask
        if not textured.any():
            return textured
        corr = (cv2.blur(cur * ref, k) - mc * mr) / (std_c * std_r + 1e-3)
        # Lost texture only counts beyond the contrast change shared by the whole rack
        gain = float(np.median(std_c[textured] / std_r[textured]))
        flattened = std_c < 0.3 * gain * std_r
        glare = cv2.dilate((np.maximum(cur, ref) >= self.SATURATED).astype(np.uint8), np.ones(k, np.uint8)) > 0
        return textured & ~glare & ((corr < self.MAX_CORRELATION) | flattened)

    def update(
        self,
        gray,
        *,
        now_ts: float,
        person_boxes: list[dict[str, Any]],
        sensitivity: float = 0.55,
    ) -> dict[str, Any] | None:
        import cv2
        import numpy as np

        h, w = gray.shape[:2]
        self._ensure_mask(h, w)

        if self._person_near(person_boxes):
            self._last_person_ts = now_ts
        if (now_ts - self._last_person_ts) < self.PERSON_CLEAR_SEC:
            self._samples.clear()
            self._pending_since = None
            return None
        if (now_ts - self._last_sample_ts) < self.SAMPLE_SEC:
            return None
        self._last_sample_ts = now_ts

        x1, y1, x2, y2 = self._crop
        self._samples.append(gray[y1:y2, x1:x2].copy())
        if len(self._samples) < self.MEDIAN_SAMPLES:
            return None
        cur = np.median(np.stack(self._samples), axis=0).astype(np.float32)
        ref = self._reference_for(cur)
        if ref is None:
            # Unseen lighting: learn it instead of comparing across different light
            self._pending_since = None
            if len(self._refs) >= self.MAX_REFERENCES:
                self._refs.remove(min(self._refs, key=lambda r: r.last_used_ts))
            self._refs.append(_RackReference(cur, now_ts))
            return None
        ref.last_used_ts = now_ts

        changed = self._changed_mask(cur, ref.gray)
        changed_u8 = cv2.morphologyEx(changed.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        sens = max(0.1, min(0.95, float(sensitivity)))
        min_area = self._roi_area * (0.034 - 0.030 * sens)  # sens=0.55 -> 1.75% of the rack
        count, _, stats, _ = cv2.connectedComponentsWithStats(changed_u8, connectivity=8)
        best = max(range(1, count), key=lambda i: stats[i][cv2.CC_STAT_AREA], default=0)
        area = float(stats[best][cv2.CC_STAT_AREA]) if best else 0.0

        if area < min_area:
            self._pending_since = None
            # Follow slow daylight drift, but never absorb a region that looks different
            rate = np.where(changed, 0.0, self.ADAPT_RATE).astype(np.float32)
            ref.gray = ref.gray + (cur - ref.gray) * rate
            return None

        bx, by, bw, bh = (int(v) for v in stats[best][:4])
        box = {
            "x1": round((x1 + bx) / w, 4),
            "y1": round((y1 + by) / h, 4),
            "x2": round((x1 + bx + bw) / w, 4),
            "y2": round((y1 + by + bh) / h, 4),
        }
        if self._pending_since is None or self._pending_box is None or bbox_iou(self._pending_box, box) < 0.3:
            self._pending_since = now_ts
        self._pending_box = box
        if (now_ts - self._pending_since) < self.CONFIRM_SEC:
            return None

        ratio = area / self._roi_area
        self._refs = [_RackReference(cur, now_ts)]
        self._pending_since = None
        return {
            "alert_type": "trophy_drop",
            "severity": "warning",
            "title": f"{self.zone_name}异常变动",
            "summary": f"展示架物品缺失或倾倒，已持续 {self.CONFIRM_SEC:.0f} 秒（约占展架 {ratio * 100:.1f}%）",
            "confidence": round(min(0.95, 0.6 + ratio * 4.0), 3),
            "zone_name": self.zone_name,
            "bbox": [box],
            "meta": {"changed_ratio": round(ratio, 4)},
        }


# ------------------------------------------------------------------
# Desk object drop watcher
# ------------------------------------------------------------------
@dataclass
class _DropTrack:
    points: list[tuple[float, float, float, dict[str, float]]]  # (ts, cx, cy, bbox)
    before: Any  # gray frame from just before the object moved


@dataclass
class _PendingLanding:
    track: _DropTrack
    meta: dict[str, Any]
    after: list[Any] = field(default_factory=list)


class DeskDropWatcher:
    """Detects an object that falls off a desk and comes to rest below it.

    An object leaves the desk outline as soon as it falls, so motion is followed in the area swept below
    the desk; only the start has to be on it. A candidate becomes an alert only when, after the motion
    stops, something new is lying at the landing point and nobody passed through it in the meantime.
    """

    BELOW_DESK = 0.35  # how far below the desk outline a fall is followed (frame heights)
    EDGE_MARGIN = 0.05  # a fall may first be seen this far below the edge
    DIFF_THRESHOLD = 18
    MAX_TRACK_SEC = 1.0
    TRACK_GAP_SEC = 0.25
    SETTLE_SEC = 0.8
    VERIFY_SEC = 1.8
    MIN_LANDING_CHANGE = 14.0
    REPEAT_SEC = 5.0
    HISTORY_SEC = 0.6
    MAX_VELOCITY = 1.2  # frame heights per second; faster means two unrelated movements were joined
    PERSON_MARGIN = 0.2  # chairs people sit on move with them; share of the person box added on each side

    def __init__(self, zone_name: str, polygon: list[list[float]]) -> None:
        self.zone_name = zone_name
        self.polygon = polygon
        self._shape: tuple[int, int] | None = None
        self._crop: tuple[int, int, int, int] = (0, 0, 0, 0)
        self._path_mask = None
        self._history: deque[tuple[float, Any]] = deque()
        self._people: deque[tuple[float, list[dict[str, Any]]]] = deque()
        self._tracks: list[_DropTrack] = []
        self._pending: list[_PendingLanding] = []
        self._last_alert_ts = -1e9

    def reset_baseline(self) -> None:
        self._history.clear()
        self._people.clear()
        self._tracks.clear()
        self._pending.clear()

    def _ensure_mask(self, h: int, w: int) -> None:
        import cv2
        import numpy as np

        if self._shape == (h, w):
            return
        self._shape = (h, w)
        mask = np.zeros((h, w), dtype=np.uint8)
        steps = max(1, int(self.BELOW_DESK * h / 4))
        for i in range(steps + 1):
            dy = self.BELOW_DESK * i / steps
            pts = np.array([[int(x * w), int((y + dy) * h)] for x, y in self.polygon], dtype=np.int32)
            cv2.fillPoly(mask, [pts], 255)
        ys, xs = np.nonzero(mask)
        x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
        self._crop = (x1, y1, x2, y2)
        self._path_mask = mask[y1:y2, x1:x2]
        self.reset_baseline()

    @staticmethod
    def evaluate_fall(
        points: list[tuple[float, float, float, dict[str, float]]], sensitivity: float
    ) -> tuple[bool, dict[str, Any]]:
        """Check that a track moves like free fall: downward, fast, and accelerating."""
        if len(points) < 3:
            return False, {}
        t0, x0, y0, _ = points[0]
        t1, x1, y1, _ = points[-1]
        dt = t1 - t0
        dy = y1 - y0
        dx = abs(x1 - x0)
        if dt <= 0.0:
            return False, {}
        # Half-way in time a uniformly moving object is half-way down; a falling one is not there yet
        mid_t = t0 + dt / 2
        mid_y = y0
        for (ta, _, ya, _), (tb, _, yb, _) in zip(points, points[1:]):
            if ta <= mid_t <= tb:
                mid_y = ya + (yb - ya) * (mid_t - ta) / max(1e-6, tb - ta)
                break
        first_half = (mid_y - y0) / max(1e-6, dy)
        velocity = dy / dt
        meta = {
            "total_dy": round(dy, 4),
            "total_dx": round(dx, 4),
            "velocity": round(velocity, 3),
            "duration_sec": round(dt, 2),
            "first_half": round(first_half, 2),
        }
        sens = max(0.1, min(0.95, float(sensitivity)))
        ok = (
            dy >= 0.06 - 0.04 * sens  # sens=0.50 -> 4% of the frame height
            and dx <= 1.3 * dy  # ceiling cameras see a vertical fall as a slanted one
            and 0.26 - 0.16 * sens <= velocity <= DeskDropWatcher.MAX_VELOCITY
            and first_half <= 0.45
        )
        return ok, meta

    def _moving_boxes(self, gray, person_boxes: list[dict[str, Any]]) -> list[dict[str, float]]:
        """Blobs that moved between the previous two frames and again since (no ghost at the origin)."""
        import cv2
        import numpy as np

        h, w = self._shape
        x1, y1, x2, y2 = self._crop
        prev, prev2 = self._history[-1][1], self._history[-2][1]
        moving = cv2.bitwise_and(cv2.absdiff(gray, prev), cv2.absdiff(prev, prev2))
        fg = ((moving > self.DIFF_THRESHOLD) & (self._path_mask > 0)).astype(np.uint8)
        # A person filling the view or a light switch moves everything at once
        if float(fg.mean()) > 0.12:
            return []
        for pb in person_boxes:
            px1 = max(0, int((float(pb["x1"]) - 0.01) * w) - x1)
            px2 = max(0, int((float(pb["x2"]) + 0.01) * w) - x1)
            py1 = max(0, int((float(pb["y1"]) - 0.01) * h) - y1)
            py2 = max(0, int((float(pb["y2"]) + 0.01) * h) - y1)
            fg[py1:py2, px1:px2] = 0
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        count, _, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
        boxes = []
        frame_area = float(w * h)
        for i in range(1, count):
            bx, by, bw, bh, area = (int(v) for v in stats[i])
            if not 0.00008 <= area / frame_area <= 0.02:
                continue
            boxes.append(
                {
                    "x1": (x1 + bx) / w,
                    "y1": (y1 + by) / h,
                    "x2": (x1 + bx + bw) / w,
                    "y2": (y1 + by + bh) / h,
                }
            )
        return boxes

    def _landing_change(self, pending: _PendingLanding) -> float:
        """Gray change of an object-sized patch at the landing point, from before the fall to after it settled."""
        import numpy as np

        _, px, py, _ = pending.track.points[-2]
        _, cx, cy, box = pending.track.points[-1]
        # Someone passing through carries things and shifts chairs, which also changes the picture there
        since = pending.track.points[0][0] - self.HISTORY_SEC
        reach = 0.5 + self.PERSON_MARGIN
        if any(
            abs(cx - (float(pb["x1"]) + float(pb["x2"])) / 2) <= reach * (float(pb["x2"]) - float(pb["x1"]))
            and abs(cy - (float(pb["y1"]) + float(pb["y2"])) / 2) <= reach * (float(pb["y2"]) - float(pb["y1"]))
            for ts, people in self._people
            if ts >= since
            for pb in people
        ):
            return 0.0
        # Reflections slide across glossy desk tops; an object that fell is no longer above the desk
        if point_in_polygon(cx + (cx - px) * 0.5, cy + (cy - py) * 0.5, self.polygon):
            return 0.0
        # The last visible motion is up to 1.5 frame steps short of where the object stopped
        step_x, step_y = (cx - px) * 1.5, (cy - py) * 1.5
        h, w = self._shape
        x1, y1, x2, y2 = self._crop
        lx1 = max(0, int((box["x1"] + min(0.0, step_x)) * w) - x1 - 2)
        lx2 = min(x2 - x1, int((box["x2"] + max(0.0, step_x)) * w) - x1 + 3)
        ly1 = max(0, int(box["y1"] * h) - y1 - 2)
        ly2 = min(y2 - y1, int((box["y2"] + max(0.0, step_y)) * h) - y1 + 3)
        if lx2 <= lx1 or ly2 <= ly1:
            return 0.0
        after = np.stack([f[ly1:ly2, lx1:lx2] for f in pending.after]).astype(np.float32)
        # Still moving means a person or a swinging object, not something that came to rest
        if float(np.abs(after - after[-1]).mean()) > 4.0:
            return 0.0
        diff = np.abs(np.median(after, axis=0) - pending.track.before[ly1:ly2, lx1:lx2])
        object_px = max(24, int((box["x2"] - box["x1"]) * w * (box["y2"] - box["y1"]) * h * 0.6))
        return float(np.sort(diff, axis=None)[-object_px:].mean())

    def update(
        self,
        gray,
        *,
        now_ts: float,
        person_boxes: list[dict[str, Any]],
        ignore_zones: list[list[list[float]]] | None = None,
        sensitivity: float = 0.50,
    ) -> dict[str, Any] | None:
        h, w = gray.shape[:2]
        self._ensure_mask(h, w)
        x1, y1, x2, y2 = self._crop
        gray = gray[y1:y2, x1:x2]
        self._people.append((now_ts, person_boxes))
        while now_ts - self._people[0][0] > self.HISTORY_SEC + self.MAX_TRACK_SEC + self.TRACK_GAP_SEC + self.VERIFY_SEC:
            self._people.popleft()
        if len(self._history) < 4:
            self._history.append((now_ts, gray))
            return None

        prev_ts = self._history[-1][0]
        zones = ignore_zones or []
        open_tracks: list[_DropTrack] = []
        boxes = [b for b in self._moving_boxes(gray, person_boxes) if not box_in_any_polygon(b, zones)]
        used: set[int] = set()
        for tr in self._tracks:
            last_ts, lx, ly, _ = tr.points[-1]
            best, best_dist = -1, 0.18
            for i, b in enumerate(boxes):
                cx, cy = box_center(b)
                dist = math.hypot(cx - lx, cy - ly)
                if i not in used and cy >= ly - 0.005 and dist < best_dist:
                    best, best_dist = i, dist
            if best >= 0:
                used.add(best)
                tr.points.append((prev_ts, *box_center(boxes[best]), boxes[best]))
            if (now_ts - last_ts) > self.TRACK_GAP_SEC or (tr.points[-1][0] - tr.points[0][0]) > self.MAX_TRACK_SEC:
                ok, meta = self.evaluate_fall(tr.points, sensitivity)
                if ok:
                    self._pending.append(_PendingLanding(tr, meta))
            else:
                open_tracks.append(tr)
        before = self._history[0][1]
        for i, b in enumerate(boxes):
            cx, cy = box_center(b)
            on_desk = point_in_polygon(cx, cy, self.polygon) or point_in_polygon(cx, cy - self.EDGE_MARGIN, self.polygon)
            if i not in used and on_desk:
                open_tracks.append(_DropTrack([(prev_ts, cx, cy, b)], before))
        self._tracks = open_tracks

        self._history.append((now_ts, gray))
        while len(self._history) > 4 and (now_ts - self._history[0][0]) > self.HISTORY_SEC:
            self._history.popleft()

        waiting: list[_PendingLanding] = []
        event: dict[str, Any] | None = None
        for p in self._pending:
            since = now_ts - p.track.points[-1][0]
            if since >= self.SETTLE_SEC:
                p.after.append(gray)
            if since < self.VERIFY_SEC:
                waiting.append(p)
                continue
            change = self._landing_change(p)
            if event is not None or change < self.MIN_LANDING_CHANGE or (now_ts - self._last_alert_ts) < self.REPEAT_SEC:
                continue
            self._last_alert_ts = now_ts
            dy = float(p.meta["total_dy"])
            event = {
                "alert_type": "desk_drop",
                "severity": "warning",
                "title": f"{self.zone_name}物品疑似跌落",
                "summary": f"物品加速下落 {dy * 100:.0f}% 画面高度后停在落点",
                "confidence": round(min(0.95, 0.5 + dy + change / 200.0), 3),
                "zone_name": self.zone_name,
                "bbox": [{k: round(v, 4) for k, v in p.track.points[-1][3].items()}],
                "meta": {**p.meta, "landing_change": round(change, 1)},
            }
        self._pending = waiting
        return event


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
    CHANGE_LAG_SEC = 2.0
    CHANNEL_REFRESH_SEC = 5.0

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
        """Second person check via PeopleDetector before emitting trophy or drop alerts."""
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

        def desk_watched(cfg: dict[str, Any]) -> bool:
            zones = (cfg.get("channel_zones") or {}).get(str(channel_id)) or {}
            return bool(cfg.get("desk_drop_enabled", True)) and any(
                z.get("kind") == "desk" for z in zones.get("watch_zones") or []
            )

        fire_filter = FireSmokeTemporalFilter()
        fall_tracker = PersonFallTracker()
        trophy_watchers: dict[str, TrophyRackWatcher] = {}
        desk_watchers: dict[str, DeskDropWatcher] = {}
        reset_ev = self._reset_flags.setdefault(channel_id, threading.Event())

        while not self._stop_event.is_set() and not ch_stop.is_set():
            with self._cfg_lock:
                high_fps = desk_watched(self._cfg)
            # A fall from desk height lasts ~0.4 s; the base rate would see only two frames of it
            fps = self.settings.safety_desk_fps if high_fps else self.settings.safety_fps
            restart_for_config = False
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
                f"fps={fps},scale={self.SUB_W}:{self.SUB_H}",
                "-pix_fmt",
                "bgr24",
                "-f",
                "rawvideo",
                "pipe:1",
            ]
            proc: subprocess.Popen[bytes] | None = None
            # Recent frames for motion (~0.2 s back) and for change inside fire/smoke boxes (~2 s back)
            recent_gray: deque[tuple[float, Any]] = deque()
            past_gray: deque[tuple[float, Any]] = deque()
            person_ignores: list[list[list[float]]] = []
            last_channel_ts = -1e9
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
                    if desk_watched(cfg) != high_fps:
                        restart_for_config = True
                        break
                    ch_zones_map = cfg.get("channel_zones") or {}
                    ch_zones = ch_zones_map.get(str(channel_id)) or {}
                    fire_ignores = ch_zones.get("fire_ignore_zones") or []
                    watch_zones = ch_zones.get("watch_zones") or []
                    if (now_ts - last_channel_ts) >= self.CHANNEL_REFRESH_SEC:
                        last_channel_ts = now_ts
                        ch_row = self.db.get_channel(channel_id)
                        person_ignores = (ch_row.get("ignore_zones") if ch_row else None) or []

                    # Motion gating for GPU savings on quiet frames
                    while len(recent_gray) > 1 and (now_ts - recent_gray[1][0]) >= 0.19:
                        recent_gray.popleft()
                    motion_mean = float(cv2.absdiff(gray, recent_gray[0][1]).mean()) if recent_gray else 99.0
                    recent_gray.append((now_ts, gray))
                    is_calm = motion_mean < 1.8

                    while len(past_gray) > 1 and (now_ts - past_gray[1][0]) >= self.CHANGE_LAG_SEC:
                        past_gray.popleft()
                    if not past_gray or (now_ts - past_gray[-1][0]) >= 0.5:
                        past_gray.append((now_ts, gray))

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
                        and (now_ts - past_gray[0][0]) >= self.CHANGE_LAG_SEC
                    ):
                        last_fire_ts = now_ts
                        change = cv2.absdiff(
                            cv2.GaussianBlur(gray, (5, 5), 0), cv2.GaussianBlur(past_gray[0][1], (5, 5), 0)
                        )
                        # Exposure or day/night switches shift the whole picture, not just one box
                        change = cv2.subtract(change, float(np.percentile(change, 25)))
                        for alert_ev in fire_filter.update(
                            self.fire_detector.detect_changing(
                                frame,
                                change,
                                fire_conf=float(cfg["fire_conf"]),
                                smoke_conf=float(cfg["smoke_conf"]),
                                person_boxes=last_person_boxes,
                            ),
                            now_ts=now_ts,
                            fire_ignore_zones=fire_ignores,
                            confirm_frames=int(cfg["fire_confirm_frames"]),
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
                        or (watch_active and motion_mean >= 1.0 and (now_ts - last_pose_ts) >= 0.19)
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
                                gray,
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
                                gray,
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

            if not restart_for_config and not self._stop_event.is_set() and not ch_stop.is_set():
                ch_stop.wait(timeout=3.0)
