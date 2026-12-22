"""ONNX safety models: Fire/Smoke YOLO detector and YOLO11s-Pose fall analyzer."""

from __future__ import annotations

import logging
import math
import threading
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# COCO-17 keypoint indices used for fall posture analysis
_KP_HEAD = (0, 1, 2, 3, 4)
_KP_SHOULDERS = (5, 6)
_KP_HIPS = (11, 12)
_KP_KNEES = (13, 14)
_KP_ANKLES = (15, 16)


def _avg_valid_point(
    keypoints: list[tuple[float, float, float]],
    indices: tuple[int, ...],
    min_conf: float = 0.35,
) -> tuple[float, float] | None:
    xs: list[float] = []
    ys: list[float] = []
    for idx in indices:
        if idx < len(keypoints):
            x, y, c = keypoints[idx]
            if c >= min_conf:
                xs.append(float(x))
                ys.append(float(y))
    if not xs:
        return None
    return (sum(xs) / len(xs), sum(ys) / len(ys))


def analyze_pose_fall(det: dict[str, Any]) -> dict[str, Any]:
    """Classify whether a single YOLO-pose detection represents a fallen posture.

    Pure geometry function (no cv2/onnxruntime dependency) for reliable unit testing.
    Expects normalized bbox coords ``x1, y1, x2, y2`` and 17 keypoints ``(x, y, conf)``.
    """
    bw = max(1e-4, float(det["x2"]) - float(det["x1"]))
    bh = max(1e-4, float(det["y2"]) - float(det["y1"]))
    aspect_ratio = bw / bh

    kps: list[tuple[float, float, float]] = list(det.get("keypoints") or [])
    head_pt = _avg_valid_point(kps, _KP_HEAD)
    shoulder_pt = _avg_valid_point(kps, _KP_SHOULDERS)
    hip_pt = _avg_valid_point(kps, _KP_HIPS)
    knee_pt = _avg_valid_point(kps, _KP_KNEES)
    ankle_pt = _avg_valid_point(kps, _KP_ANKLES)

    torso_angle_deg: float | None = None
    if shoulder_pt is not None and hip_pt is not None:
        dx = shoulder_pt[0] - hip_pt[0]
        dy = shoulder_pt[1] - hip_pt[1]
        if math.hypot(dx, dy) >= 0.02:
            # 0° = perfectly horizontal, 90° = perfectly upright
            torso_angle_deg = round(abs(math.degrees(math.atan2(dy, dx))), 1)
            if torso_angle_deg > 90.0:
                torso_angle_deg = round(180.0 - torso_angle_deg, 1)

    head_y = round(head_pt[1], 4) if head_pt is not None else (round(shoulder_pt[1], 4) if shoulder_pt is not None else None)
    hip_y = round(hip_pt[1], 4) if hip_pt is not None else None
    foot_y = round(ankle_pt[1], 4) if ankle_pt is not None else (round(knee_pt[1], 4) if knee_pt is not None else None)

    is_fallen = False
    reason = ""
    # Seated office workers keep torso largely upright (>= 52°)
    if torso_angle_deg is not None and torso_angle_deg >= 52.0:
        is_fallen = False
    elif torso_angle_deg is not None and torso_angle_deg <= 38.0 and aspect_ratio >= 1.15:
        is_fallen = True
        reason = f"torso_horizontal({torso_angle_deg:.0f}deg,ar={aspect_ratio:.2f})"
    elif (
        head_y is not None
        and hip_y is not None
        and head_y >= hip_y - 0.03
        and aspect_ratio >= 1.25
        and bh <= 0.36
    ):
        is_fallen = True
        reason = f"head_low_flat(ar={aspect_ratio:.2f})"

    return {
        "is_fallen_pose": is_fallen,
        "aspect_ratio": round(aspect_ratio, 3),
        "torso_angle_deg": torso_angle_deg,
        "head_y": head_y,
        "hip_y": hip_y,
        "foot_y": foot_y,
        "reason": reason,
    }


# Identifies the detectors that saved thresholds were tuned for; change it whenever a threshold changes meaning
DETECTOR_VERSION = "2026-12-22"


class FireSmokeDetector:
    """Thread-safe YOLOX-tiny fire/smoke detector (raw grid output ``[1, 3549, 7]``)."""

    MODEL_FILE = "fire_smoke_yolox_tiny.onnx"
    INPUT_SIZE = 416
    STRIDES = (8, 16, 32)
    CLASSES = ("fire", "smoke")
    # First-pass scores are low for small flames; candidates are scored again on a zoomed-in crop
    CANDIDATE_CONF = {"fire": 0.10, "smoke": 0.20}
    MAX_CANDIDATES = 4
    ZOOM = 2.5
    MIN_CROP_PX = 160
    # Mean gray change inside the box over ~2 s. On office footage boxes on static scenery stay
    # below 2.1 (p90) while real fire and smoke stay above 5.4 (p10)
    MIN_CHANGE = 4.0

    def __init__(self, models_dir: Path) -> None:
        self.models_dir = models_dir
        self._lock = threading.Lock()
        self._session = None
        self._input_name = ""
        self._grid = None
        self._stride = None
        self.loaded = False
        self.model_path_used = ""
        self.load_error = ""
        self._load_model()

    def _load_model(self) -> None:
        target = self.models_dir / self.MODEL_FILE
        if not target.exists():
            self.load_error = f"Fire/smoke model not found: {target}"
            logger.warning("%s; fire/smoke detection disabled", self.load_error)
            return
        try:
            import numpy as np

            from .onnx_session import create_session

            grids, strides = [], []
            for s in self.STRIDES:
                n = self.INPUT_SIZE // s
                xv, yv = np.meshgrid(np.arange(n), np.arange(n))
                grids.append(np.stack((xv, yv), axis=2).reshape(-1, 2))
                strides.append(np.full((n * n, 1), s))
            self._grid = np.concatenate(grids).astype(np.float32)
            self._stride = np.concatenate(strides).astype(np.float32)
            self._session = create_session(target, cpu_threads=2)
            self._input_name = self._session.get_inputs()[0].name
            self.loaded = True
            self.detect_bgr(np.zeros((320, 320, 3), dtype=np.uint8), fire_conf=0.5, smoke_conf=0.5)
            self.model_path_used = target.name
            logger.info("Loaded Fire/Smoke detector %s", target.name)
        except Exception as exc:
            self.loaded = False
            self._session = None
            self.load_error = str(exc)
            logger.exception("Failed to load Fire/Smoke model: %s", exc)

    def detect_changing(
        self, img, change, *, fire_conf: float, smoke_conf: float, person_boxes: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """Detect fire/smoke whose pixels are changing; ``conf`` averages the full-frame and zoomed scores.

        ``change`` is the per-pixel absolute gray difference to a frame ~2 s earlier, same size as ``img``.
        Flames and smoke never hold still; the glossy floor or orange bag that fools the detector does.
        Movement of ``person_boxes`` does not count as smoke, but it does count as fire: people can burn.
        """
        height, width = img.shape[:2]
        limits = {"fire": float(fire_conf), "smoke": float(smoke_conf)}
        change_without_people = change.copy()
        for pb in person_boxes:
            change_without_people[
                int(pb["y1"] * height) : int(pb["y2"] * height) + 1, int(pb["x1"] * width) : int(pb["x2"] * width) + 1
            ] = 0
        candidates = self.detect_bgr(
            img, fire_conf=self.CANDIDATE_CONF["fire"], smoke_conf=self.CANDIDATE_CONF["smoke"]
        )
        out: list[dict[str, Any]] = []
        for det in candidates[: self.MAX_CANDIDATES]:
            x1, y1 = int(det["x1"] * width), int(det["y1"] * height)
            x2, y2 = max(x1 + 1, int(det["x2"] * width)), max(y1 + 1, int(det["y2"] * height))
            source = change_without_people if det["label"] == "smoke" else change
            box_change = float(source[y1:y2, x1:x2].mean())
            if box_change < self.MIN_CHANGE:
                continue
            side = int(min(height, width, max(self.MIN_CROP_PX, self.ZOOM * max(x2 - x1, y2 - y1))))
            left = min(max(0, (x1 + x2 - side) // 2), width - side)
            top = min(max(0, (y1 + y2 - side) // 2), height - side)
            zoomed = self.detect_bgr(img[top : top + side, left : left + side], fire_conf=0.05, smoke_conf=0.05)
            zoom_conf = max((z["conf"] for z in zoomed if z["label"] == det["label"]), default=0.0)
            conf = (det["conf"] + zoom_conf) / 2
            if conf >= limits[det["label"]]:
                out.append({**det, "conf": round(conf, 3), "change": round(box_change, 1)})
        return out

    def detect_bgr(self, img, *, fire_conf: float, smoke_conf: float) -> list[dict[str, Any]]:
        if not self.loaded or self._session is None:
            return []
        if img is None or img.size == 0:
            return []

        import cv2
        import numpy as np

        from .vision import _NMS_IOU, _PAD_VALUE

        height, width = img.shape[:2]
        scale = min(self.INPUT_SIZE / height, self.INPUT_SIZE / width)
        # The model expects BGR 0-255 with the picture in the top-left corner
        resized = cv2.resize(img, (int(width * scale), int(height * scale)), interpolation=cv2.INTER_LINEAR)
        padded = np.full((self.INPUT_SIZE, self.INPUT_SIZE, 3), _PAD_VALUE, dtype=np.uint8)
        padded[: resized.shape[0], : resized.shape[1]] = resized
        blob = np.ascontiguousarray(padded.transpose(2, 0, 1)[None], dtype=np.float32)

        with self._lock:
            preds = self._session.run(None, {self._input_name: blob})[0][0]

        scores = preds[:, 4:5] * preds[:, 5:]
        out: list[dict[str, Any]] = []
        for cls_idx, label in enumerate(self.CLASSES):
            thresh = float(smoke_conf if label == "smoke" else fire_conf)
            keep = scores[:, cls_idx] >= thresh
            if not np.any(keep):
                continue
            center = (preds[keep, :2] + self._grid[keep]) * self._stride[keep] / scale
            size = np.exp(preds[keep, 2:4]) * self._stride[keep] / scale
            sel_scores = scores[keep, cls_idx]
            rects = np.concatenate([center - size * 0.5, size], axis=1)
            idxs = cv2.dnn.NMSBoxes(rects.tolist(), sel_scores.tolist(), thresh, _NMS_IOU)
            for i in np.asarray(idxs, dtype=np.int64).reshape(-1):
                x, y, bw, bh = (float(v) for v in rects[i])
                box = {
                    "x1": round(max(0.0, min(1.0, x / width)), 4),
                    "y1": round(max(0.0, min(1.0, y / height)), 4),
                    "x2": round(max(0.0, min(1.0, (x + bw) / width)), 4),
                    "y2": round(max(0.0, min(1.0, (y + bh) / height)), 4),
                }
                if box["x2"] <= box["x1"] or box["y2"] <= box["y1"]:
                    continue
                out.append({**box, "conf": round(float(sel_scores[i]), 3), "label": label})
        out.sort(key=lambda b: b["conf"], reverse=True)
        return out


class PoseFallDetector:
    """Thread-safe YOLO11s-Pose ONNX detector (output [1, 56, N])."""

    def __init__(self, models_dir: Path, imgsz: int = 640) -> None:
        self.models_dir = models_dir
        self.imgsz = imgsz
        self._lock = threading.Lock()
        self._session = None
        self._input_name = ""
        self.loaded = False
        self.model_path_used = ""
        self.load_error = ""
        self._load_model()

    def _load_model(self) -> None:
        target = self.models_dir / "yolo11s-pose.onnx"
        if not target.exists():
            self.load_error = f"Pose model not found: {target}"
            logger.warning("%s; person fall detection disabled", self.load_error)
            return
        try:
            import numpy as np

            from .onnx_session import create_session

            self._session = create_session(target, cpu_threads=2)
            self._input_name = self._session.get_inputs()[0].name
            self.loaded = True
            self.detect_bgr(np.zeros((320, 320, 3), dtype=np.uint8), imgsz=320)
            self.model_path_used = target.name
            logger.info("Loaded YOLO11s-Pose detector from %s", target.name)
        except Exception as exc:
            self.loaded = False
            self._session = None
            self.load_error = str(exc)
            logger.exception("Failed to load Pose model: %s", exc)

    def detect_bgr(
        self,
        img,
        *,
        conf: float = 0.40,
        imgsz: int | None = None,
    ) -> list[dict[str, Any]]:
        if not self.loaded or self._session is None:
            return []
        if img is None or img.size == 0:
            return []

        import cv2
        import numpy as np

        from .vision import _NMS_IOU, _STRIDE, _letterbox

        height, width = img.shape[:2]
        use_imgsz = self.imgsz if imgsz is None else int(imgsz)
        use_imgsz = max(_STRIDE, (use_imgsz // _STRIDE) * _STRIDE)
        padded, scale, pad_left, pad_top = _letterbox(img, use_imgsz)
        blob = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB).astype(np.float32)
        blob *= 1.0 / 255.0
        blob = np.ascontiguousarray(blob.transpose(2, 0, 1)[None])

        with self._lock:
            raw = self._session.run(None, {self._input_name: blob})[0]

        preds = raw[0]
        if preds.ndim != 2 or preds.shape[0] < 56:
            return []
        scores = preds[4]
        keep = scores >= float(conf)
        if not np.any(keep):
            return []

        cx, cy, bw, bh = preds[0, keep], preds[1, keep], preds[2, keep], preds[3, keep]
        sel_scores = scores[keep]
        sel_kps = preds[5:56, keep]  # [51, K]
        x1 = cx - bw * 0.5
        y1 = cy - bh * 0.5
        rects = np.stack([x1, y1, bw, bh], axis=1)
        idxs = cv2.dnn.NMSBoxes(rects.tolist(), sel_scores.tolist(), float(conf), _NMS_IOU)

        out: list[dict[str, Any]] = []
        for i in np.asarray(idxs, dtype=np.int64).reshape(-1):
            bx1 = (float(x1[i]) - pad_left) / scale
            by1 = (float(y1[i]) - pad_top) / scale
            bx2 = bx1 + float(bw[i]) / scale
            by2 = by1 + float(bh[i]) / scale
            kps: list[tuple[float, float, float]] = []
            for k in range(17):
                kx = (float(sel_kps[k * 3, i]) - pad_left) / scale
                ky = (float(sel_kps[k * 3 + 1, i]) - pad_top) / scale
                kc = float(sel_kps[k * 3 + 2, i])
                kps.append(
                    (
                        round(max(0.0, min(1.0, kx / width)), 4),
                        round(max(0.0, min(1.0, ky / height)), 4),
                        round(kc, 3),
                    )
                )
            det = {
                "x1": round(max(0.0, min(1.0, bx1 / width)), 4),
                "y1": round(max(0.0, min(1.0, by1 / height)), 4),
                "x2": round(max(0.0, min(1.0, bx2 / width)), 4),
                "y2": round(max(0.0, min(1.0, by2 / height)), 4),
                "conf": round(float(sel_scores[i]), 3),
                "keypoints": kps,
            }
            det.update(analyze_pose_fall(det))
            out.append(det)
        out.sort(key=lambda b: b["conf"], reverse=True)
        return out
