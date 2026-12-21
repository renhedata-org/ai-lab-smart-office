"""ONNX safety models: Fire/Smoke YOLO detector and YOLO11s-Pose fall analyzer."""

from __future__ import annotations

import json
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


def _normalize_fire_label(raw: str) -> str:
    low = str(raw or "").strip().lower()
    if "smoke" in low or "烟" in low:
        return "smoke"
    if "fire" in low or "flame" in low or "火" in low:
        return "fire"
    return low or "fire"


class FireSmokeDetector:
    """Thread-safe ONNX detector for fire and smoke (output [1, 4 + C, N])."""

    def __init__(self, models_dir: Path, imgsz: int = 640) -> None:
        self.models_dir = models_dir
        self.imgsz = imgsz
        self._lock = threading.Lock()
        self._session = None
        self._input_name = ""
        self.classes: dict[int, str] = {0: "smoke", 1: "fire"}
        self.loaded = False
        self.model_path_used = ""
        self.load_error = ""
        self._load_model()

    def _load_classes(self) -> dict[int, str]:
        meta_path = self.models_dir / "fire_smoke_classes.json"
        if meta_path.exists():
            try:
                raw = json.loads(meta_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    return {int(k): _normalize_fire_label(v) for k, v in raw.items()}
            except Exception as exc:
                logger.warning("Failed to parse %s: %s", meta_path.name, exc)
        return {0: "smoke", 1: "fire"}

    def _load_model(self) -> None:
        target = self.models_dir / "fire_smoke.onnx"
        if not target.exists():
            self.load_error = f"Fire/smoke model not found: {target}"
            logger.warning("%s; fire/smoke detection disabled", self.load_error)
            return
        try:
            import numpy as np

            from .onnx_session import create_session

            self.classes = self._load_classes()
            self._session = create_session(target, cpu_threads=2)
            self._input_name = self._session.get_inputs()[0].name
            self.loaded = True
            self.detect_bgr(np.zeros((320, 320, 3), dtype=np.uint8), imgsz=320)
            self.model_path_used = target.name
            logger.info("Loaded Fire/Smoke detector %s classes=%s", target.name, self.classes)
        except Exception as exc:
            self.loaded = False
            self._session = None
            self.load_error = str(exc)
            logger.exception("Failed to load Fire/Smoke model: %s", exc)

    def detect_bgr(
        self,
        img,
        *,
        fire_conf: float = 0.45,
        smoke_conf: float = 0.42,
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
        if preds.ndim != 2 or preds.shape[0] < 5:
            return []
        num_classes = preds.shape[0] - 4
        out: list[dict[str, Any]] = []

        for cls_idx in range(num_classes):
            label = self.classes.get(cls_idx, "fire" if cls_idx == 1 else "smoke")
            thresh = float(smoke_conf if label == "smoke" else fire_conf)
            scores = preds[4 + cls_idx]
            keep = scores >= thresh
            if not np.any(keep):
                continue
            cx, cy, bw, bh = preds[0, keep], preds[1, keep], preds[2, keep], preds[3, keep]
            sel_scores = scores[keep]
            x1 = cx - bw * 0.5
            y1 = cy - bh * 0.5
            rects = np.stack([x1, y1, bw, bh], axis=1)
            idxs = cv2.dnn.NMSBoxes(rects.tolist(), sel_scores.tolist(), thresh, _NMS_IOU)
            for i in np.asarray(idxs, dtype=np.int64).reshape(-1):
                bx1 = (float(x1[i]) - pad_left) / scale
                by1 = (float(y1[i]) - pad_top) / scale
                bx2 = bx1 + float(bw[i]) / scale
                by2 = by1 + float(bh[i]) / scale
                nx1 = round(max(0.0, min(1.0, bx1 / width)), 4)
                ny1 = round(max(0.0, min(1.0, by1 / height)), 4)
                nx2 = round(max(0.0, min(1.0, bx2 / width)), 4)
                ny2 = round(max(0.0, min(1.0, by2 / height)), 4)
                if nx2 <= nx1 or ny2 <= ny1:
                    continue
                out.append(
                    {
                        "x1": nx1,
                        "y1": ny1,
                        "x2": nx2,
                        "y2": ny2,
                        "conf": round(float(sel_scores[i]), 3),
                        "label": label,
                    }
                )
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
