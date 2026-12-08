"""YOLO11s people detector running the exported ONNX model on ONNX Runtime (CUDA or CPU)."""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort

from .onnx_session import create_session

logger = logging.getLogger(__name__)


_STRIDE = 32
_PAD_VALUE = 114
_NMS_IOU = 0.45


def _letterbox(img: np.ndarray, imgsz: int) -> tuple[np.ndarray, float, float, float]:
    """Resize long side to `imgsz`, pad each side to a multiple of 32 (centered, gray 114).

    Returns (padded_bgr, scale, pad_left, pad_top).
    """
    h, w = img.shape[:2]
    scale = min(imgsz / h, imgsz / w)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = img if (new_w, new_h) == (w, h) else cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    pad_w = (-new_w) % _STRIDE
    pad_h = (-new_h) % _STRIDE
    left = pad_w // 2
    top = pad_h // 2
    if pad_w or pad_h:
        resized = cv2.copyMakeBorder(
            resized,
            top,
            pad_h - top,
            left,
            pad_w - left,
            cv2.BORDER_CONSTANT,
            value=(_PAD_VALUE, _PAD_VALUE, _PAD_VALUE),
        )
    return resized, scale, float(left), float(top)


class PeopleDetector:
    """Thread-safe CPU YOLO detector counting person class (COCO class 0)."""

    def __init__(self, models_dir: Path, conf: float = 0.30, imgsz: int = 960) -> None:
        self.models_dir = models_dir
        self.conf = conf
        self.imgsz = imgsz
        self._lock = threading.Lock()
        self._session: ort.InferenceSession | None = None
        self._input_name = ""
        self.loaded = False
        self.model_path_used = ""
        self.load_error = ""
        self._load_model()

    def _load_model(self) -> None:
        target = self.models_dir / "yolo11s.onnx"
        if not target.exists():
            self.load_error = f"Model file not found: {target}"
            logger.error(self.load_error)
            return
        try:
            self._session = create_session(target, cpu_threads=4)
            self._input_name = self._session.get_inputs()[0].name
            self.loaded = True
            # Warmup on tiny dummy image to validate ONNX runtime at startup
            self.detect_bgr(np.zeros((320, 320, 3), dtype=np.uint8), imgsz=320)
            self.model_path_used = target.name
            logger.info("Loaded YOLO people detector from %s", target)
        except Exception as exc:
            self.loaded = False
            self._session = None
            self.load_error = str(exc)
            logger.exception("Failed to load YOLO model: %s", exc)

    def detect_bgr(
        self,
        img: np.ndarray,
        *,
        conf: float | None = None,
        imgsz: int | None = None,
    ) -> dict[str, Any]:
        """Run CPU YOLO person detection directly on a BGR numpy frame."""
        if not self.loaded or self._session is None:
            raise RuntimeError(self.load_error or "YOLO model is not loaded")
        if img is None or img.size == 0:
            raise ValueError("Empty BGR frame")

        height, width = img.shape[:2]
        use_conf = self.conf if conf is None else float(conf)
        use_imgsz = self.imgsz if imgsz is None else int(imgsz)
        use_imgsz = max(_STRIDE, (use_imgsz // _STRIDE) * _STRIDE)

        t0 = time.perf_counter()
        padded, scale, pad_left, pad_top = _letterbox(img, use_imgsz)
        blob = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB).astype(np.float32)
        blob *= 1.0 / 255.0
        blob = np.ascontiguousarray(blob.transpose(2, 0, 1)[None])
        with self._lock:
            raw = self._session.run(None, {self._input_name: blob})[0]

        # raw: [1, 84, N] -> rows 0..3 = cx, cy, w, h; row 4 = person score
        preds = raw[0]
        scores = preds[4]
        keep = scores >= use_conf
        boxes_out: list[dict[str, float]] = []
        if np.any(keep):
            cx, cy, bw, bh = preds[0, keep], preds[1, keep], preds[2, keep], preds[3, keep]
            sel_scores = scores[keep]
            x1 = cx - bw * 0.5
            y1 = cy - bh * 0.5
            rects = np.stack([x1, y1, bw, bh], axis=1)
            idxs = cv2.dnn.NMSBoxes(rects.tolist(), sel_scores.tolist(), use_conf, _NMS_IOU)
            for i in np.asarray(idxs, dtype=np.int64).reshape(-1):
                bx1 = (float(x1[i]) - pad_left) / scale
                by1 = (float(y1[i]) - pad_top) / scale
                bx2 = bx1 + float(bw[i]) / scale
                by2 = by1 + float(bh[i]) / scale
                boxes_out.append(
                    {
                        "x1": round(max(0.0, min(1.0, bx1 / width)), 4),
                        "y1": round(max(0.0, min(1.0, by1 / height)), 4),
                        "x2": round(max(0.0, min(1.0, bx2 / width)), 4),
                        "y2": round(max(0.0, min(1.0, by2 / height)), 4),
                        "conf": round(float(sel_scores[i]), 3),
                    }
                )
            boxes_out.sort(key=lambda b: b["conf"], reverse=True)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        return {
            "count": len(boxes_out),
            "boxes": boxes_out,
            "inference_ms": elapsed_ms,
            "width": width,
            "height": height,
        }

    def detect_jpeg(
        self,
        jpeg_bytes: bytes,
        *,
        conf: float | None = None,
        imgsz: int | None = None,
    ) -> dict[str, Any]:
        """Decode JPEG image and detect persons on CPU."""
        arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Failed to decode JPEG image")
        return self.detect_bgr(img, conf=conf, imgsz=imgsz)
