"""CPU-only YOLO11s people detector using ONNX Runtime via Ultralytics."""

from __future__ import annotations

import logging
import os
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

logger = logging.getLogger(__name__)


class PeopleDetector:
    """Thread-safe CPU YOLO detector counting person class (COCO class 0)."""

    def __init__(self, models_dir: Path, conf: float = 0.30, imgsz: int = 960) -> None:
        self.models_dir = models_dir
        self.conf = conf
        self.imgsz = imgsz
        self._lock = threading.Lock()
        self._model = None
        self.loaded = False
        self.model_path_used = ""
        self.load_error = ""
        self._load_model()

    def _load_model(self) -> None:
        onnx_path = self.models_dir / "yolo11s.onnx"
        pt_path = self.models_dir / "yolo11s.pt"
        target = onnx_path if onnx_path.exists() else pt_path
        if not target.exists():
            self.load_error = f"Model file not found in {self.models_dir}"
            logger.error(self.load_error)
            return
        try:
            from ultralytics import YOLO

            self._model = YOLO(str(target), task="detect")
            # Warmup on tiny dummy image to validate ONNX runtime at startup
            dummy = np.zeros((320, 320, 3), dtype=np.uint8)
            self._model.predict(
                dummy,
                classes=[0],
                conf=self.conf,
                imgsz=self.imgsz,
                device="cpu",
                verbose=False,
            )
            self.loaded = True
            self.model_path_used = target.name
            logger.info("Loaded YOLO people detector from %s", target)
        except Exception as exc:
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
        if not self.loaded or self._model is None:
            raise RuntimeError(self.load_error or "YOLO model is not loaded")
        if img is None or img.size == 0:
            raise ValueError("Empty BGR frame")

        height, width = img.shape[:2]
        use_conf = self.conf if conf is None else float(conf)
        use_imgsz = self.imgsz if imgsz is None else int(imgsz)
        t0 = time.perf_counter()
        with self._lock:
            results = self._model.predict(
                img,
                classes=[0],
                conf=use_conf,
                imgsz=use_imgsz,
                device="cpu",
                verbose=False,
            )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        boxes_out: list[dict[str, float]] = []
        if results and results[0].boxes is not None:
            xyxy = results[0].boxes.xyxy.cpu().numpy()
            confs = results[0].boxes.conf.cpu().numpy()
            for coords, score in zip(xyxy, confs):
                x1, y1, x2, y2 = [float(v) for v in coords]
                boxes_out.append(
                    {
                        "x1": round(max(0.0, min(1.0, x1 / width)), 4),
                        "y1": round(max(0.0, min(1.0, y1 / height)), 4),
                        "x2": round(max(0.0, min(1.0, x2 / width)), 4),
                        "y2": round(max(0.0, min(1.0, y2 / height)), 4),
                        "conf": round(float(score), 3),
                    }
                )

        return {
            "count": len(boxes_out),
            "boxes": boxes_out,
            "inference_ms": elapsed_ms,
            "width": width,
            "height": height,
        }

    def detect_jpeg(self, jpeg_bytes: bytes) -> dict[str, Any]:
        """Decode JPEG image and detect persons on CPU."""
        arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Failed to decode JPEG image")
        return self.detect_bgr(img)
