"""Face recognition (SCRFD + ArcFace R50) and clothing Re-ID (YoutuReID) on ONNX Runtime (CUDA or CPU)."""

from __future__ import annotations

import logging
import threading
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort

from .config import Settings
from .db import Database
from .onnx_session import create_session

logger = logging.getLogger(__name__)

FACE_MODEL = "w600k_r50"
BODY_MODEL = "youtu_reid_2021nov"
# A positive identification also needs this gap over the second-best *other* person.
MATCH_MARGIN = 0.04
_NO_SIM = -1.0


# Standard ArcFace 112x112 5-point facial alignment template
_ARCFACE_DST = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm <= 1e-9 or not np.isfinite(norm):
        return np.zeros_like(vec, dtype=np.float32)
    return (vec / norm).astype(np.float32)


def _nms_xyxy(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float = 0.4) -> list[int]:
    if boxes.shape[0] == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[i] + areas[order[1:]] - inter + 1e-6
        iou = inter / union
        inds = np.where(iou <= iou_thresh)[0]
        order = order[inds + 1]
    return keep


class SCRFDFaceDetector:
    """SCRFD ONNX face detector (5 landmarks + quality scoring)."""

    _STRIDES = (8, 16, 32)
    _NUM_ANCHORS = 2

    def __init__(self, onnx_path: Path, input_size: int = 640) -> None:
        self.onnx_path = onnx_path
        self.input_size = input_size
        self._lock = threading.Lock()
        self._sess: ort.InferenceSession | None = None
        self._input_name = ""
        self._anchor_cache: dict[tuple[int, int, int], np.ndarray] = {}
        self.loaded = False
        if onnx_path.exists():
            try:
                self._sess = create_session(onnx_path, cpu_threads=2)
                self._input_name = self._sess.get_inputs()[0].name
                self.loaded = True
                logger.info("Loaded SCRFD face detector from %s", onnx_path)
            except Exception as exc:
                logger.warning("Failed to load SCRFD %s: %s", onnx_path, exc)

    def _get_anchors(self, fh: int, fw: int, stride: int) -> np.ndarray:
        key = (fh, fw, stride)
        cached = self._anchor_cache.get(key)
        if cached is not None:
            return cached
        centers = np.stack(np.mgrid[:fh, :fw][::-1], axis=-1).astype(np.float32) * stride
        centers = centers.reshape((-1, 2))
        centers = np.repeat(centers, self._NUM_ANCHORS, axis=0)
        self._anchor_cache[key] = centers
        return centers

    def detect(self, img_bgr: np.ndarray, *, conf_thresh: float = 0.45) -> list[dict[str, Any]]:
        if not self.loaded or self._sess is None or img_bgr is None or img_bgr.size == 0:
            return []

        ih, iw = img_bgr.shape[:2]
        sz = self.input_size
        scale = min(sz / float(iw), sz / float(ih))
        nw = max(1, int(round(iw * scale)))
        nh = max(1, int(round(ih * scale)))
        resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.zeros((sz, sz, 3), dtype=np.uint8)
        canvas[:nh, :nw] = resized

        blob = cv2.dnn.blobFromImage(
            canvas,
            scalefactor=1.0 / 128.0,
            size=(sz, sz),
            mean=(127.5, 127.5, 127.5),
            swapRB=True,
        )
        with self._lock:
            outputs = self._sess.run(None, {self._input_name: blob})

        if len(outputs) < 9:
            return []

        # Map outputs robustly by spatial grid count & last-dim width (1=score, 4=bbox, 10=kps)
        fmc = len(self._STRIDES)
        by_n: dict[int, dict[int, np.ndarray]] = {}
        for out in outputs:
            arr = out[0] if out.ndim == 3 else out
            by_n.setdefault(int(arr.shape[0]), {})[int(arr.shape[-1])] = arr

        scores_list: list[np.ndarray] = []
        boxes_list: list[np.ndarray] = []
        kps_list: list[np.ndarray] = []

        for stride in self._STRIDES:
            fh = sz // stride
            fw = sz // stride
            n_expected = fh * fw * self._NUM_ANCHORS
            lvl = by_n.get(n_expected)
            if not lvl or 1 not in lvl or 4 not in lvl or 10 not in lvl:
                # Fallback to standard insightface order if shapes differ
                idx = self._STRIDES.index(stride)
                scores_raw = outputs[idx].reshape(-1)
                bbox_raw = outputs[idx + fmc].reshape(-1, 4) * stride
                kps_raw = outputs[idx + fmc * 2].reshape(-1, 10) * stride
            else:
                scores_raw = lvl[1].reshape(-1)
                bbox_raw = lvl[4].reshape(-1, 4) * stride
                kps_raw = lvl[10].reshape(-1, 10) * stride

            anchors = self._get_anchors(fh, fw, stride)
            pos = np.where(scores_raw >= conf_thresh)[0]
            if pos.size == 0:
                continue

            sc = scores_raw[pos]
            a_pos = anchors[pos]
            b_pos = bbox_raw[pos]
            decoded_boxes = np.stack(
                [
                    a_pos[:, 0] - b_pos[:, 0],
                    a_pos[:, 1] - b_pos[:, 1],
                    a_pos[:, 0] + b_pos[:, 2],
                    a_pos[:, 1] + b_pos[:, 3],
                ],
                axis=-1,
            ) / scale

            k_pos = kps_raw[pos].reshape(-1, 5, 2)
            decoded_kps = (a_pos[:, None, :] + k_pos) / scale
            scores_list.append(sc)
            boxes_list.append(decoded_boxes)
            kps_list.append(decoded_kps)

        if not scores_list:
            return []

        all_scores = np.concatenate(scores_list, axis=0)
        all_boxes = np.concatenate(boxes_list, axis=0)
        all_kps = np.concatenate(kps_list, axis=0)

        keep = _nms_xyxy(all_boxes, all_scores, iou_thresh=0.40)
        faces: list[dict[str, Any]] = []
        for idx in keep:
            x1, y1, x2, y2 = all_boxes[idx]
            x1 = max(0.0, min(float(iw), float(x1)))
            y1 = max(0.0, min(float(ih), float(y1)))
            x2 = max(0.0, min(float(iw), float(x2)))
            y2 = max(0.0, min(float(ih), float(y2)))
            fw_px = x2 - x1
            fh_px = y2 - y1
            if fw_px < 18 or fh_px < 18:
                continue

            kps = all_kps[idx].astype(np.float32)
            det_score = float(all_scores[idx])

            # Score frontal symmetry + size + sharpness so profile/tiny backs don't pollute templates
            eye_dist = abs(float(kps[1][0] - kps[0][0]))
            eye_mid_y = 0.5 * (float(kps[0][1]) + float(kps[1][1]))
            mouth_mid_y = 0.5 * (float(kps[3][1]) + float(kps[4][1]))
            if conf_thresh >= 0.45 and (eye_dist < fw_px * 0.20 or mouth_mid_y <= eye_mid_y):
                continue

            nose_x = float(kps[2][0])
            eyes_mid = 0.5 * (float(kps[0][0]) + float(kps[1][0]))
            frontal_ratio = 1.0 - min(1.0, abs(nose_x - eyes_mid) / max(1.0, fw_px * 0.45))
            size_factor = min(1.0, min(fw_px, fh_px) / 72.0)

            crop = img_bgr[int(y1) : int(y2), int(x1) : int(x2)]
            sharp = 0.0
            if crop.size > 0:
                gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
                sharp = min(1.0, float(cv2.Laplacian(gray, cv2.CV_64F).var()) / 250.0)

            quality = det_score * (0.45 + 0.25 * frontal_ratio + 0.20 * size_factor + 0.10 * sharp)

            faces.append(
                {
                    "bbox": [x1, y1, x2, y2],
                    "kps": kps,
                    "det_score": det_score,
                    "quality": round(float(quality), 4),
                    "eye_dist": eye_dist,
                }
            )

        faces.sort(key=lambda f: f["quality"], reverse=True)
        return faces

    @staticmethod
    def align_face_112(img_bgr: np.ndarray, kps: np.ndarray) -> np.ndarray | None:
        m, _ = cv2.estimateAffinePartial2D(kps.astype(np.float32), _ARCFACE_DST, method=cv2.LMEDS)
        if m is None:
            return None
        return cv2.warpAffine(img_bgr, m, (112, 112), borderValue=(0, 0, 0))


class ArcFaceEmbedder:
    """ArcFace ResNet-50 (w600k_r50.onnx) 512-d L2-normalized embedding extractor."""

    def __init__(self, onnx_path: Path) -> None:
        self.onnx_path = onnx_path
        self._lock = threading.Lock()
        self._sess: ort.InferenceSession | None = None
        self._input_name = ""
        self.loaded = False
        if onnx_path.exists():
            try:
                self._sess = create_session(onnx_path, cpu_threads=4)
                self._input_name = self._sess.get_inputs()[0].name
                self.loaded = True
                logger.info("Loaded ArcFace embedder from %s", onnx_path)
            except Exception as exc:
                logger.warning("Failed to load ArcFace %s: %s", onnx_path, exc)

    def embed(self, face_112_bgr: np.ndarray) -> np.ndarray | None:
        if not self.loaded or self._sess is None or face_112_bgr is None:
            return None
        blob = cv2.dnn.blobFromImage(
            face_112_bgr,
            scalefactor=1.0 / 127.5,
            size=(112, 112),
            mean=(127.5, 127.5, 127.5),
            swapRB=True,
        )
        with self._lock:
            out = self._sess.run(None, {self._input_name: blob})[0]
        return _l2_normalize(out[0].astype(np.float32))


class BodyReIDEmbedder:
    """YoutuReID (person_reid_youtu_2021nov) 768-d L2-normalized whole-body appearance embedder."""

    _MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
    _STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)

    def __init__(self, onnx_path: Path) -> None:
        self.onnx_path = onnx_path
        self._lock = threading.Lock()
        self._sess: ort.InferenceSession | None = None
        self._input_name = ""
        self.loaded = False
        if onnx_path.exists():
            try:
                self._sess = create_session(onnx_path, cpu_threads=3)
                self._input_name = self._sess.get_inputs()[0].name
                self.loaded = True
                logger.info("Loaded YoutuReID embedder from %s", onnx_path)
            except Exception as exc:
                logger.warning("Failed to load BodyReID %s: %s", onnx_path, exc)

    def embed(self, person_bgr: np.ndarray) -> np.ndarray | None:
        if not self.loaded or self._sess is None or person_bgr is None or person_bgr.size == 0:
            return None
        ph, pw = person_bgr.shape[:2]
        if ph < 24 or pw < 16:
            return None

        # Trim 8% left/right edges to suppress floor/wall background pixels
        dx = max(0, int(round(pw * 0.08)))
        core = person_bgr[:, dx : max(dx + 4, pw - dx)]

        resized = cv2.resize(core, (128, 256), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        rgb = (rgb - self._MEAN) / self._STD
        nchw = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None, :, :, :], dtype=np.float32)

        with self._lock:
            out = self._sess.run(None, {self._input_name: nchw})[0]
        return _l2_normalize(np.asarray(out[0], dtype=np.float32).reshape(-1))


class PersonRecognitionEngine:
    """Combines Face ID, daily outfit Re-ID, and image persistence for Smart Office."""

    def __init__(self, settings: Settings, db: Database) -> None:
        self.settings = settings
        self.db = db
        models = settings.models_path
        self.face_det = SCRFDFaceDetector(models / "face" / "det_500m.onnx")
        self.face_emb = ArcFaceEmbedder(models / "face" / "w600k_r50.onnx")
        self.body_emb = BodyReIDEmbedder(models / "reid" / "youtu_reid.onnx")
        threading.Thread(
            target=self._migrate_legacy_embeddings,
            name="reid-embedding-migration",
            daemon=True,
        ).start()

    @property
    def face_loaded(self) -> bool:
        return self.face_det.loaded and self.face_emb.loaded

    @property
    def reid_loaded(self) -> bool:
        return self.body_emb.loaded

    def _today_str(self) -> str:
        return datetime.now(self.settings.tz).strftime("%Y-%m-%d")

    def _presence_at(self, date_str: str, event_dt: datetime) -> dict[int, dict[str, Any]]:
        """In/out state per person as of `event_dt`: live status for today, replayed door events for past days."""
        if date_str == self._today_str():
            return {int(p["id"]): p for p in self.db.list_persons()}
        cutoff = event_dt.isoformat(timespec="seconds")
        presence: dict[int, dict[str, Any]] = {}
        for ev in reversed(self.db.list_door_events(date_str, limit=10000)):
            if ev["event_time"] >= cutoff:
                break
            pid = int(ev["person_id"])
            presence[pid] = {
                "id": pid,
                "name": ev["person_name"],
                "status": ev["direction"],
                "last_seen_at": ev["event_time"],
            }
        return presence

    def _load_stored_image(self, rel_path: str) -> np.ndarray | None:
        """Read an image saved by _save_jpeg (paths are stored relative to DATA_DIR, e.g. 'persons/...')."""
        if not rel_path:
            return None
        full_path = self.settings.data_path / rel_path
        if not full_path.is_file():
            return None
        return cv2.imread(str(full_path), cv2.IMREAD_COLOR)

    def _embed_stored_face(self, img_bgr: np.ndarray) -> np.ndarray | None:
        """Re-detect, align and embed a stored (tightly cropped) face image."""
        h, w = img_bgr.shape[:2]
        # Stored crops are mostly face; a border restores the context SCRFD's anchors expect.
        pad = max(h, w) // 2
        padded = cv2.copyMakeBorder(img_bgr, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(0, 0, 0))
        faces = self.face_det.detect(padded, conf_thresh=0.30)
        if not faces:
            return None
        aligned = self.face_det.align_face_112(padded, faces[0]["kps"])
        if aligned is None:
            return None
        return self.face_emb.embed(aligned)

    def _migrate_legacy_embeddings(self) -> None:
        """Re-embed templates produced by older models from their saved images, or drop them."""
        try:
            self._migrate_face_rows()
            self._migrate_body_rows()
        except Exception:
            logger.exception("Legacy embedding migration failed")

    def _migrate_face_rows(self) -> None:
        rows = self.db.list_embeddings_with_other_model("face", FACE_MODEL)
        if not rows:
            return
        if not self.face_loaded:
            logger.warning("Face models not loaded; keeping %d legacy face templates unmigrated", len(rows))
            return
        migrated = dropped = 0
        for r in rows:
            img = self._load_stored_image(r["image_path"])
            vec = self._embed_stored_face(img) if img is not None else None
            if vec is None:
                self.db.delete_embedding(int(r["id"]))
                dropped += 1
                continue
            self.db.replace_embedding_vector(int(r["id"]), vec.astype(np.float32).tobytes(), FACE_MODEL)
            migrated += 1
        logger.info("Face template migration to %s: %d re-embedded, %d dropped", FACE_MODEL, migrated, dropped)

    def _migrate_body_rows(self) -> None:
        rows = self.db.list_embeddings_with_other_model("body_day", BODY_MODEL)
        if not rows:
            return
        today = self._today_str()
        migrated = dropped = 0
        for r in rows:
            vec: np.ndarray | None = None
            # Outfit templates are only valid for their own day; older days are simply dropped.
            if r["date_str"] == today and self.reid_loaded:
                img = self._load_stored_image(r["image_path"])
                if img is not None:
                    vec = self.body_emb.embed(img)
            if vec is None:
                self.db.delete_embedding(int(r["id"]))
                dropped += 1
                continue
            self.db.replace_embedding_vector(int(r["id"]), vec.astype(np.float32).tobytes(), BODY_MODEL)
            migrated += 1
        logger.info("Body template migration to %s: %d re-embedded, %d dropped", BODY_MODEL, migrated, dropped)

    def _save_jpeg(self, rel_path: str, img_bgr: np.ndarray, *, quality: int = 88) -> str:
        full_path = self.settings.persons_path / rel_path
        full_path.parent.mkdir(parents=True, exist_ok=True)
        ok, enc = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        if not ok:
            return ""
        full_path.write_bytes(enc.tobytes())
        return f"persons/{rel_path}"

    def extract_from_person_box(self, frame_bgr: np.ndarray, box_norm: dict[str, Any]) -> dict[str, Any]:
        """Extract face embedding, best aligned face crop, full-body crop, and Re-ID vector."""
        fh, fw = frame_bgr.shape[:2]
        x1 = max(0, int(box_norm["x1"] * fw))
        y1 = max(0, int(box_norm["y1"] * fh))
        x2 = min(fw, int(box_norm["x2"] * fw))
        y2 = min(fh, int(box_norm["y2"] * fh))
        bw = x2 - x1
        bh = y2 - y1
        if bw < 16 or bh < 24:
            return {"face_vec": None, "face_score": 0.0, "face_crop": None, "body_vec": None, "body_crop": None}

        # Padded crop for face & snapshot context
        px1 = max(0, x1 - int(bw * 0.12))
        py1 = max(0, y1 - int(bh * 0.08))
        px2 = min(fw, x2 + int(bw * 0.12))
        py2 = min(fh, y2 + int(bh * 0.05))
        ctx_crop = frame_bgr[py1:py2, px1:px2]
        body_crop = frame_bgr[y1:y2, x1:x2]

        body_vec = self.body_emb.embed(body_crop) if self.reid_loaded else None

        face_vec: np.ndarray | None = None
        face_score = 0.0
        face_crop: np.ndarray | None = None

        if self.face_loaded and ctx_crop.size > 0:
            # Upper 60% of person box captures face even on full-body crops with higher effective pixel density
            uh = max(20, int(ctx_crop.shape[0] * 0.60))
            head_roi = ctx_crop[:uh, :]
            faces = self.face_det.detect(head_roi, conf_thresh=0.50)
            if faces:
                best = faces[0]
                aligned = self.face_det.align_face_112(head_roi, best["kps"])
                if aligned is not None:
                    emb = self.face_emb.embed(aligned)
                    if emb is not None:
                        face_vec = emb
                        face_score = float(best["quality"])
                        fx1, fy1, fx2, fy2 = best["bbox"]
                        pad = 0.25 * max(fx2 - fx1, fy2 - fy1)
                        cx1 = max(0, int(fx1 - pad))
                        cy1 = max(0, int(fy1 - pad))
                        cx2 = min(head_roi.shape[1], int(fx2 + pad))
                        cy2 = min(head_roi.shape[0], int(fy2 + pad))
                        face_crop = head_roi[cy1:cy2, cx1:cx2]
                        if face_crop.size == 0:
                            face_crop = aligned

        return {
            "face_vec": face_vec,
            "face_score": face_score,
            "face_crop": face_crop,
            "body_vec": body_vec,
            "body_crop": body_crop,
        }

    def extract_face_from_image_bytes(self, raw_bytes: bytes) -> tuple[np.ndarray | None, float, np.ndarray | None]:
        """Extract best face vector + square avatar BGR crop from an uploaded portrait photo."""
        arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("无法解码上传的图片")
        if not self.face_loaded:
            raise RuntimeError("人脸识别模型尚未加载")

        faces = self.face_det.detect(img, conf_thresh=0.38)
        if not faces:
            return None, 0.0, None
        best = faces[0]
        aligned = self.face_det.align_face_112(img, best["kps"])
        if aligned is None:
            return None, 0.0, None
        emb = self.face_emb.embed(aligned)
        fx1, fy1, fx2, fy2 = best["bbox"]
        pad = 0.35 * max(fx2 - fx1, fy2 - fy1)
        ih, iw = img.shape[:2]
        crop = img[
            max(0, int(fy1 - pad)) : min(ih, int(fy2 + pad)),
            max(0, int(fx1 - pad)) : min(iw, int(fx2 + pad)),
        ]
        if crop.size == 0:
            crop = aligned
        return emb, float(best["quality"]), crop

    def save_uploaded_avatar_and_face(
        self,
        person_id: int,
        raw_bytes: bytes,
        *,
        source: str = "upload",
    ) -> dict[str, Any]:
        emb, score, crop = self.extract_face_from_image_bytes(raw_bytes)
        if emb is None or crop is None:
            raise ValueError("照片中未检测到清晰正脸，请更换光线充足、正面无遮挡的照片")
        uid = uuid.uuid4().hex[:10]
        rel = self._save_jpeg(f"faces/p{person_id}_{uid}.jpg", crop)
        self.db.add_person_embedding(
            person_id=person_id,
            kind="face",
            vector_bytes=emb.astype(np.float32).tobytes(),
            model=FACE_MODEL,
            quality=score,
            image_path=rel,
            source=source,
        )
        p = self.db.get_person(person_id)
        if p and not p["avatar_path"] and rel:
            self.db.update_person(person_id, avatar_path=rel)
        return {"face_quality": round(score, 3), "image_url": f"/api/people/images/{rel}" if rel else ""}

    @staticmethod
    def _best_sim_per_person(vec: np.ndarray | None, rows: list[dict[str, Any]]) -> dict[int, tuple[float, str]]:
        """Max cosine similarity per person over that person's templates."""
        out: dict[int, tuple[float, str]] = {}
        if vec is None:
            return out
        for r in rows:
            stored = np.frombuffer(r["vector_blob"], dtype=np.float32)
            if stored.size != vec.size:
                continue
            sim = float(np.dot(vec, stored))
            pid = int(r["person_id"])
            prev = out.get(pid)
            if prev is None or sim > prev[0]:
                out[pid] = (sim, r["person_name"])
        return out

    @staticmethod
    def _rank(sims: dict[int, tuple[float, str]]) -> tuple[int | None, str, float, float]:
        """Return (best person, name, best sim, second-best sim of another person)."""
        best_pid: int | None = None
        best_name = ""
        best = _NO_SIM
        second = _NO_SIM
        for pid, (sim, name) in sims.items():
            if best_pid is None or sim > best:
                if best_pid is not None:
                    second = max(second, best)
                best_pid, best_name, best = pid, name, sim
            else:
                second = max(second, sim)
        return best_pid, best_name, best, second

    def _match_embedding(
        self, vec: np.ndarray | None, rows: list[dict[str, Any]]
    ) -> tuple[int | None, str, float, float]:
        return self._rank(self._best_sim_per_person(vec, rows))

    @staticmethod
    def _is_confident(best: float, second: float, threshold: float) -> bool:
        return best >= threshold and (best - second) >= MATCH_MARGIN

    def identify_door_crossing(
        self,
        *,
        direction: str,
        date_str: str,
        event_dt: datetime,
        face_vec: np.ndarray | None,
        face_score: float,
        face_crop: np.ndarray | None,
        body_vec: np.ndarray | None,
        body_crop: np.ndarray | None,
        door_config: dict[str, Any],
    ) -> dict[str, Any]:
        """Identify a person crossing D6 in/out using Face ID + same-day outfit Re-ID."""
        face_thresh = float(door_config.get("face_threshold", 0.36))
        reid_thresh = float(door_config.get("reid_threshold", 0.50))
        usable_face = face_vec is not None and face_score >= 0.45

        person_id: int | None = None
        person_name = ""
        match_method = "new_unknown"
        match_score = 0.0

        face_rows = self.db.list_embeddings_by_kind("face", model=FACE_MODEL)
        pids_with_face = {int(r["person_id"]) for r in face_rows}
        face_sims = self._best_sim_per_person(face_vec, face_rows)

        # 1. Face against every enrolled person (reliable enough to override a stale in/out status)
        if usable_face:
            pid, pname, f_sim, f_second = self._rank(face_sims)
            if pid is not None and self._is_confident(f_sim, f_second, face_thresh):
                person_id, person_name = pid, pname
                match_method, match_score = "face", f_sim

        body_rows: list[dict[str, Any]] = []
        if body_vec is not None:
            body_rows = self.db.list_embeddings_by_kind("body_day", model=BODY_MODEL, date_str=date_str)

        # Outfit candidates must not contradict a decent face capture
        candidate_body_rows = body_rows
        if face_vec is not None and face_score >= 0.48:
            min_compat = max(0.15, face_thresh - 0.20)
            candidate_body_rows = [
                r
                for r in body_rows
                if int(r["person_id"]) not in pids_with_face
                or face_sims.get(int(r["person_id"]), (_NO_SIM, ""))[0] >= min_compat
            ]

        presence = self._presence_at(date_str, event_dt) if person_id is None else {}

        if person_id is None and direction == "out":
            # Someone leaving must be one of the people inside: never mint a new unknown while anyone is IN.
            in_persons = [p for p in presence.values() if p["status"] == "in"]
            if in_persons:
                in_ids = {int(p["id"]) for p in in_persons}
                in_face = {pid: v for pid, v in face_sims.items() if pid in in_ids}
                in_body = self._best_sim_per_person(
                    body_vec, [r for r in candidate_body_rows if int(r["person_id"]) in in_ids]
                )
                if usable_face:
                    pid, pname, f_sim, f_second = self._rank(in_face)
                    if pid is not None and self._is_confident(f_sim, f_second, face_thresh):
                        person_id, person_name = pid, pname
                        match_method, match_score = "face", f_sim
                if person_id is None:
                    pid, pname, b_sim, b_second = self._rank(in_body)
                    if pid is not None and self._is_confident(b_sim, b_second, reid_thresh):
                        person_id, person_name = pid, pname
                        match_method, match_score = "reid_day", b_sim
                if person_id is None:
                    combined = dict(in_body)
                    for pid, (sim, name) in in_face.items():
                        if pid not in combined or sim > combined[pid][0]:
                            combined[pid] = (sim, name)
                    pid, pname, g_sim, _ = self._rank(combined)
                    if pid is None:
                        # No comparable template at all: the stalest presence most likely already left.
                        stale = min(in_persons, key=lambda p: (p.get("last_seen_at") or "", int(p["id"])))
                        pid, pname, g_sim = int(stale["id"]), stale["name"], 0.0
                    person_id, person_name = pid, pname
                    match_method, match_score = "reid_guess", g_sim

        if person_id is None and direction != "out" and candidate_body_rows:
            # Entry: only returning colleagues (currently OUT) may be re-identified by outfit.
            out_rows = [r for r in candidate_body_rows if presence.get(int(r["person_id"]), {}).get("status") == "out"]
            pid, pname, b_sim, b_second = self._match_embedding(body_vec, out_rows)
            if pid is not None and self._is_confident(b_sim, b_second, min(0.90, reid_thresh + 0.05)):
                person_id, person_name = pid, pname
                match_method, match_score = "reid_day", b_sim

        # 3. Create new unknown cluster if unmatched
        ts_tag = event_dt.strftime("%H%M%S")
        uid = uuid.uuid4().hex[:6]
        face_rel = ""
        snap_rel = ""

        if person_id is None:
            new_name = self.db.get_next_unknown_name()
            created = self.db.create_person(new_name, role="待确认", is_known=False, status=direction)
            person_id = int(created["id"])
            person_name = created["name"]
            match_method = "new_unknown"
            match_score = float(face_score if face_vec is not None else 1.0)

        if face_crop is not None and face_crop.size > 0:
            face_rel = self._save_jpeg(f"events/{date_str}/p{person_id}_{ts_tag}_{uid}_face.jpg", face_crop)
        if body_crop is not None and body_crop.size > 0:
            snap_rel = self._save_jpeg(f"events/{date_str}/p{person_id}_{ts_tag}_{uid}_body.jpg", body_crop)

        # Guessed assignments never feed templates or avatars (they would poison the clusters).
        if match_method != "reid_guess":
            # Save / update templates (prevent Re-ID-only merges from poisoning existing face clusters)
            allow_face_save = (
                face_vec is not None
                and face_score >= 0.56
                and (match_method in ("face", "new_unknown") or person_id not in pids_with_face)
            )
            if allow_face_save:
                self.db.add_person_embedding(
                    person_id=person_id,
                    kind="face",
                    vector_bytes=face_vec.astype(np.float32).tobytes(),
                    model=FACE_MODEL,
                    date_str="",
                    quality=face_score,
                    image_path=face_rel,
                    source="door",
                )
            person_body_count = sum(1 for r in body_rows if int(r["person_id"]) == person_id)
            if body_vec is not None and (match_method != "reid_day" or person_body_count < 4):
                q_body = 0.8 + min(0.2, face_score * 0.2) if direction == "in" else 0.7
                self.db.add_person_embedding(
                    person_id=person_id,
                    kind="body_day",
                    vector_bytes=body_vec.astype(np.float32).tobytes(),
                    model=BODY_MODEL,
                    date_str=date_str,
                    quality=q_body,
                    image_path=snap_rel,
                    source="door",
                )

            # Upgrade avatar if missing or replace body avatar with clean face crop
            p_curr = self.db.get_person(person_id)
            if p_curr:
                if face_rel and (not p_curr["avatar_path"] or "_body.jpg" in p_curr["avatar_path"]):
                    self.db.update_person(person_id, avatar_path=face_rel)
                elif not p_curr["avatar_path"] and snap_rel:
                    self.db.update_person(person_id, avatar_path=snap_rel)

        return {
            "person_id": person_id,
            "person_name": person_name,
            "match_method": match_method,
            "match_score": round(float(match_score), 3),
            "face_path": face_rel,
            "snapshot_path": snap_rel,
        }

    def identify_zone_person(
        self,
        *,
        date_str: str,
        face_vec: np.ndarray | None,
        face_score: float,
        body_vec: np.ndarray | None,
        door_config: dict[str, Any],
    ) -> dict[str, Any] | None:
        """Match an office-zone person against known faces or same-day entrance outfits (no new unknown creation)."""
        face_thresh = float(door_config.get("face_threshold", 0.36))
        reid_thresh = float(door_config.get("reid_threshold", 0.50))

        if face_vec is not None and face_score >= 0.45:
            face_rows = self.db.list_embeddings_by_kind("face", model=FACE_MODEL)
            pid, pname, f_sim, f_second = self._match_embedding(face_vec, face_rows)
            if pid is not None and self._is_confident(f_sim, f_second, face_thresh):
                return {"person_id": pid, "person_name": pname, "match_method": "face", "match_score": round(f_sim, 3)}

        if body_vec is not None:
            body_rows = self.db.list_embeddings_by_kind("body_day", model=BODY_MODEL, date_str=date_str)
            pid, pname, b_sim, b_second = self._match_embedding(body_vec, body_rows)
            if pid is not None and self._is_confident(b_sim, b_second, reid_thresh):
                return {"person_id": pid, "person_name": pname, "match_method": "reid_day", "match_score": round(b_sim, 3)}

        return None
