"""Shared ONNX Runtime session factory: CUDA when available, otherwise a non-spinning CPU session."""

from __future__ import annotations

import logging
import threading
from pathlib import Path

import onnxruntime as ort

from .config import get_settings

logger = logging.getLogger(__name__)

_CUDA_EP = "CUDAExecutionProvider"
_GPU_MEM_LIMIT_BYTES = 2 * 1024 * 1024 * 1024

_lock = threading.Lock()
_dlls_preloaded = False
# model file name -> "cuda" | "cpu" for every session created so far
_session_providers: dict[str, str] = {}


def _cuda_wanted() -> bool:
    device = get_settings().inference_device
    if device == "cpu":
        return False
    available = _CUDA_EP in ort.get_available_providers()
    if not available and device == "cuda":
        logger.error("INFERENCE_DEVICE=cuda but onnxruntime has no CUDAExecutionProvider; using CPU")
    return available


def _preload_cuda_dlls() -> None:
    """Load pip-bundled CUDA/cuDNN libraries once (onnxruntime-gpu >= 1.21)."""
    global _dlls_preloaded
    with _lock:
        if _dlls_preloaded:
            return
        _dlls_preloaded = True
    preload = getattr(ort, "preload_dlls", None)
    if preload is None:
        return
    try:
        preload()
    except Exception as exc:
        logger.warning("onnxruntime.preload_dlls failed: %s", exc)


def _session_options(cpu_threads: int) -> ort.SessionOptions:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = cpu_threads
    opts.inter_op_num_threads = 1
    # Idle ORT workers must not busy-wait on CPU cores
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    opts.add_session_config_entry("session.inter_op.allow_spinning", "0")
    return opts


def create_session(path: Path, *, cpu_threads: int) -> ort.InferenceSession:
    """Create an inference session on the configured CUDA device, falling back to CPU."""
    session: ort.InferenceSession | None = None
    if _cuda_wanted():
        _preload_cuda_dlls()
        cuda_opts = {
            "device_id": int(get_settings().cuda_device_id),
            "arena_extend_strategy": "kSameAsRequested",
            "cudnn_conv_algo_search": "HEURISTIC",
            "gpu_mem_limit": _GPU_MEM_LIMIT_BYTES,
        }
        try:
            session = ort.InferenceSession(
                str(path),
                sess_options=_session_options(cpu_threads),
                providers=[(_CUDA_EP, cuda_opts), "CPUExecutionProvider"],
            )
        except Exception as exc:
            logger.warning("CUDA session for %s failed (%s); falling back to CPU", path.name, exc)
            session = None
    if session is None:
        session = ort.InferenceSession(
            str(path),
            sess_options=_session_options(cpu_threads),
            providers=["CPUExecutionProvider"],
        )
    providers = session.get_providers()
    provider = "cuda" if providers and providers[0] == _CUDA_EP else "cpu"
    with _lock:
        _session_providers[path.name] = provider
    logger.info("ONNX model %s running on %s (%s)", path.name, provider, ", ".join(providers))
    return session


def session_providers() -> dict[str, str]:
    """Provider ("cuda" | "cpu") actually used by each loaded model."""
    with _lock:
        return dict(_session_providers)


def active_provider() -> str:
    """"cuda" when every loaded model runs on CUDA, "cpu" when none do, otherwise "mixed"."""
    values = set(session_providers().values())
    if values == {"cuda"}:
        return "cuda"
    if "cuda" in values:
        return "mixed"
    return "cpu"
