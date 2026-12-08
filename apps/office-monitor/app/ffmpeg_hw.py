"""One-time probe of FFmpeg NVDEC / NVENC support with automatic CPU fallback."""

from __future__ import annotations

import logging
import subprocess
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path

from .config import get_settings

logger = logging.getLogger(__name__)

_PROBE_TIMEOUT_SEC = 20.0
# GeForce cards allow 8 concurrent NVENC sessions system-wide; keep headroom for others.
MAX_NVENC_SESSIONS = 6


@dataclass(frozen=True)
class FfmpegHwCaps:
    nvdec_ok: bool
    nvenc_ok: bool
    device_id: int


_probe_lock = threading.Lock()
_caps: FfmpegHwCaps | None = None
_nvenc_lock = threading.Lock()
_nvenc_active = 0


def _run(cmd: list[str]) -> tuple[bool, str]:
    try:
        res = subprocess.run(
            cmd,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=_PROBE_TIMEOUT_SEC,
            check=False,
        )
    except Exception as exc:
        return False, str(exc)
    err = res.stderr.decode("utf-8", "replace").strip()
    return res.returncode == 0, err


def _probe_nvdec(device_id: int, workdir: Path) -> bool:
    sample = workdir / "probe.mp4"
    # HEVC like the cameras; fall back to H.264 if libx265 is missing
    for encoder in (["-c:v", "libx265", "-x265-params", "log-level=error"], ["-c:v", "libx264"]):
        ok, _ = _run(
            [
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                "-f", "lavfi", "-i", "testsrc2=s=320x240:r=10:d=0.5",
                *encoder, "-pix_fmt", "yuv420p", str(sample),
            ]
        )
        if ok:
            break
    else:
        logger.warning("FFmpeg NVDEC probe: could not create a test clip")
        return False
    # hwdownload fails on software frames, so a silent fallback to CPU decoding counts as failure
    ok, err = _run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error",
            "-init_hw_device", f"cuda=gpu:{device_id}",
            "-hwaccel", "cuda", "-hwaccel_device", "gpu", "-hwaccel_output_format", "cuda",
            "-i", str(sample),
            "-vf", "hwdownload,format=nv12", "-f", "null", "-",
        ]
    )
    if not ok:
        logger.info("FFmpeg NVDEC unavailable: %s", err[:300])
    return ok


def _probe_nvenc(device_id: int) -> bool:
    ok, err = _run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", "testsrc2=s=320x240:r=10:d=0.2",
            "-frames:v", "2",
            "-c:v", "h264_nvenc", "-gpu", str(device_id), "-preset", "p1",
            "-profile:v", "baseline", "-pix_fmt", "yuv420p",
            "-f", "null", "-",
        ]
    )
    if not ok:
        logger.info("FFmpeg NVENC unavailable: %s", err[:300])
    return ok


def get_hw_caps() -> FfmpegHwCaps:
    """Probe once (thread-safe) and return cached NVDEC/NVENC availability."""
    global _caps
    if _caps is not None:
        return _caps
    with _probe_lock:
        if _caps is not None:
            return _caps
        settings = get_settings()
        device_id = int(settings.cuda_device_id)
        if settings.inference_device == "cpu":
            caps = FfmpegHwCaps(nvdec_ok=False, nvenc_ok=False, device_id=device_id)
        else:
            with tempfile.TemporaryDirectory(prefix="ffhw-") as tmp:
                nvdec_ok = _probe_nvdec(device_id, Path(tmp))
            caps = FfmpegHwCaps(nvdec_ok=nvdec_ok, nvenc_ok=_probe_nvenc(device_id), device_id=device_id)
        logger.info(
            "FFmpeg hardware acceleration: NVDEC=%s NVENC=%s (cuda device %s)",
            caps.nvdec_ok,
            caps.nvenc_ok,
            caps.device_id,
        )
        _caps = caps
        return caps


def hw_decode_input_args() -> list[str]:
    """Input options placed before `-i` for camera video decode (empty on CPU)."""
    caps = get_hw_caps()
    if not caps.nvdec_ok:
        return []
    return ["-hwaccel", "cuda", "-hwaccel_device", str(caps.device_id)]


def acquire_nvenc_session() -> bool:
    """Reserve an NVENC session slot; False means encode on CPU instead."""
    global _nvenc_active
    if not get_hw_caps().nvenc_ok:
        return False
    with _nvenc_lock:
        if _nvenc_active >= MAX_NVENC_SESSIONS:
            return False
        _nvenc_active += 1
        return True


def release_nvenc_session() -> None:
    global _nvenc_active
    with _nvenc_lock:
        _nvenc_active = max(0, _nvenc_active - 1)


def nvenc_sessions_active() -> int:
    with _nvenc_lock:
        return _nvenc_active
