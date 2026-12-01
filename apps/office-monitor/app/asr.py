"""Silero VAD segmentation + external FunASR-Nano HTTP transcription client."""

from __future__ import annotations

import io
import logging
import re
import threading
import wave
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import sherpa_onnx

logger = logging.getLogger(__name__)

_META_TOKEN_RE = re.compile(r"<\|[^|>]+\|>")
_NON_WORD_RE = re.compile(r"[\W_]+", re.UNICODE)
_NOISE_PHRASES = {"the", "yeah", "yes", "ok", "okay", "sure", "you", "oh", "ah", "uh", "um", "hmm"}


def clean_asr_text(raw_text: str) -> str:
    """Strip model metadata tokens and reject trivial noise/punctuation."""
    cleaned = _META_TOKEN_RE.sub("", raw_text or "").strip()
    if not cleaned:
        return ""
    meaningful = _NON_WORD_RE.sub("", cleaned)
    if len(meaningful) < 2:
        return ""
    if meaningful.lower() in _NOISE_PHRASES:
        return ""
    return cleaned


def pcm_float32_to_wav_bytes(samples: np.ndarray, sample_rate: int = 16000) -> bytes:
    """Encode float32 [-1, 1] mono PCM samples into 16-bit PCM WAV bytes."""
    clipped = np.clip(np.asarray(samples, dtype=np.float32), -1.0, 1.0)
    pcm16 = (clipped * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


class ASREngine:
    """Per-stream Silero VAD combined with remote FunASR-Nano /transcribe HTTP API."""

    def __init__(
        self,
        models_dir: Path,
        *,
        asr_api_url: str,
        asr_health_url: str,
        asr_timeout_sec: int = 45,
        vad_threshold: float = 0.20,
        min_speech_sec: float = 0.5,
        max_speech_sec: float = 25.0,
        min_rms: float = 0.012,
        max_concurrency: int = 2,
    ) -> None:
        self.models_dir = models_dir
        self.asr_api_url = asr_api_url.strip()
        self.asr_health_url = asr_health_url.strip()
        self.asr_timeout_sec = asr_timeout_sec
        self.vad_threshold = vad_threshold
        self.min_speech_sec = min_speech_sec
        self.max_speech_sec = max_speech_sec
        self.min_rms = min_rms
        self._sem = threading.Semaphore(max(1, max_concurrency))
        self.vad_model_path = models_dir / "silero_vad.onnx"
        self.loaded = self.vad_model_path.exists()
        self.load_error = "" if self.loaded else f"Missing Silero VAD model: {self.vad_model_path}"
        if self.loaded:
            logger.info("Initialized Silero VAD + FunASR-Nano client (%s)", self.asr_api_url)
        else:
            logger.error(self.load_error)

    def check_health(self) -> dict[str, Any]:
        """Verify FunASR-Nano HTTP service availability."""
        try:
            with httpx.Client(timeout=4.0) as client:
                resp = client.get(self.asr_health_url)
                resp.raise_for_status()
                data = resp.json()
                return {
                    "reachable": bool(data.get("model_loaded", True)),
                    "model": str(data.get("model", "Fun-ASR-Nano-2512")),
                    "url": self.asr_api_url,
                    "vad_loaded": self.loaded,
                    "error": "",
                }
        except Exception as exc:
            return {
                "reachable": False,
                "model": "Fun-ASR-Nano-2512",
                "url": self.asr_api_url,
                "vad_loaded": self.loaded,
                "error": str(exc),
            }

    def create_vad(self) -> sherpa_onnx.VoiceActivityDetector:
        """Create a dedicated Silero VAD instance for a single audio stream."""
        if not self.vad_model_path.exists():
            raise RuntimeError(f"VAD model not found: {self.vad_model_path}")
        vad_cfg = sherpa_onnx.VadModelConfig(
            silero_vad=sherpa_onnx.SileroVadModelConfig(
                model=str(self.vad_model_path),
                threshold=self.vad_threshold,
                min_silence_duration=0.55,
                min_speech_duration=self.min_speech_sec,
                max_speech_duration=self.max_speech_sec,
                window_size=512,
            ),
            sample_rate=16000,
            num_threads=1,
            provider="cpu",
        )
        return sherpa_onnx.VoiceActivityDetector(vad_cfg, buffer_size_in_seconds=60)

    def transcribe_wav_bytes(self, wav_bytes: bytes, filename: str = "speech.wav") -> str:
        """Send WAV audio bytes to FunASR-Nano /transcribe endpoint."""
        with self._sem:
            with httpx.Client(timeout=float(self.asr_timeout_sec)) as client:
                resp = client.post(
                    self.asr_api_url,
                    files={"file": (filename, wav_bytes, "audio/wav")},
                )
        if resp.status_code == 500 and "模型没有返回文字" in resp.text:
            return ""
        resp.raise_for_status()
        return clean_asr_text(resp.text)

    def transcribe_samples(
        self, samples: np.ndarray, sample_rate: int = 16000
    ) -> tuple[str, float, bytes]:
        """Encode float32 speech segment to WAV and transcribe via FunASR-Nano.

        Returns (clean_text, rms, wav_bytes). wav_bytes is b"" when skipped/empty.
        """
        if not self.loaded:
            raise RuntimeError(self.load_error or "VAD model is not loaded")
        if samples.size < int(sample_rate * 0.4):
            return "", 0.0, b""
        if not np.all(np.isfinite(samples)) or float(np.max(np.abs(samples))) > 1.5:
            return "", 0.0, b""

        rms = float(np.sqrt(np.mean(np.square(samples, dtype=np.float64))))
        if not np.isfinite(rms) or rms < self.min_rms or rms > 1.0:
            return "", 0.0, b""

        wav_bytes = pcm_float32_to_wav_bytes(samples, sample_rate=sample_rate)
        text = self.transcribe_wav_bytes(wav_bytes)
        if not text:
            return "", rms, b""
        return text, rms, wav_bytes
