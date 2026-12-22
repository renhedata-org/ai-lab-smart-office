"""Silero VAD segmentation, external FunASR-Nano transcription, and local SenseVoice cross-checking."""

from __future__ import annotations

import io
import logging
import re
import threading
import wave
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import sherpa_onnx

logger = logging.getLogger(__name__)

_META_TOKEN_RE = re.compile(r"<\|[^|>]+\|>")
_NON_WORD_RE = re.compile(r"[\W_]+", re.UNICODE)
_CHAR_RUN_RE = re.compile(r"(.)\1{3,}")
_PHRASE_LOOP_RE = re.compile(r"([\u4e00-\u9fffA-Za-z0-9]{1,8})(?:[，,、。！？!?\s]*\1){3,}")
_NOISE_PHRASES = {
    "the",
    "yeah",
    "yes",
    "ok",
    "okay",
    "sure",
    "you",
    "oh",
    "ah",
    "uh",
    "um",
    "hmm",
    "嗯",
    "啊",
    "哦",
    "呃",
    "唔",
    "唉",
    "哎",
    "对",
    "对对",
    "没有",
    "好的",
    "谢谢",
    "再见",
    "拜拜",
    "喂",
    "哈哈",
    "哈哈哈",
    "是的",
}


def normalize_speech_pcm(
    samples: np.ndarray,
    *,
    target_rms: float = 0.085,
    max_peak: float = 0.82,
    max_gain: float = 8.0,
) -> np.ndarray:
    """Linearly normalize float32 PCM to comfortable ASR speech level without clipping."""
    arr = np.asarray(samples, dtype=np.float32)
    if arr.size == 0:
        return arr
    rms = float(np.sqrt(np.mean(np.square(arr, dtype=np.float64))))
    if not np.isfinite(rms) or rms < 1e-6:
        return arr
    gain = min(target_rms / rms, max_gain)
    out = arr * gain
    peak = float(np.max(np.abs(out)))
    if peak > max_peak:
        out = out * (max_peak / peak)
    return out.astype(np.float32)


def clean_asr_text(
    raw_text: str,
    *,
    duration_sec: float = 0.0,
    raw_rms: float = 1.0,
) -> str:
    """Strip model metadata tokens and reject hallucination loops, stutters, and ambient noise."""
    cleaned = _META_TOKEN_RE.sub("", raw_text or "").strip()
    if not cleaned:
        return ""
    meaningful = _NON_WORD_RE.sub("", cleaned)
    if len(meaningful) < 2:
        return ""

    # 1. Abnormal speaking rate (>13 chars/sec over >=20 chars is virtually always a decoder loop)
    if duration_sec > 0.5 and len(meaningful) >= 20 and (len(meaningful) / duration_sec) > 13.0:
        return ""

    # 2. Single-character repetition runaway (e.g., 我我我我我...)
    rep_chars = sum(len(m.group(0)) for m in _CHAR_RUN_RE.finditer(meaningful))
    has_long_char_run = any(len(m.group(0)) >= 6 for m in _CHAR_RUN_RE.finditer(meaningful))
    if rep_chars >= len(meaningful) * 0.35 or (has_long_char_run and (len(meaningful) - rep_chars) < 4):
        return ""
    cleaned = _CHAR_RUN_RE.sub(r"\1", cleaned)

    # 3. N-gram phrase repetition loop (e.g., 没有，没有，没有... / 那发给你，那发给你...)
    loop_matches = list(_PHRASE_LOOP_RE.finditer(cleaned))
    if loop_matches:
        loop_span = sum(len(m.group(0)) for m in loop_matches)
        has_severe_loop = False
        for m in loop_matches:
            unit = m.group(1)
            if unit and m.group(0).count(unit) >= 5:
                has_severe_loop = True
                break
        if has_severe_loop or loop_span >= len(cleaned) * 0.40:
            return ""
        cleaned = _PHRASE_LOOP_RE.sub(lambda m: f"{m.group(1)}，{m.group(1)}", cleaned).strip(" ，,、")

    meaningful = _NON_WORD_RE.sub("", cleaned)
    if len(meaningful) < 2:
        return ""
    if meaningful.lower() in _NOISE_PHRASES:
        return ""
    if len(meaningful) <= 3 and raw_rms < 0.028:
        return ""
    return cleaned


def text_agreement(a: str, b: str) -> float:
    """Share of matching characters between two transcripts, ignoring punctuation (0 = unrelated, 1 = equal)."""
    na = _NON_WORD_RE.sub("", a).lower()
    nb = _NON_WORD_RE.sub("", b).lower()
    if not na or not nb:
        return 0.0
    return round(SequenceMatcher(None, na, nb, autojunk=False).ratio(), 3)


@dataclass(frozen=True)
class Transcription:
    text: str = ""
    raw_rms: float = 0.0
    wav_bytes: bytes = b""
    # Agreement with an independent recognizer; None when that model is not installed
    confidence: float | None = None


class TranscriptVerifier:
    """Second recognizer (SenseVoice, CPU) used only to judge how far a transcript can be trusted.

    FunASR-Nano is a language model: on far-field audio it writes fluent sentences nobody said. An
    unrelated model rarely invents the same one, so agreement separates real speech from invention.
    """

    def __init__(self, models_dir: Path) -> None:
        self._recognizer: sherpa_onnx.OfflineRecognizer | None = None
        model_dir = models_dir / "sense_voice"
        if not (model_dir / "model.int8.onnx").exists():
            logger.warning("SenseVoice model not found in %s; transcripts get no confidence", model_dir)
            return
        self._recognizer = sherpa_onnx.OfflineRecognizer.from_sense_voice(
            model=str(model_dir / "model.int8.onnx"),
            tokens=str(model_dir / "tokens.txt"),
            language="zh",
            num_threads=2,
        )
        logger.info("Loaded SenseVoice transcript verifier")

    def confidence(self, text: str, samples: np.ndarray, sample_rate: int) -> float | None:
        if self._recognizer is None:
            return None
        stream = self._recognizer.create_stream()
        stream.accept_waveform(sample_rate, samples)
        self._recognizer.decode_stream(stream)
        return text_agreement(text, stream.result.text)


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
        vad_threshold: float = 0.45,
        min_silence_sec: float = 0.95,
        min_speech_sec: float = 0.65,
        max_speech_sec: float = 12.0,
        min_rms: float = 0.018,
        vad_gain: float = 2.2,
        max_concurrency: int = 2,
    ) -> None:
        self.models_dir = models_dir
        self.asr_api_url = asr_api_url.strip()
        self.asr_health_url = asr_health_url.strip()
        self.asr_timeout_sec = asr_timeout_sec
        self.vad_threshold = vad_threshold
        self.min_silence_sec = min_silence_sec
        self.min_speech_sec = min_speech_sec
        self.max_speech_sec = max_speech_sec
        self.min_rms = min_rms
        self.vad_gain = vad_gain
        self._sem = threading.Semaphore(max(1, max_concurrency))
        self._verifier = TranscriptVerifier(models_dir)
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
                min_silence_duration=self.min_silence_sec,
                min_speech_duration=self.min_speech_sec,
                max_speech_duration=self.max_speech_sec,
                window_size=512,
            ),
            sample_rate=16000,
            num_threads=1,
            provider="cpu",
        )
        return sherpa_onnx.VoiceActivityDetector(vad_cfg, buffer_size_in_seconds=60)

    def _post_wav(self, wav_bytes: bytes, filename: str = "speech.wav") -> str:
        """Send WAV audio bytes to FunASR-Nano /transcribe endpoint and return raw response."""
        with self._sem:
            with httpx.Client(timeout=float(self.asr_timeout_sec)) as client:
                resp = client.post(
                    self.asr_api_url,
                    files={"file": (filename, wav_bytes, "audio/wav")},
                )
        if resp.status_code == 500 and "模型没有返回文字" in resp.text:
            return ""
        resp.raise_for_status()
        return resp.text

    def transcribe_wav_bytes(self, wav_bytes: bytes, filename: str = "speech.wav") -> str:
        """Send WAV audio bytes to FunASR-Nano /transcribe endpoint and sanitize output."""
        return clean_asr_text(self._post_wav(wav_bytes, filename=filename))

    def transcribe_samples(
        self,
        samples: np.ndarray,
        sample_rate: int = 16000,
        *,
        min_peak: float = 0.055,
    ) -> Transcription:
        """Linearly normalize speech segment, transcribe via FunASR-Nano, and rate the result.

        ``text`` is empty when the segment was skipped or nothing usable was recognized.
        """
        if not self.loaded:
            raise RuntimeError(self.load_error or "VAD model is not loaded")
        arr = np.asarray(samples, dtype=np.float32)
        if arr.size < int(sample_rate * 0.4):
            return Transcription()
        if not np.all(np.isfinite(arr)):
            return Transcription()

        raw_peak = float(np.max(np.abs(arr)))
        raw_rms = float(np.sqrt(np.mean(np.square(arr, dtype=np.float64))))
        if not np.isfinite(raw_rms) or raw_rms < self.min_rms or raw_peak < min_peak or raw_rms > 1.0:
            return Transcription()

        norm_arr = normalize_speech_pcm(arr)
        wav_bytes = pcm_float32_to_wav_bytes(norm_arr, sample_rate=sample_rate)
        raw_text = self._post_wav(wav_bytes)
        dur_sec = float(arr.size) / float(sample_rate)
        text = clean_asr_text(raw_text, duration_sec=dur_sec, raw_rms=raw_rms)
        if not text:
            return Transcription(raw_rms=raw_rms)
        return Transcription(text, raw_rms, wav_bytes, self._verifier.confidence(text, norm_arr, sample_rate))
