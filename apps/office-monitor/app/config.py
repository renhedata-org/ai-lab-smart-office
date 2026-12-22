"""Application settings loaded from environment variables."""

from __future__ import annotations

import secrets
import urllib.parse
from functools import lru_cache
from pathlib import Path
from typing import Literal
from zoneinfo import ZoneInfo

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration for Smart Office AI Hub."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    nvr_host: str = Field(default="")
    nvr_http_port: int = Field(default=80)
    nvr_rtsp_port: int = Field(default=554)
    nvr_user: str = Field(default="admin")
    nvr_pass: str = Field(default="")
    nvr_channels: str = Field(default="1,2,3,4,5,6,7,8")

    app_username: str = Field(default="admin")
    app_password: str = Field(default="office-admin-change-me")
    session_secret: str = Field(default="")

    llm_base_url: str = Field(default="http://host.docker.internal:8000/v1")
    llm_api_key: str = Field(default="local-vllm")
    llm_model: str = Field(default="inkling-unbound")
    llm_max_tokens: int = Field(default=16384)
    llm_timeout_sec: int = Field(default=120)

    poll_interval_seconds: int = Field(default=30, ge=5, le=3600)
    yolo_conf: float = Field(default=0.35, ge=0.05, le=0.95)
    yolo_imgsz: int = Field(default=1280)
    snapshot_width: int = Field(default=1920, ge=320, le=3840)
    snapshot_height: int = Field(default=1080, ge=240, le=2160)

    # auto: use CUDA (ONNX Runtime + FFmpeg NVDEC/NVENC) when available, else CPU
    inference_device: Literal["auto", "cuda", "cpu"] = Field(default="auto")
    # GPU index as seen inside the container (compose/Coolify expose only the chosen GPU)
    cuda_device_id: int = Field(default=0, ge=0)

    door_channel_id: int = Field(default=6)
    door_analysis_enabled: bool = Field(default=True)
    door_fps: int = Field(default=5, ge=2, le=10)
    zone_reid_interval_polls: int = Field(default=2, ge=1, le=20)

    safety_enabled: bool = Field(default=True)
    safety_fps: int = Field(default=5, ge=1, le=10)
    # Channels with a desk zone run faster: a fall from desk height lasts only ~0.4 s
    safety_desk_fps: int = Field(default=12, ge=5, le=25)
    safety_fire_interval_sec: float = Field(default=1.0, ge=0.2, le=10.0)
    safety_pose_interval_sec: float = Field(default=0.35, ge=0.1, le=2.0)

    bark_server_url: str = Field(default="https://api.day.app")
    bark_device_key: str = Field(default="")
    bark_group: str = Field(default="智慧办公室预警")
    bark_ttl: int = Field(default=600, ge=60, le=86400)
    webhook_url: str = Field(default="")
    webhook_secret: str = Field(default="")
    public_base_url: str = Field(default="")

    audio_live_enabled: bool = Field(default=True)
    audio_vad_threshold: float = Field(default=0.45, ge=0.1, le=0.95)
    audio_min_silence_sec: float = Field(default=0.95, ge=0.3, le=4.0)
    audio_min_speech_sec: float = Field(default=0.65, ge=0.2, le=5.0)
    audio_max_speech_sec: float = Field(default=12.0, ge=5.0, le=30.0)
    audio_min_rms: float = Field(default=0.018)
    audio_vad_gain: float = Field(default=2.2, ge=1.0, le=6.0)
    audio_skip_silent_recordings: bool = Field(default=True)

    asr_api_url: str = Field(default="http://host.docker.internal:10095/transcribe")
    asr_timeout_sec: int = Field(default=45, ge=5, le=300)

    recordings_enabled: bool = Field(default=True)
    recording_segment_seconds: int = Field(default=180, ge=30, le=1800)
    recording_save_clips: bool = Field(default=True)

    summary_auto_interval_minutes: int = Field(default=15, ge=0)
    retention_days: int = Field(default=30, ge=1)
    timezone: str = Field(default="Asia/Shanghai")
    data_dir: str = Field(default="/data")
    models_dir: str = Field(default="/app/models")

    @property
    def channel_ids(self) -> list[int]:
        """Parse comma-separated NVR channel IDs."""
        ids: list[int] = []
        for part in self.nvr_channels.split(","):
            part = part.strip()
            if part.isdigit():
                ids.append(int(part))
        return ids or [1, 2, 3, 4, 5, 6, 7, 8]

    @property
    def tz(self) -> ZoneInfo:
        """Return configured ZoneInfo timezone."""
        return ZoneInfo(self.timezone)

    @property
    def data_path(self) -> Path:
        """Ensure and return data directory path."""
        p = Path(self.data_dir)
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def models_path(self) -> Path:
        """Return models directory path."""
        return Path(self.models_dir)

    @property
    def recordings_path(self) -> Path:
        """Ensure and return recordings root directory path."""
        p = self.data_path / "recordings"
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def persons_path(self) -> Path:
        """Ensure and return persons/entrance image storage root path."""
        p = self.data_path / "persons"
        for sub in ("avatars", "faces", "events"):
            (p / sub).mkdir(parents=True, exist_ok=True)
        return p

    @property
    def alerts_path(self) -> Path:
        """Ensure and return safety alert snapshot storage root path."""
        p = self.data_path / "alerts"
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def asr_health_url(self) -> str:
        """Derive /health URL from configured asr_api_url."""
        parsed = urllib.parse.urlsplit(self.asr_api_url.strip())
        return urllib.parse.urlunsplit((parsed.scheme or "http", parsed.netloc, "/health", "", ""))

    def resolve_session_secret(self) -> str:
        """Return configured session secret or persist an auto-generated one."""
        if self.session_secret.strip():
            return self.session_secret.strip()
        secret_file = self.data_path / ".session_secret"
        if secret_file.exists():
            stored = secret_file.read_text(encoding="utf-8").strip()
            if stored:
                return stored
        generated = secrets.token_hex(32)
        secret_file.write_text(generated, encoding="utf-8")
        try:
            secret_file.chmod(0o600)
        except OSError:
            pass
        return generated


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached singleton Settings instance."""
    return Settings()
