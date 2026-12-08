"""Hikvision NVR ISAPI & RTSP integration client."""

from __future__ import annotations

import logging
import re
import subprocess
import threading
import urllib.parse
import uuid
import xml.etree.ElementTree as ET
from datetime import datetime
from typing import Iterator
from xml.sax.saxutils import escape as xml_escape

import httpx
import numpy as np

from .config import Settings

logger = logging.getLogger(__name__)

# No spectral denoiser: afftdn on 8 kHz G.711 audio eats quiet speech and starves the VAD.
AUDIO_FILTER_CHAIN = "aresample=16000,highpass=f=120,lowpass=f=3600"


def parse_nvr_timestamp(ts: str, tz) -> datetime:
    """Parse Hikvision NVR search/playback timestamp (local wall-clock time with trailing 'Z')."""
    cleaned = ts.strip()
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1]
    elif "+" in cleaned[10:]:
        return datetime.fromisoformat(cleaned).astimezone(tz)
    return datetime.fromisoformat(cleaned).replace(tzinfo=tz)


def _strip_ns(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _find_text(elem: ET.Element, name: str, default: str = "") -> str:
    for node in elem.iter():
        if _strip_ns(node.tag) == name and node.text:
            return node.text.strip()
    return default


class NVRClient:
    """Handles Hikvision ISAPI snapshots, device health, recording search, and audio streams."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.base_url = f"http://{settings.nvr_host}:{settings.nvr_http_port}"
        self.auth = httpx.DigestAuth(settings.nvr_user, settings.nvr_pass)

    def _new_client(self, timeout: float = 10.0) -> httpx.Client:
        return httpx.Client(auth=self.auth, timeout=timeout, follow_redirects=True)

    def build_live_rtsp_url(self, channel_id: int, substream: bool = True) -> str:
        """Build authenticated RTSP URL with URL-encoded password."""
        enc_user = urllib.parse.quote(self.settings.nvr_user, safe="")
        enc_pass = urllib.parse.quote(self.settings.nvr_pass, safe="")
        stream_idx = 2 if substream else 1
        return (
            f"rtsp://{enc_user}:{enc_pass}@{self.settings.nvr_host}:"
            f"{self.settings.nvr_rtsp_port}/Streaming/Channels/{channel_id}0{stream_idx}"
        )

    def build_playback_rtsp_url(
        self,
        channel_id: int,
        start_local: datetime,
        end_local: datetime,
    ) -> str:
        """Build authenticated Hikvision NVR historical RTSP playback URL for main track {ch}01."""
        enc_user = urllib.parse.quote(self.settings.nvr_user, safe="")
        enc_pass = urllib.parse.quote(self.settings.nvr_pass, safe="")
        start_tag = start_local.astimezone(self.settings.tz).strftime("%Y%m%dT%H%M%SZ")
        end_tag = end_local.astimezone(self.settings.tz).strftime("%Y%m%dT%H%M%SZ")
        return (
            f"rtsp://{enc_user}:{enc_pass}@{self.settings.nvr_host}:"
            f"{self.settings.nvr_rtsp_port}/Streaming/tracks/{channel_id}01"
            f"?starttime={start_tag}&endtime={end_tag}"
        )

    def inject_rtsp_auth(self, uri: str) -> str:
        """Insert NVR username and URL-encoded password into a playback RTSP URI."""
        parsed = urllib.parse.urlsplit(uri)
        enc_user = urllib.parse.quote(self.settings.nvr_user, safe="")
        enc_pass = urllib.parse.quote(self.settings.nvr_pass, safe="")
        host_part = parsed.hostname or self.settings.nvr_host
        port_part = f":{parsed.port}" if parsed.port else f":{self.settings.nvr_rtsp_port}"
        netloc = f"{enc_user}:{enc_pass}@{host_part}{port_part}"
        return urllib.parse.urlunsplit((parsed.scheme or "rtsp", netloc, parsed.path, parsed.query, ""))

    def check_health(self) -> dict:
        """Query NVR deviceInfo to verify reachability and auth."""
        try:
            with self._new_client(timeout=4.0) as client:
                resp = client.get(f"{self.base_url}/ISAPI/System/deviceInfo")
                resp.raise_for_status()
                root = ET.fromstring(resp.text)
                model = _find_text(root, "model", "Hikvision NVR")
                name = _find_text(root, "deviceName", "NVR")
                return {
                    "reachable": True,
                    "model": model,
                    "device_name": name,
                    "host": self.settings.nvr_host,
                    "error": "",
                }
        except Exception as exc:
            return {
                "reachable": False,
                "model": "",
                "device_name": "",
                "host": self.settings.nvr_host,
                "error": str(exc),
            }

    def fetch_snapshot(self, channel_id: int) -> bytes:
        """Fetch live JPEG snapshot for a channel via ISAPI StreamingProxy at the configured resolution."""
        url = f"{self.base_url}/ISAPI/ContentMgmt/StreamingProxy/channels/{channel_id}01/picture"
        params = {
            "videoResolutionWidth": self.settings.snapshot_width,
            "videoResolutionHeight": self.settings.snapshot_height,
        }
        with self._new_client(timeout=8.0) as client:
            resp = client.get(url, params=params)
            resp.raise_for_status()
            if not resp.content or not resp.content.startswith(b"\xff\xd8"):
                raise RuntimeError(f"Channel {channel_id} returned invalid JPEG payload")
            return resp.content

    def search_recordings(
        self,
        channel_id: int,
        start_local: datetime,
        end_local: datetime,
    ) -> list[dict]:
        """Search NVR recordings on track {channel_id}01 within a local datetime window."""
        # Hikvision NVR expects local wall-clock time formatted with literal 'Z'
        start_nvr = start_local.astimezone(self.settings.tz).strftime("%Y-%m-%dT%H:%M:%SZ")
        end_nvr = end_local.astimezone(self.settings.tz).strftime("%Y-%m-%dT%H:%M:%SZ")
        track_id = f"{channel_id}01"
        segments: list[dict] = []
        position = 0
        page_size = 40
        search_id = str(uuid.uuid4()).upper()

        with self._new_client(timeout=15.0) as client:
            while True:
                body = f"""<?xml version="1.0" encoding="utf-8"?>
<CMSearchDescription>
  <searchID>{search_id}</searchID>
  <trackIDList><trackID>{track_id}</trackID></trackIDList>
  <timeSpanList><timeSpan>
    <startTime>{start_nvr}</startTime>
    <endTime>{end_nvr}</endTime>
  </timeSpan></timeSpanList>
  <maxResults>{page_size}</maxResults>
  <searchResultPosition>{position}</searchResultPosition>
  <metadataList><metadataDescriptor>//recordType.meta.std-cgi.com</metadataDescriptor></metadataList>
</CMSearchDescription>"""
                resp = client.post(
                    f"{self.base_url}/ISAPI/ContentMgmt/search",
                    content=body.encode("utf-8"),
                    headers={"Content-Type": "application/xml"},
                )
                resp.raise_for_status()
                root = ET.fromstring(resp.text)

                matched = 0
                for item in root.iter():
                    if _strip_ns(item.tag) != "searchMatchItem":
                        continue
                    matched += 1
                    seg_start = _find_text(item, "startTime")
                    seg_end = _find_text(item, "endTime")
                    uri = _find_text(item, "playbackURI")
                    size_text = "0"
                    m = re.search(r"[?&]size=(\d+)", uri)
                    if m:
                        size_text = m.group(1)
                    if uri and seg_start and seg_end:
                        start_dt = parse_nvr_timestamp(seg_start, self.settings.tz)
                        end_dt = parse_nvr_timestamp(seg_end, self.settings.tz)
                        segments.append(
                            {
                                "channel_id": channel_id,
                                "start_time_nvr": seg_start,
                                "end_time_nvr": seg_end,
                                "start_time_local": start_dt.isoformat(timespec="seconds"),
                                "end_time_local": end_dt.isoformat(timespec="seconds"),
                                "playback_uri": uri,
                                "size_bytes": int(size_text),
                            }
                        )

                status_str = _find_text(root, "responseStatusStrg", "").upper()
                if status_str != "MORE" or matched == 0:
                    break
                position += matched

        return segments

    def stream_recording_audio_pcm(
        self,
        playback_uri: str,
        *,
        skip_seconds: int = 0,
        max_seconds: int | None = None,
        stop_event: threading.Event | None = None,
    ) -> Iterator[np.ndarray]:
        """Yield 16 kHz float32 mono PCM chunks from a recorded NVR segment.

        Tries fast HTTP ISAPI download piped to FFmpeg first; if the NVR firmware
        rejects HTTP download, falls back cleanly to RTSP playback over TCP.
        """
        yielded_any = False
        try:
            for chunk in self._stream_via_isapi_download(
                playback_uri,
                skip_seconds=skip_seconds,
                max_seconds=max_seconds,
                stop_event=stop_event,
            ):
                yielded_any = True
                yield chunk
        except Exception as exc:
            logger.info("ISAPI /download fallback to RTSP playback (%s)", exc)

        if yielded_any or (stop_event and stop_event.is_set()):
            return

        yield from self._stream_via_rtsp_playback(
            playback_uri,
            skip_seconds=skip_seconds,
            max_seconds=max_seconds,
            stop_event=stop_event,
        )

    def _ffmpeg_pcm_cmd(
        self,
        input_source: str,
        skip_seconds: int,
        max_seconds: int | None,
        is_rtsp: bool,
    ) -> list[str]:
        cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error"]
        if is_rtsp:
            cmd += ["-rtsp_transport", "tcp", "-timeout", "10000000"]
        cmd += ["-i", input_source, "-vn"]
        if skip_seconds > 0:
            cmd += ["-ss", str(skip_seconds)]
        if max_seconds and max_seconds > 0:
            cmd += ["-t", str(max_seconds)]
        cmd += [
            "-af",
            AUDIO_FILTER_CHAIN,
            "-ar",
            "16000",
            "-ac",
            "1",
            "-f",
            "f32le",
            "pipe:1",
        ]
        return cmd

    def _stream_via_isapi_download(
        self,
        playback_uri: str,
        *,
        skip_seconds: int,
        max_seconds: int | None,
        stop_event: threading.Event | None,
    ) -> Iterator[np.ndarray]:
        download_url = f"{self.base_url}/ISAPI/ContentMgmt/download"
        xml_body = (
            '<?xml version="1.0" encoding="utf-8"?>'
            f"<downloadRequest><playbackURI>{xml_escape(playback_uri)}</playbackURI></downloadRequest>"
        )

        with self._new_client(timeout=httpx.Timeout(15.0, read=60.0)) as client:
            with client.stream(
                "POST",
                download_url,
                content=xml_body.encode("utf-8"),
                headers={"Content-Type": "application/xml"},
            ) as resp:
                if resp.status_code >= 400:
                    raise RuntimeError(f"ISAPI download returned HTTP {resp.status_code}")

                proc = subprocess.Popen(
                    self._ffmpeg_pcm_cmd(
                        "pipe:0",
                        skip_seconds=skip_seconds,
                        max_seconds=max_seconds,
                        is_rtsp=False,
                    ),
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                )

                def _writer() -> None:
                    try:
                        assert proc.stdin is not None
                        for raw_bytes in resp.iter_bytes(chunk_size=65536):
                            if stop_event and stop_event.is_set():
                                break
                            if raw_bytes:
                                proc.stdin.write(raw_bytes)
                    except (BrokenPipeError, OSError):
                        pass
                    finally:
                        try:
                            if proc.stdin:
                                proc.stdin.close()
                        except OSError:
                            pass

                writer_thread = threading.Thread(target=_writer, daemon=True)
                writer_thread.start()

                bytes_per_chunk = 512 * 4 * 10  # ~0.32s per read
                try:
                    assert proc.stdout is not None
                    while True:
                        if stop_event and stop_event.is_set():
                            break
                        buf = proc.stdout.read(bytes_per_chunk)
                        if not buf:
                            break
                        valid_len = (len(buf) // 4) * 4
                        if valid_len > 0:
                            yield np.frombuffer(buf[:valid_len], dtype=np.float32).copy()
                finally:
                    if proc.poll() is None:
                        proc.terminate()
                        try:
                            proc.wait(timeout=3)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                    writer_thread.join(timeout=2)

    def _stream_via_rtsp_playback(
        self,
        playback_uri: str,
        *,
        skip_seconds: int,
        max_seconds: int | None,
        stop_event: threading.Event | None,
    ) -> Iterator[np.ndarray]:
        auth_uri = self.inject_rtsp_auth(playback_uri)
        proc = subprocess.Popen(
            self._ffmpeg_pcm_cmd(
                auth_uri,
                skip_seconds=skip_seconds,
                max_seconds=max_seconds,
                is_rtsp=True,
            ),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        bytes_per_chunk = 512 * 4 * 10
        try:
            assert proc.stdout is not None
            while True:
                if stop_event and stop_event.is_set():
                    break
                buf = proc.stdout.read(bytes_per_chunk)
                if not buf:
                    break
                valid_len = (len(buf) // 4) * 4
                if valid_len > 0:
                    yield np.frombuffer(buf[:valid_len], dtype=np.float32).copy()
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    proc.kill()
