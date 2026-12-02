"""Pure-CPU shared live video hub and NVR historical playback fMP4 streamer."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import re
import struct
import time
from collections import deque
from datetime import datetime, timedelta
from typing import AsyncIterator

from .config import Settings
from .nvr import NVRClient

logger = logging.getLogger(__name__)

_RTSP_CRED_RE = re.compile(r"rtsp://[^@\s]+@")
VIDEO_AUDIO_FILTER = "highpass=f=100,lowpass=f=3800,volume=14dB,alimiter=limit=0.95"


def _redact(text: str) -> str:
    return _RTSP_CRED_RE.sub("rtsp://***@", text or "")


def _build_fmp4_ffmpeg_args(
    rtsp_url: str,
    *,
    width: int,
    fps: int,
    crf: int,
    maxrate: str,
    bufsize: str,
    with_audio: bool,
    duration_sec: int | None = None,
) -> list[str]:
    """Build CPU-only FFmpeg args emitting MSE-compatible fMP4 (avc1.42c01f [+ mp4a.40.2])."""
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "warning",
        "-rtsp_transport",
        "tcp",
        "-timeout",
        "8000000",
        "-fflags",
        "+genpts+discardcorrupt",
        "-i",
        rtsp_url,
    ]
    if duration_sec is not None and duration_sec > 0:
        cmd += ["-t", str(duration_sec)]

    cmd += [
        "-map",
        "0:v:0",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-tune",
        "zerolatency",
        "-profile:v",
        "baseline",
        "-level",
        "3.1",
        "-pix_fmt",
        "yuv420p",
        "-r",
        str(fps),
        "-g",
        str(fps),
        "-keyint_min",
        str(fps),
        "-sc_threshold",
        "0",
        "-vf",
        f"scale={width}:-2",
        "-crf",
        str(crf),
        "-maxrate",
        maxrate,
        "-bufsize",
        bufsize,
        "-threads",
        "2",
    ]

    if with_audio:
        cmd += [
            "-map",
            "0:a:0?",
            "-af",
            VIDEO_AUDIO_FILTER,
            "-c:a",
            "aac",
            "-ar",
            "16000",
            "-ac",
            "1",
            "-b:a",
            "48k",
        ]
    else:
        cmd += ["-an"]

    cmd += [
        "-movflags",
        "frag_keyframe+empty_moov+default_base_moof+omit_tfhd_offset",
        "-f",
        "mp4",
        "pipe:1",
    ]
    return cmd


class _IsoBmffFragmentExtractor:
    """Incrementally extracts init segment (ftyp+moov) and complete (moof+mdat) fragments."""

    def __init__(self) -> None:
        self._buf = bytearray()
        self._ftyp: bytes | None = None
        self._init_sent = False
        self._pending_moof: bytes | None = None

    def feed(self, data: bytes) -> tuple[bytes | None, list[bytes]]:
        self._buf.extend(data)
        new_init: bytes | None = None
        fragments: list[bytes] = []

        while len(self._buf) >= 8:
            box_size = struct.unpack(">I", self._buf[0:4])[0]
            box_type = bytes(self._buf[4:8])
            header_len = 8

            if box_size == 1:
                if len(self._buf) < 16:
                    break
                box_size = struct.unpack(">Q", self._buf[8:16])[0]
                header_len = 16

            if box_size < header_len or box_size > 64 * 1024 * 1024:
                # Corrupt stream boundary; reset parser state cleanly.
                self._buf.clear()
                break

            if len(self._buf) < box_size:
                break

            box = bytes(self._buf[:box_size])
            del self._buf[:box_size]

            if box_type == b"ftyp":
                self._ftyp = box
                self._init_sent = False
                self._pending_moof = None
            elif box_type == b"moov":
                if self._ftyp is not None:
                    new_init = self._ftyp + box
                    self._init_sent = True
                    self._pending_moof = None
            elif box_type == b"moof":
                self._pending_moof = box
            elif box_type == b"mdat":
                if self._pending_moof is not None:
                    fragments.append(self._pending_moof + box)
                    self._pending_moof = None

        return new_init, fragments


async def _drain_stderr(stream: asyncio.StreamReader | None, label: str) -> None:
    if stream is None:
        return
    try:
        while True:
            line = await stream.readline()
            if not line:
                break
            text = _redact(line.decode("utf-8", errors="replace").strip())
            # Ignore expected HEVC initial GOP warnings before IDR arrives
            if text and "PPS id out of range" not in text and "Could not find ref" not in text:
                logger.debug("[%s] ffmpeg: %s", label, text)
    except asyncio.CancelledError:
        pass
    except Exception:
        pass


async def _terminate_process(proc: asyncio.subprocess.Process | None) -> None:
    if proc is None or proc.returncode is not None:
        return
    try:
        proc.terminate()
    except ProcessLookupError:
        return
    try:
        await asyncio.wait_for(proc.wait(), timeout=2.5)
    except asyncio.TimeoutError:
        try:
            proc.kill()
        except ProcessLookupError:
            return
        with contextlib.suppress(Exception):
            await asyncio.wait_for(proc.wait(), timeout=2.0)


class SharedLiveChannel:
    """Single FFmpeg producer fanning out cached init + GOP fragments to active HTTP viewers."""

    def __init__(self, nvr: NVRClient, channel_id: int, quality: str, with_audio: bool) -> None:
        self.nvr = nvr
        self.channel_id = channel_id
        self.quality = quality
        self.with_audio = with_audio
        self.label = f"live-D{channel_id}-{quality}{'-aud' if with_audio else ''}"

        self._lock = asyncio.Lock()
        self._subscribers: set[asyncio.Queue[bytes | None]] = set()
        self._init_segment: bytes | None = None
        self._last_fragment: bytes | None = None
        self._worker_task: asyncio.Task[None] | None = None
        self._grace_task: asyncio.Task[None] | None = None
        self._proc: asyncio.subprocess.Process | None = None
        self._closed = False

    async def subscribe(self) -> asyncio.Queue[bytes | None]:
        q: asyncio.Queue[bytes | None] = asyncio.Queue(maxsize=48)
        async with self._lock:
            self._closed = False
            if self._grace_task and not self._grace_task.done():
                self._grace_task.cancel()
                self._grace_task = None

            if self._init_segment:
                q.put_nowait(self._init_segment)
                if self._last_fragment:
                    q.put_nowait(self._last_fragment)

            self._subscribers.add(q)
            if self._worker_task is None or self._worker_task.done():
                self._worker_task = asyncio.create_task(self._run_loop(), name=self.label)
        return q

    async def unsubscribe(self, q: asyncio.Queue[bytes | None]) -> None:
        async with self._lock:
            self._subscribers.discard(q)
            if not self._subscribers and not self._closed:
                if self._grace_task and not self._grace_task.done():
                    self._grace_task.cancel()
                self._grace_task = asyncio.create_task(self._grace_shutdown(), name=f"{self.label}-grace")

    async def _grace_shutdown(self) -> None:
        try:
            await asyncio.sleep(8.0)
            async with self._lock:
                if self._subscribers:
                    return
                await self._stop_locked()
        except asyncio.CancelledError:
            pass

    async def close(self) -> None:
        async with self._lock:
            self._closed = True
            if self._grace_task and not self._grace_task.done():
                self._grace_task.cancel()
                self._grace_task = None
            for q in list(self._subscribers):
                with contextlib.suppress(asyncio.QueueFull):
                    q.put_nowait(None)
            self._subscribers.clear()
            await self._stop_locked()

    async def _stop_locked(self) -> None:
        task = self._worker_task
        self._worker_task = None
        proc = self._proc
        self._proc = None
        if proc is not None:
            await _terminate_process(proc)
        if task is not None and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
        self._init_segment = None
        self._last_fragment = None

    def _enqueue_fragment(self, chunk: bytes, is_init: bool) -> None:
        for q in list(self._subscribers):
            if q.full():
                # Never leave a viewer with an incomplete init; drop oldest whole fragment instead
                try:
                    _ = q.get_nowait()
                except asyncio.QueueEmpty:
                    pass
                if is_init:
                    while not q.empty():
                        try:
                            q.get_nowait()
                        except asyncio.QueueEmpty:
                            break
            with contextlib.suppress(asyncio.QueueFull):
                q.put_nowait(chunk)

    async def _run_loop(self) -> None:
        while not self._closed:
            async with self._lock:
                if not self._subscribers:
                    break

            substream = self.quality != "hd"
            rtsp_url = self.nvr.build_live_rtsp_url(self.channel_id, substream=substream)
            if self.quality == "hd":
                cmd = _build_fmp4_ffmpeg_args(
                    rtsp_url,
                    width=1280,
                    fps=18,
                    crf=24,
                    maxrate="1600k",
                    bufsize="3200k",
                    with_audio=self.with_audio,
                )
            else:
                cmd = _build_fmp4_ffmpeg_args(
                    rtsp_url,
                    width=640,
                    fps=12,
                    crf=28,
                    maxrate="450k",
                    bufsize="900k",
                    with_audio=self.with_audio,
                )

            proc: asyncio.subprocess.Process | None = None
            stderr_task: asyncio.Task[None] | None = None
            try:
                env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
                proc = await asyncio.create_subprocess_exec(
                    *cmd,
                    stdin=asyncio.subprocess.DEVNULL,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                    env=env,
                )
                async with self._lock:
                    self._proc = proc

                stderr_task = asyncio.create_task(_drain_stderr(proc.stderr, self.label))
                extractor = _IsoBmffFragmentExtractor()
                assert proc.stdout is not None

                while True:
                    chunk = await proc.stdout.read(32768)
                    if not chunk:
                        break
                    new_init, fragments = extractor.feed(chunk)
                    async with self._lock:
                        if not self._subscribers:
                            break
                        if new_init is not None:
                            self._init_segment = new_init
                            self._last_fragment = None
                            self._enqueue_fragment(new_init, is_init=True)
                        for frag in fragments:
                            self._last_fragment = frag
                            self._enqueue_fragment(frag, is_init=False)

                    async with self._lock:
                        if not self._subscribers:
                            break
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("[%s] stream loop error: %s", self.label, _redact(str(exc)))
            finally:
                if stderr_task and not stderr_task.done():
                    stderr_task.cancel()
                    with contextlib.suppress(asyncio.CancelledError, Exception):
                        await stderr_task
                async with self._lock:
                    if self._proc is proc:
                        self._proc = None
                await _terminate_process(proc)

            async with self._lock:
                if self._closed or not self._subscribers:
                    break
            await asyncio.sleep(1.5)


class LiveStreamHub:
    """Manages shared live video producers keyed by (channel_id, quality, audio)."""

    def __init__(self, nvr: NVRClient) -> None:
        self.nvr = nvr
        self._lock = asyncio.Lock()
        self._channels: dict[tuple[int, str, bool], SharedLiveChannel] = {}

    async def stream(
        self,
        channel_id: int,
        *,
        quality: str = "grid",
        with_audio: bool = False,
    ) -> AsyncIterator[bytes]:
        norm_q = "hd" if quality == "hd" else "grid"
        key = (channel_id, norm_q, bool(with_audio))
        async with self._lock:
            producer = self._channels.get(key)
            if producer is None:
                producer = SharedLiveChannel(self.nvr, channel_id, norm_q, bool(with_audio))
                self._channels[key] = producer

        queue = await producer.subscribe()
        try:
            while True:
                item = await queue.get()
                if item is None:
                    break
                yield item
        finally:
            await producer.unsubscribe(queue)

    async def close_all(self) -> None:
        async with self._lock:
            producers = list(self._channels.values())
            self._channels.clear()
        for p in producers:
            await p.close()


class PlaybackStreamManager:
    """Handles NVR historical segment listing (30s cache) and bounded playback fMP4 streaming."""

    MAX_CONCURRENT_STREAMS = 4

    def __init__(self, nvr: NVRClient, settings: Settings) -> None:
        self.nvr = nvr
        self.settings = settings
        self._seg_lock = asyncio.Lock()
        self._seg_cache: dict[tuple[int, str], tuple[float, list[dict]]] = {}
        self._proc_lock = asyncio.Lock()
        self._active_procs: deque[asyncio.subprocess.Process] = deque()

    async def get_day_segments(self, channel_id: int, date_str: str) -> dict:
        tz = self.settings.tz
        day_start = datetime.strptime(date_str, "%Y-%m-%d").replace(tzinfo=tz)
        day_end = day_start + timedelta(days=1)
        now = datetime.now(tz)
        is_today = date_str == now.strftime("%Y-%m-%d")
        query_end = min(day_end, now) if is_today else day_end
        now_sec = max(0, min(86400, int((now - day_start).total_seconds()))) if is_today else 86400

        if query_end <= day_start:
            return {"is_today": is_today, "now_sec": now_sec, "segments": []}

        cache_key = (channel_id, date_str)
        mono = time.monotonic()
        async with self._seg_lock:
            cached = self._seg_cache.get(cache_key)
            if cached and (mono - cached[0]) < 30.0:
                return {"is_today": is_today, "now_sec": now_sec, "segments": cached[1]}

        raw_segments = await asyncio.to_thread(
            self.nvr.search_recordings,
            channel_id,
            day_start,
            query_end,
        )

        normalized: list[dict] = []
        for seg in raw_segments:
            try:
                st = datetime.fromisoformat(seg["start_time_local"]).astimezone(tz)
                et = datetime.fromisoformat(seg["end_time_local"]).astimezone(tz)
            except Exception:
                continue
            clipped_st = max(st, day_start)
            clipped_et = min(et, query_end)
            if clipped_et <= clipped_st:
                continue
            start_sec = max(0, min(86400, int((clipped_st - day_start).total_seconds())))
            end_sec = max(start_sec + 1, min(86400, int((clipped_et - day_start).total_seconds())))
            normalized.append(
                {
                    "start_time": clipped_st.isoformat(timespec="seconds"),
                    "end_time": clipped_et.isoformat(timespec="seconds"),
                    "start_sec": start_sec,
                    "end_sec": end_sec,
                    "duration_sec": end_sec - start_sec,
                    "size_bytes": seg.get("size_bytes", 0),
                }
            )

        async with self._seg_lock:
            self._seg_cache[cache_key] = (time.monotonic(), normalized)

        return {"is_today": is_today, "now_sec": now_sec, "segments": normalized}

    async def stream_playback(
        self,
        channel_id: int,
        start_local: datetime,
        *,
        duration_sec: int = 600,
        quality: str = "sd",
        with_audio: bool = True,
        is_disconnected=None,
    ) -> AsyncIterator[bytes]:
        now = datetime.now(self.settings.tz)
        raw_end = start_local + timedelta(seconds=duration_sec + 5)
        # Never ask NVR playback past (now - 2s), otherwise Hikvision RTSP stalls waiting for future frames.
        max_safe_end = now - timedelta(seconds=2)
        end_local = min(raw_end, max_safe_end) if start_local < max_safe_end else raw_end
        effective_dur = max(10, min(duration_sec, int((end_local - start_local).total_seconds())))
        rtsp_url = self.nvr.build_playback_rtsp_url(channel_id, start_local, end_local)

        if quality == "hd":
            cmd = _build_fmp4_ffmpeg_args(
                rtsp_url,
                width=1280,
                fps=18,
                crf=23,
                maxrate="2000k",
                bufsize="4000k",
                with_audio=with_audio,
                duration_sec=effective_dur,
            )
        else:
            cmd = _build_fmp4_ffmpeg_args(
                rtsp_url,
                width=960,
                fps=18,
                crf=26,
                maxrate="1200k",
                bufsize="2400k",
                with_audio=with_audio,
                duration_sec=effective_dur,
            )

        evict_proc: asyncio.subprocess.Process | None = None
        proc: asyncio.subprocess.Process | None = None
        stderr_task: asyncio.Task[None] | None = None

        env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=env,
        )

        async with self._proc_lock:
            while len(self._active_procs) >= self.MAX_CONCURRENT_STREAMS:
                old = self._active_procs.popleft()
                if old.returncode is None:
                    evict_proc = old
                    break
            self._active_procs.append(proc)

        if evict_proc is not None:
            await _terminate_process(evict_proc)

        stderr_task = asyncio.create_task(
            _drain_stderr(proc.stderr, f"playback-D{channel_id}")
        )

        try:
            assert proc.stdout is not None
            idle_ticks = 0
            while True:
                if is_disconnected is not None and await is_disconnected():
                    break
                try:
                    chunk = await asyncio.wait_for(proc.stdout.read(32768), timeout=2.0)
                except asyncio.TimeoutError:
                    idle_ticks += 1
                    if idle_ticks >= 10:
                        break
                    continue
                if not chunk:
                    break
                idle_ticks = 0
                yield chunk
        finally:
            if stderr_task and not stderr_task.done():
                stderr_task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await stderr_task
            async with self._proc_lock:
                with contextlib.suppress(ValueError):
                    self._active_procs.remove(proc)
            await _terminate_process(proc)

    async def close_all(self) -> None:
        async with self._proc_lock:
            procs = list(self._active_procs)
            self._active_procs.clear()
        for p in procs:
            await _terminate_process(p)
