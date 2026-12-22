"""SQLite storage layer (WAL mode) for Smart Office AI Hub."""

from __future__ import annotations

import copy
import json
import shutil
import sqlite3
import threading
from bisect import bisect_left, bisect_right
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from .safety_models import DETECTOR_VERSION

# Face (ArcFace w600k_r50) + body (YoutuReID) embedding pair; vectors and thresholds from other pairs are not comparable.
EMBEDDING_MODEL_VERSION = "w600k_r50+youtu_reid_2021nov"

_UNSET: Any = object()


class Database:
    """Thread-safe SQLite database wrapper for channels, occupancy, transcripts, and summaries."""

    def __init__(self, db_path: Path, timezone) -> None:
        self.db_path = db_path
        self.tz = timezone
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False, timeout=30.0)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute("PRAGMA busy_timeout=10000;")
        self._init_schema()

    def _now_iso(self) -> str:
        return datetime.now(self.tz).isoformat(timespec="seconds")

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS channels (
                    channel_id INTEGER PRIMARY KEY,
                    name TEXT NOT NULL,
                    zone TEXT NOT NULL DEFAULT '办公区',
                    count_enabled INTEGER NOT NULL DEFAULT 1,
                    audio_enabled INTEGER NOT NULL DEFAULT 1,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS occupancy_samples (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    sampled_at TEXT NOT NULL,
                    date_str TEXT NOT NULL,
                    total_count INTEGER NOT NULL,
                    channel_counts_json TEXT NOT NULL,
                    detections_json TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_occupancy_date_time
                    ON occupancy_samples(date_str, sampled_at);

                CREATE TABLE IF NOT EXISTS transcripts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    channel_id INTEGER NOT NULL,
                    channel_name TEXT NOT NULL,
                    date_str TEXT NOT NULL,
                    start_time TEXT NOT NULL,
                    end_time TEXT NOT NULL,
                    duration_sec REAL NOT NULL,
                    text TEXT NOT NULL,
                    source TEXT NOT NULL DEFAULT 'live',
                    audio_rms REAL NOT NULL DEFAULT 0.0,
                    audio_path TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_transcripts_date_ch_time
                    ON transcripts(date_str, channel_id, start_time);

                CREATE TABLE IF NOT EXISTS audio_recordings (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    channel_id INTEGER NOT NULL,
                    channel_name TEXT NOT NULL,
                    date_str TEXT NOT NULL,
                    start_time TEXT NOT NULL,
                    end_time TEXT NOT NULL,
                    duration_sec REAL NOT NULL,
                    file_path TEXT NOT NULL UNIQUE,
                    size_bytes INTEGER NOT NULL DEFAULT 0,
                    source TEXT NOT NULL DEFAULT 'live',
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_recordings_date_ch_time
                    ON audio_recordings(date_str, channel_id, start_time);

                CREATE TABLE IF NOT EXISTS summaries (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    date_str TEXT NOT NULL,
                    scope TEXT NOT NULL DEFAULT 'all',
                    summary_markdown TEXT NOT NULL,
                    topics_json TEXT NOT NULL,
                    transcript_count INTEGER NOT NULL DEFAULT 0,
                    model_name TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_summaries_date_scope_created
                    ON summaries(date_str, scope, created_at);

                CREATE TABLE IF NOT EXISTS backfill_jobs (
                    id TEXT PRIMARY KEY,
                    date_str TEXT NOT NULL,
                    channels_json TEXT NOT NULL,
                    status TEXT NOT NULL,
                    progress_text TEXT NOT NULL DEFAULT '',
                    segments_total INTEGER NOT NULL DEFAULT 0,
                    segments_done INTEGER NOT NULL DEFAULT 0,
                    transcripts_added INTEGER NOT NULL DEFAULT 0,
                    error TEXT NOT NULL DEFAULT '',
                    started_at TEXT NOT NULL,
                    finished_at TEXT NOT NULL DEFAULT ''
                );

                CREATE TABLE IF NOT EXISTS persons (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    role TEXT NOT NULL DEFAULT '同事',
                    is_known INTEGER NOT NULL DEFAULT 0,
                    avatar_path TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'out',
                    last_direction TEXT NOT NULL DEFAULT '',
                    last_event_at TEXT NOT NULL DEFAULT '',
                    last_zone_channel_id INTEGER,
                    last_zone_name TEXT NOT NULL DEFAULT '',
                    last_seen_at TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_persons_status ON persons(status);

                CREATE TABLE IF NOT EXISTS person_embeddings (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    person_id INTEGER NOT NULL,
                    kind TEXT NOT NULL,
                    date_str TEXT NOT NULL DEFAULT '',
                    vector_blob BLOB NOT NULL,
                    quality REAL NOT NULL DEFAULT 0.0,
                    image_path TEXT NOT NULL DEFAULT '',
                    source TEXT NOT NULL DEFAULT 'door',
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_person_emb_kind_date
                    ON person_embeddings(kind, date_str, person_id);

                CREATE TABLE IF NOT EXISTS door_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    person_id INTEGER NOT NULL,
                    person_name TEXT NOT NULL,
                    date_str TEXT NOT NULL,
                    event_time TEXT NOT NULL,
                    channel_id INTEGER NOT NULL,
                    direction TEXT NOT NULL,
                    match_method TEXT NOT NULL DEFAULT '',
                    match_score REAL NOT NULL DEFAULT 0.0,
                    snapshot_path TEXT NOT NULL DEFAULT '',
                    face_path TEXT NOT NULL DEFAULT '',
                    track_id INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_door_events_date_time
                    ON door_events(date_str, event_time DESC, id DESC);
                CREATE INDEX IF NOT EXISTS idx_door_events_person_date
                    ON door_events(person_id, date_str, event_time ASC);

                CREATE TABLE IF NOT EXISTS person_zone_sightings (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    person_id INTEGER NOT NULL,
                    person_name TEXT NOT NULL,
                    channel_id INTEGER NOT NULL,
                    channel_name TEXT NOT NULL DEFAULT '',
                    zone TEXT NOT NULL DEFAULT '',
                    date_str TEXT NOT NULL,
                    seen_at TEXT NOT NULL,
                    match_method TEXT NOT NULL DEFAULT '',
                    match_score REAL NOT NULL DEFAULT 0.0,
                    bbox_json TEXT NOT NULL DEFAULT '{}'
                );
                CREATE INDEX IF NOT EXISTS idx_zone_sightings_date_ch_time
                    ON person_zone_sightings(date_str, channel_id, seen_at DESC);

                CREATE TABLE IF NOT EXISTS kv_settings (
                    key TEXT PRIMARY KEY,
                    value_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS safety_alerts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    date_str TEXT NOT NULL,
                    event_time TEXT NOT NULL,
                    channel_id INTEGER NOT NULL,
                    channel_name TEXT NOT NULL DEFAULT '',
                    alert_type TEXT NOT NULL,
                    severity TEXT NOT NULL DEFAULT 'warning',
                    title TEXT NOT NULL,
                    summary TEXT NOT NULL DEFAULT '',
                    confidence REAL NOT NULL DEFAULT 0.0,
                    zone_name TEXT NOT NULL DEFAULT '',
                    bbox_json TEXT NOT NULL DEFAULT '[]',
                    meta_json TEXT NOT NULL DEFAULT '{}',
                    snapshot_path TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'open',
                    push_status TEXT NOT NULL DEFAULT 'pending',
                    push_detail TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_safety_alerts_date_time
                    ON safety_alerts(date_str, event_time DESC, id DESC);
                CREATE INDEX IF NOT EXISTS idx_safety_alerts_status
                    ON safety_alerts(status, date_str);
                """
            )
            def _columns(table: str) -> set[str]:
                return {row["name"] for row in self._conn.execute(f"PRAGMA table_info({table})").fetchall()}

            if "audio_path" not in _columns("transcripts"):
                self._conn.execute(
                    "ALTER TABLE transcripts ADD COLUMN audio_path TEXT NOT NULL DEFAULT ''"
                )
            if "confidence" not in _columns("transcripts"):
                # NULL: transcribed without a second recognizer to compare against
                self._conn.execute("ALTER TABLE transcripts ADD COLUMN confidence REAL")
            channel_cols = _columns("channels")
            if "ignore_zones_json" not in channel_cols:
                self._conn.execute(
                    "ALTER TABLE channels ADD COLUMN ignore_zones_json TEXT NOT NULL DEFAULT '[]'"
                )
            if "min_conf" not in channel_cols:
                self._conn.execute("ALTER TABLE channels ADD COLUMN min_conf REAL")
            if "model" not in _columns("person_embeddings"):
                # '' marks legacy vectors produced before embedding models were versioned
                self._conn.execute(
                    "ALTER TABLE person_embeddings ADD COLUMN model TEXT NOT NULL DEFAULT ''"
                )
            self._conn.commit()

    def seed_channels(self, channel_ids: list[int]) -> None:
        """Seed default rows for configured NVR channels if missing."""
        now = self._now_iso()
        with self._lock:
            for ch in channel_ids:
                self._conn.execute(
                    """
                    INSERT OR IGNORE INTO channels
                        (channel_id, name, zone, count_enabled, audio_enabled, updated_at)
                    VALUES (?, ?, ?, 1, 1, ?)
                    """,
                    (ch, f"通道 D{ch}", "办公区", now),
                )
            self._conn.commit()

    _CHANNEL_COLUMNS = (
        "channel_id, name, zone, count_enabled, audio_enabled, updated_at, ignore_zones_json, min_conf"
    )

    @staticmethod
    def _channel_row(r: sqlite3.Row) -> dict[str, Any]:
        return {
            "channel_id": r["channel_id"],
            "name": r["name"],
            "zone": r["zone"],
            "count_enabled": bool(r["count_enabled"]),
            "audio_enabled": bool(r["audio_enabled"]),
            "updated_at": r["updated_at"],
            "ignore_zones": json.loads(r["ignore_zones_json"] or "[]"),
            "min_conf": r["min_conf"],
        }

    def list_channels(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                f"SELECT {self._CHANNEL_COLUMNS} FROM channels ORDER BY channel_id ASC"
            ).fetchall()
        return [self._channel_row(r) for r in rows]

    def get_channel(self, channel_id: int) -> dict[str, Any] | None:
        with self._lock:
            r = self._conn.execute(
                f"SELECT {self._CHANNEL_COLUMNS} FROM channels WHERE channel_id = ?",
                (channel_id,),
            ).fetchone()
        return self._channel_row(r) if r else None

    def update_channel(
        self,
        channel_id: int,
        *,
        name: str | None = None,
        zone: str | None = None,
        count_enabled: bool | None = None,
        audio_enabled: bool | None = None,
        ignore_zones: list[list[list[float]]] | None = None,
        min_conf: float | None | object = _UNSET,
    ) -> dict[str, Any] | None:
        """Patch a channel; `ignore_zones` replaces all polygons, `min_conf=None` clears the override."""
        current = self.get_channel(channel_id)
        if not current:
            return None
        new_name = name.strip() if name is not None and name.strip() else current["name"]
        new_zone = zone.strip() if zone is not None and zone.strip() else current["zone"]
        new_count = int(count_enabled) if count_enabled is not None else int(current["count_enabled"])
        new_audio = int(audio_enabled) if audio_enabled is not None else int(current["audio_enabled"])
        new_zones = ignore_zones if ignore_zones is not None else current["ignore_zones"]
        new_min_conf = current["min_conf"] if min_conf is _UNSET else min_conf
        now = self._now_iso()
        with self._lock:
            self._conn.execute(
                """
                UPDATE channels
                SET name = ?, zone = ?, count_enabled = ?, audio_enabled = ?,
                    ignore_zones_json = ?, min_conf = ?, updated_at = ?
                WHERE channel_id = ?
                """,
                (
                    new_name,
                    new_zone,
                    new_count,
                    new_audio,
                    json.dumps(new_zones, ensure_ascii=False),
                    new_min_conf,
                    now,
                    channel_id,
                ),
            )
            self._conn.commit()
        return self.get_channel(channel_id)

    def insert_occupancy_sample(
        self,
        sampled_at: str,
        date_str: str,
        total_count: int,
        channel_counts: dict[str, int],
        detections: dict[str, Any],
    ) -> int:
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO occupancy_samples
                    (sampled_at, date_str, total_count, channel_counts_json, detections_json)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    sampled_at,
                    date_str,
                    total_count,
                    json.dumps(channel_counts, ensure_ascii=False),
                    json.dumps(detections, ensure_ascii=False),
                ),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def list_occupancy_samples(self, date_str: str, limit: int = 2000) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT id, sampled_at, date_str, total_count, channel_counts_json
                FROM occupancy_samples
                WHERE date_str = ?
                ORDER BY sampled_at ASC
                LIMIT ?
                """,
                (date_str, limit),
            ).fetchall()
        result: list[dict[str, Any]] = []
        for r in rows:
            result.append(
                {
                    "id": r["id"],
                    "sampled_at": r["sampled_at"],
                    "date_str": r["date_str"],
                    "total_count": r["total_count"],
                    "channel_counts": json.loads(r["channel_counts_json"]),
                }
            )
        return result

    def get_latest_occupancy_sample(self, date_str: str | None = None) -> dict[str, Any] | None:
        with self._lock:
            if date_str:
                r = self._conn.execute(
                    """
                    SELECT id, sampled_at, date_str, total_count, channel_counts_json, detections_json
                    FROM occupancy_samples
                    WHERE date_str = ?
                    ORDER BY sampled_at DESC, id DESC
                    LIMIT 1
                    """,
                    (date_str,),
                ).fetchone()
            else:
                r = self._conn.execute(
                    """
                    SELECT id, sampled_at, date_str, total_count, channel_counts_json, detections_json
                    FROM occupancy_samples
                    ORDER BY sampled_at DESC, id DESC
                    LIMIT 1
                    """
                ).fetchone()
        if not r:
            return None
        return {
            "id": r["id"],
            "sampled_at": r["sampled_at"],
            "date_str": r["date_str"],
            "total_count": r["total_count"],
            "channel_counts": json.loads(r["channel_counts_json"]),
            "detections": json.loads(r["detections_json"]),
        }

    @staticmethod
    def _enrich_transcript(row: dict[str, Any]) -> dict[str, Any]:
        ap = row.get("audio_path") or ""
        row["audio_path"] = ap
        row["has_audio"] = bool(ap)
        row["audio_url"] = f"/api/recordings/clip/{row['id']}" if ap else ""
        return row

    OPEN_OFFICE_CHANNELS = frozenset({1, 2, 3, 4, 6, 7, 8})

    @staticmethod
    def _parse_dt_safe(iso_str: str) -> datetime | None:
        try:
            return datetime.fromisoformat(iso_str)
        except Exception:
            return None

    def insert_transcript_dedup(
        self,
        *,
        channel_id: int,
        channel_name: str,
        date_str: str,
        start_time: str,
        end_time: str,
        duration_sec: float,
        text: str,
        source: str,
        audio_rms: float,
        audio_path: str = "",
        confidence: float | None = None,
    ) -> dict[str, Any] | None:
        """Insert a transcript segment unless it duplicates a same-channel row or an open-office peer.

        Open-office peers (other open-office channels) are the same utterance when either
        the audio overlaps strongly and one side is a much quieter echo, or the start times are
        within 5 s / intervals overlap >= 30% of the shorter one and the normalized texts are
        similar (SequenceMatcher ratio >= 0.5). Only the louder (higher audio_rms) copy is kept.
        """
        from difflib import SequenceMatcher

        def _norm_text(value: str) -> str:
            return "".join(ch for ch in value if ch.isalnum()).lower()

        cleaned = text.strip()
        if not cleaned:
            return None
        start_dt = self._parse_dt_safe(start_time)
        end_dt = self._parse_dt_safe(end_time)
        if start_dt is not None:
            window_lo = (start_dt - timedelta(seconds=4)).isoformat(timespec="seconds")
            window_hi = (start_dt + timedelta(seconds=4)).isoformat(timespec="seconds")
            # Wide enough to catch a long peer segment that started earlier but still overlaps
            cross_lo = (start_dt - timedelta(seconds=40)).isoformat(timespec="seconds")
            cross_hi = ((end_dt or start_dt) + timedelta(seconds=5)).isoformat(timespec="seconds")
        else:
            window_lo = window_hi = cross_lo = cross_hi = start_time

        now = self._now_iso()
        new_rms = float(audio_rms or 0.0)
        new_s = start_dt.timestamp() if start_dt else 0.0
        new_e = end_dt.timestamp() if end_dt else (new_s + max(0.5, float(duration_sec or 0.5)))

        with self._lock:
            existing = self._conn.execute(
                """
                SELECT id, text FROM transcripts
                WHERE date_str = ? AND channel_id = ?
                  AND start_time BETWEEN ? AND ?
                """,
                (date_str, channel_id, window_lo, window_hi),
            ).fetchall()
            for row in existing:
                old_text = row["text"].strip()
                if old_text == cleaned or old_text in cleaned or cleaned in old_text:
                    return None

            # Cross-channel open-office echo dedup
            if channel_id in self.OPEN_OFFICE_CHANNELS and start_dt is not None:
                peers = self._conn.execute(
                    """
                    SELECT id, channel_id, start_time, end_time, duration_sec, audio_rms, text
                    FROM transcripts
                    WHERE date_str = ? AND channel_id != ?
                      AND start_time BETWEEN ? AND ?
                    """,
                    (date_str, channel_id, cross_lo, cross_hi),
                ).fetchall()
                new_norm = _norm_text(cleaned)
                to_replace: list[int] = []
                for p in peers:
                    if int(p["channel_id"]) not in self.OPEN_OFFICE_CHANNELS:
                        continue
                    p_st = self._parse_dt_safe(p["start_time"])
                    p_en = self._parse_dt_safe(p["end_time"])
                    if p_st is None:
                        continue
                    ps = p_st.timestamp()
                    pe = p_en.timestamp() if p_en else (ps + max(0.5, float(p["duration_sec"] or 0.5)))
                    min_d = max(0.5, min(max(0.5, new_e - new_s), max(0.5, pe - ps)))
                    ov_ratio = (min(new_e, pe) - max(new_s, ps)) / min_d
                    ex_rms = float(p["audio_rms"] or 0.0)
                    # Far-mic echo: strong overlap and one side clearly quieter
                    if ov_ratio >= 0.45:
                        if ex_rms > new_rms * 1.15 and new_rms < 0.070:
                            return None
                        if new_rms > ex_rms * 1.20 and ex_rms < 0.070:
                            to_replace.append(int(p["id"]))
                            continue
                    # Same sentence transcribed from two mics
                    if abs(ps - new_s) <= 5.0 or ov_ratio >= 0.30:
                        p_norm = _norm_text(p["text"] or "")
                        if (
                            new_norm
                            and p_norm
                            and SequenceMatcher(None, new_norm, p_norm, autojunk=False).ratio() >= 0.5
                        ):
                            if ex_rms >= new_rms:
                                return None
                            to_replace.append(int(p["id"]))
                if to_replace:
                    self._conn.executemany(
                        "DELETE FROM transcripts WHERE id = ?", [(rid,) for rid in to_replace]
                    )

            cur = self._conn.execute(
                """
                INSERT INTO transcripts
                    (channel_id, channel_name, date_str, start_time, end_time,
                     duration_sec, text, source, audio_rms, audio_path, confidence, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    channel_id,
                    channel_name,
                    date_str,
                    start_time,
                    end_time,
                    round(duration_sec, 2),
                    cleaned,
                    source,
                    round(audio_rms, 5),
                    audio_path,
                    confidence,
                    now,
                ),
            )
            self._conn.commit()
            row_id = int(cur.lastrowid)
        return self._enrich_transcript(
            {
                "id": row_id,
                "channel_id": channel_id,
                "channel_name": channel_name,
                "date_str": date_str,
                "start_time": start_time,
                "end_time": end_time,
                "duration_sec": round(duration_sec, 2),
                "text": cleaned,
                "source": source,
                "audio_rms": round(audio_rms, 5),
                "audio_path": audio_path,
                "confidence": confidence,
                "created_at": now,
            }
        )

    def get_transcript(self, transcript_id: int) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT id, channel_id, channel_name, date_str, start_time, end_time, "
                "duration_sec, text, source, audio_rms, audio_path, confidence, created_at "
                "FROM transcripts WHERE id = ?",
                (transcript_id,),
            ).fetchone()
        return self._enrich_transcript(dict(row)) if row else None

    def list_transcripts(
        self,
        date_str: str,
        *,
        channel_id: int | None = None,
        query: str | None = None,
        limit: int = 500,
    ) -> list[dict[str, Any]]:
        sql = (
            "SELECT id, channel_id, channel_name, date_str, start_time, end_time, "
            "duration_sec, text, source, audio_rms, audio_path, confidence, created_at "
            "FROM transcripts WHERE date_str = ?"
        )
        params: list[Any] = [date_str]
        if channel_id is not None:
            sql += " AND channel_id = ?"
            params.append(channel_id)
        if query and query.strip():
            sql += " AND text LIKE ?"
            params.append(f"%{query.strip()}%")
        sql += " ORDER BY start_time DESC, id DESC LIMIT ?"
        params.append(limit)
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        return [self._enrich_transcript(dict(r)) for r in rows]

    def list_transcripts_chronological(
        self,
        date_str: str,
        *,
        channel_id: int | None = None,
    ) -> list[dict[str, Any]]:
        """Every transcript of the day, oldest first."""
        sql = (
            "SELECT id, channel_id, channel_name, date_str, start_time, end_time, "
            "duration_sec, text, source, audio_rms, audio_path, confidence, created_at "
            "FROM transcripts WHERE date_str = ?"
        )
        params: list[Any] = [date_str]
        if channel_id is not None:
            sql += " AND channel_id = ?"
            params.append(channel_id)
        sql += " ORDER BY start_time ASC, id ASC"
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        return [self._enrich_transcript(dict(r)) for r in rows]

    def count_transcripts(self, date_str: str) -> int:
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*) AS cnt FROM transcripts WHERE date_str = ?",
                (date_str,),
            ).fetchone()
        return int(row["cnt"]) if row else 0

    def delete_transcript(self, transcript_id: int) -> str | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT audio_path FROM transcripts WHERE id = ?", (transcript_id,)
            ).fetchone()
            if not row:
                return None
            ap = row["audio_path"] or ""
            self._conn.execute("DELETE FROM transcripts WHERE id = ?", (transcript_id,))
            self._conn.commit()
        return ap

    def cleanup_noisy_transcripts(self, date_str: str) -> dict[str, Any]:
        """Remove hallucination loops and weaker overlapping open-office echoes for a date."""
        from .asr import clean_asr_text

        rows = self.list_transcripts_chronological(date_str)
        drop_ids: set[int] = set()
        drop_paths: list[str] = []
        hallucination_count = 0
        echo_count = 0

        surviving: list[tuple[int, int, float, float, float, str]] = []
        for r in rows:
            tid = int(r["id"])
            cleaned = clean_asr_text(
                r["text"],
                duration_sec=float(r.get("duration_sec") or 0.0),
                raw_rms=1.0,
            )
            if not cleaned:
                drop_ids.add(tid)
                if r.get("audio_path"):
                    drop_paths.append(r["audio_path"])
                hallucination_count += 1
                continue
            st_dt = self._parse_dt_safe(r["start_time"])
            en_dt = self._parse_dt_safe(r["end_time"])
            if st_dt is None:
                continue
            st_ts = st_dt.timestamp()
            en_ts = en_dt.timestamp() if en_dt else (st_ts + max(0.5, float(r.get("duration_sec") or 0.5)))
            surviving.append(
                (tid, int(r["channel_id"]), st_ts, en_ts, float(r.get("audio_rms") or 0.0), r.get("audio_path") or "")
            )

        # Suppress weaker overlapping open-office echoes against strongest overlapping channel
        for i in range(len(surviving)):
            tid_a, ch_a, sa, ea, rms_a, ap_a = surviving[i]
            if tid_a in drop_ids or ch_a not in self.OPEN_OFFICE_CHANNELS:
                continue
            for j in range(len(surviving)):
                if i == j:
                    continue
                tid_b, ch_b, sb, eb, rms_b, _ = surviving[j]
                if ch_b == ch_a or ch_b not in self.OPEN_OFFICE_CHANNELS or tid_b in drop_ids:
                    continue
                if sb > ea + 1.0 or sa > eb + 1.0:
                    continue
                min_d = max(0.5, min(max(0.5, ea - sa), max(0.5, eb - sb)))
                ov = min(ea, eb) - max(sa, sb)
                if (ov / min_d) >= 0.45 and rms_a < rms_b * 0.90:
                    drop_ids.add(tid_a)
                    if ap_a:
                        drop_paths.append(ap_a)
                    echo_count += 1
                    break

        if drop_ids:
            with self._lock:
                self._conn.executemany(
                    "DELETE FROM transcripts WHERE id = ?", [(tid,) for tid in drop_ids]
                )
                self._conn.commit()

        return {
            "deleted_count": len(drop_ids),
            "hallucination_count": hallucination_count,
            "echo_count": echo_count,
            "deleted_paths": drop_paths,
        }

    def insert_summary(
        self,
        *,
        date_str: str,
        scope: str,
        summary_markdown: str,
        topics: dict[str, Any],
        transcript_count: int,
        model_name: str,
    ) -> dict[str, Any]:
        now = self._now_iso()
        topics_json = json.dumps(topics, ensure_ascii=False)
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO summaries
                    (date_str, scope, summary_markdown, topics_json,
                     transcript_count, model_name, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    date_str,
                    scope,
                    summary_markdown,
                    topics_json,
                    transcript_count,
                    model_name,
                    now,
                ),
            )
            self._conn.commit()
            row_id = int(cur.lastrowid)
        return {
            "id": row_id,
            "date_str": date_str,
            "scope": scope,
            "summary_markdown": summary_markdown,
            "topics": topics,
            "transcript_count": transcript_count,
            "model_name": model_name,
            "created_at": now,
        }

    def list_summaries(self, date_str: str, scope: str | None = None, limit: int = 20) -> list[dict[str, Any]]:
        sql = (
            "SELECT id, date_str, scope, summary_markdown, topics_json, "
            "transcript_count, model_name, created_at "
            "FROM summaries WHERE date_str = ?"
        )
        params: list[Any] = [date_str]
        if scope:
            sql += " AND scope = ?"
            params.append(scope)
        sql += " ORDER BY created_at DESC, id DESC LIMIT ?"
        params.append(limit)
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            out.append(
                {
                    "id": r["id"],
                    "date_str": r["date_str"],
                    "scope": r["scope"],
                    "summary_markdown": r["summary_markdown"],
                    "topics": json.loads(r["topics_json"]),
                    "transcript_count": r["transcript_count"],
                    "model_name": r["model_name"],
                    "created_at": r["created_at"],
                }
            )
        return out

    def get_latest_summary(self, date_str: str, scope: str = "all") -> dict[str, Any] | None:
        items = self.list_summaries(date_str, scope=scope, limit=1)
        return items[0] if items else None

    def create_backfill_job(self, job_id: str, date_str: str, channels: list[int]) -> dict[str, Any]:
        now = self._now_iso()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO backfill_jobs
                    (id, date_str, channels_json, status, progress_text,
                     segments_total, segments_done, transcripts_added, error, started_at, finished_at)
                VALUES (?, ?, ?, 'queued', '任务已排队', 0, 0, 0, '', ?, '')
                """,
                (job_id, date_str, json.dumps(channels), now),
            )
            self._conn.commit()
        return self.get_backfill_job(job_id)  # type: ignore[return-value]

    def update_backfill_job(self, job_id: str, **fields: Any) -> dict[str, Any] | None:
        allowed = {
            "status",
            "progress_text",
            "segments_total",
            "segments_done",
            "transcripts_added",
            "error",
            "finished_at",
        }
        updates = {k: v for k, v in fields.items() if k in allowed}
        if not updates:
            return self.get_backfill_job(job_id)
        clause = ", ".join(f"{k} = ?" for k in updates)
        params = list(updates.values()) + [job_id]
        with self._lock:
            self._conn.execute(f"UPDATE backfill_jobs SET {clause} WHERE id = ?", params)
            self._conn.commit()
        return self.get_backfill_job(job_id)

    def get_backfill_job(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            r = self._conn.execute(
                "SELECT * FROM backfill_jobs WHERE id = ?",
                (job_id,),
            ).fetchone()
        if not r:
            return None
        return {
            "id": r["id"],
            "date_str": r["date_str"],
            "channels": json.loads(r["channels_json"]),
            "status": r["status"],
            "progress_text": r["progress_text"],
            "segments_total": r["segments_total"],
            "segments_done": r["segments_done"],
            "transcripts_added": r["transcripts_added"],
            "error": r["error"],
            "started_at": r["started_at"],
            "finished_at": r["finished_at"],
        }

    def list_backfill_jobs(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM backfill_jobs ORDER BY started_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [
            {
                "id": r["id"],
                "date_str": r["date_str"],
                "channels": json.loads(r["channels_json"]),
                "status": r["status"],
                "progress_text": r["progress_text"],
                "segments_total": r["segments_total"],
                "segments_done": r["segments_done"],
                "transcripts_added": r["transcripts_added"],
                "error": r["error"],
                "started_at": r["started_at"],
                "finished_at": r["finished_at"],
            }
            for r in rows
        ]

    @staticmethod
    def _enrich_recording(row: dict[str, Any]) -> dict[str, Any]:
        rid = row["id"]
        row["stream_url"] = f"/api/recordings/file/{rid}"
        row["download_url"] = f"/api/recordings/file/{rid}?download=1"
        return row

    def insert_audio_recording(
        self,
        *,
        channel_id: int,
        channel_name: str,
        date_str: str,
        start_time: str,
        end_time: str,
        duration_sec: float,
        file_path: str,
        size_bytes: int,
        source: str = "live",
    ) -> dict[str, Any]:
        now = self._now_iso()
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT OR REPLACE INTO audio_recordings
                    (channel_id, channel_name, date_str, start_time, end_time,
                     duration_sec, file_path, size_bytes, source, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    channel_id,
                    channel_name,
                    date_str,
                    start_time,
                    end_time,
                    round(duration_sec, 2),
                    file_path,
                    size_bytes,
                    source,
                    now,
                ),
            )
            self._conn.commit()
            row_id = int(cur.lastrowid)
        return self._enrich_recording(
            {
                "id": row_id,
                "channel_id": channel_id,
                "channel_name": channel_name,
                "date_str": date_str,
                "start_time": start_time,
                "end_time": end_time,
                "duration_sec": round(duration_sec, 2),
                "file_path": file_path,
                "size_bytes": size_bytes,
                "source": source,
                "created_at": now,
            }
        )

    def list_audio_recordings(
        self,
        date_str: str,
        *,
        channel_id: int | None = None,
        only_with_speech: bool = False,
        limit: int = 200,
    ) -> list[dict[str, Any]]:
        sql = (
            "SELECT id, channel_id, channel_name, date_str, start_time, end_time, "
            "duration_sec, file_path, size_bytes, source, created_at "
            "FROM audio_recordings WHERE date_str = ?"
        )
        params: list[Any] = [date_str]
        if channel_id is not None:
            sql += " AND channel_id = ?"
            params.append(channel_id)
        fetch_limit = 4000 if only_with_speech else limit
        sql += " ORDER BY start_time DESC, id DESC LIMIT ?"
        params.append(fetch_limit)

        tx_sql = "SELECT channel_id, start_time, text FROM transcripts WHERE date_str = ?"
        tx_params: list[Any] = [date_str]
        if channel_id is not None:
            tx_sql += " AND channel_id = ?"
            tx_params.append(channel_id)
        tx_sql += " ORDER BY start_time ASC"

        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
            tx_rows = self._conn.execute(tx_sql, tx_params).fetchall()

        tx_by_ch: dict[int, list[tuple[str, str]]] = {}
        for tr in tx_rows:
            tx_by_ch.setdefault(int(tr["channel_id"]), []).append((tr["start_time"], tr["text"]))

        out: list[dict[str, Any]] = []
        for r in rows:
            rec = self._enrich_recording(dict(r))
            ch_txs = tx_by_ch.get(int(rec["channel_id"]), [])
            cnt = 0
            preview = ""
            rs_dt = self._parse_dt_safe(rec["start_time"])
            re_dt = self._parse_dt_safe(rec["end_time"])
            lo = (rs_dt - timedelta(seconds=3)).isoformat(timespec="seconds") if rs_dt else rec["start_time"]
            hi = (re_dt + timedelta(seconds=3)).isoformat(timespec="seconds") if re_dt else rec["end_time"]
            for t_start, t_txt in ch_txs:
                if lo <= t_start <= hi:
                    cnt += 1
                    if not preview:
                        preview = t_txt
            rec["transcript_count"] = cnt
            rec["preview_text"] = preview[:120]
            if only_with_speech and cnt == 0:
                continue
            out.append(rec)
            if len(out) >= limit:
                break
        return out

    def get_audio_recording(self, recording_id: int) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT id, channel_id, channel_name, date_str, start_time, end_time, "
                "duration_sec, file_path, size_bytes, source, created_at "
                "FROM audio_recordings WHERE id = ?",
                (recording_id,),
            ).fetchone()
        return self._enrich_recording(dict(row)) if row else None

    def count_audio_recordings(self, date_str: str) -> int:
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*) AS cnt FROM audio_recordings WHERE date_str = ?",
                (date_str,),
            ).fetchone()
        return int(row["cnt"]) if row else 0

    def prune_old_records(self, retention_days: int, recordings_root: Path | None = None) -> None:
        cutoff_date = (datetime.now(self.tz) - timedelta(days=retention_days)).strftime("%Y-%m-%d")
        with self._lock:
            self._conn.execute("DELETE FROM occupancy_samples WHERE date_str < ?", (cutoff_date,))
            self._conn.execute("DELETE FROM transcripts WHERE date_str < ?", (cutoff_date,))
            self._conn.execute("DELETE FROM summaries WHERE date_str < ?", (cutoff_date,))
            self._conn.execute("DELETE FROM backfill_jobs WHERE date_str < ?", (cutoff_date,))
            self._conn.execute("DELETE FROM audio_recordings WHERE date_str < ?", (cutoff_date,))
            self._conn.execute("DELETE FROM door_events WHERE date_str < ?", (cutoff_date,))
            self._conn.execute("DELETE FROM person_zone_sightings WHERE date_str < ?", (cutoff_date,))
            self._conn.execute("DELETE FROM safety_alerts WHERE date_str < ?", (cutoff_date,))
            self._conn.execute(
                "DELETE FROM person_embeddings WHERE kind = 'body_day' AND date_str != '' AND date_str < ?",
                (cutoff_date,),
            )
            self._conn.commit()
        if recordings_root and recordings_root.exists():
            for child in recordings_root.iterdir():
                if child.is_dir() and len(child.name) == 10 and child.name < cutoff_date:
                    shutil.rmtree(child, ignore_errors=True)
            events_root = recordings_root.parent / "persons" / "events"
            if events_root.exists():
                for child in events_root.iterdir():
                    if child.is_dir() and len(child.name) == 10 and child.name < cutoff_date:
                        shutil.rmtree(child, ignore_errors=True)
            alerts_root = recordings_root.parent / "alerts"
            if alerts_root.exists():
                for child in alerts_root.iterdir():
                    if child.is_dir() and len(child.name) == 10 and child.name < cutoff_date:
                        shutil.rmtree(child, ignore_errors=True)

    # ------------------------------------------------------------------
    # Key-value settings & Door config
    # ------------------------------------------------------------------
    DEFAULT_DOOR_CONFIG: dict[str, Any] = {
        "channel_id": 6,
        "enabled": True,
        "line_x1": 0.44,
        "line_y1": 0.57,
        "line_x2": 0.59,
        "line_y2": 0.35,
        "in_side": "positive",
        "zone_channels": [3, 7, 1, 2, 4, 8],
        "face_threshold": 0.36,
        "reid_threshold": 0.50,
        # Thresholds are only meaningful for one embedding model pair; stored values from another pair are dropped.
        "reid_model": EMBEDDING_MODEL_VERSION,
    }

    def get_kv(self, key: str, default: Any = None) -> Any:
        with self._lock:
            row = self._conn.execute(
                "SELECT value_json FROM kv_settings WHERE key = ?",
                (key,),
            ).fetchone()
        if not row:
            return default
        try:
            return json.loads(row["value_json"])
        except Exception:
            return default

    def set_kv(self, key: str, value: Any) -> Any:
        now = self._now_iso()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO kv_settings (key, value_json, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json, updated_at = excluded.updated_at
                """,
                (key, json.dumps(value, ensure_ascii=False), now),
            )
            self._conn.commit()
        return value

    def get_door_config(self) -> dict[str, Any]:
        stored = self.get_kv("door_config")
        cfg = dict(self.DEFAULT_DOOR_CONFIG)
        if isinstance(stored, dict):
            if stored.get("reid_model") != EMBEDDING_MODEL_VERSION:
                stored = {k: v for k, v in stored.items() if k not in ("face_threshold", "reid_threshold")}
            cfg.update(stored)
            cfg["reid_model"] = EMBEDDING_MODEL_VERSION
        return cfg

    def save_door_config(self, patch: dict[str, Any]) -> dict[str, Any]:
        cfg = self.get_door_config()
        cfg.update(patch)
        cfg["channel_id"] = int(cfg.get("channel_id") or 6)
        cfg["enabled"] = bool(cfg.get("enabled", True))
        for k in ("line_x1", "line_y1", "line_x2", "line_y2"):
            cfg[k] = round(max(0.02, min(0.98, float(cfg.get(k, self.DEFAULT_DOOR_CONFIG[k])))), 4)
        cfg["in_side"] = "negative" if cfg.get("in_side") == "negative" else "positive"
        cfg["face_threshold"] = round(max(0.20, min(0.85, float(cfg.get("face_threshold", 0.36)))), 3)
        cfg["reid_threshold"] = round(max(0.30, min(0.90, float(cfg.get("reid_threshold", 0.50)))), 3)
        cfg["reid_model"] = EMBEDDING_MODEL_VERSION
        raw_zones = cfg.get("zone_channels") or []
        cfg["zone_channels"] = [int(c) for c in raw_zones if str(c).isdigit()]
        self.set_kv("door_config", cfg)
        return cfg

    # ------------------------------------------------------------------
    # Safety monitor config & alerts
    # ------------------------------------------------------------------
    DEFAULT_SAFETY_CONFIG: dict[str, Any] = {
        "enabled": True,
        "channels": [1, 2, 3, 4, 5, 6, 7, 8],
        "detector_version": DETECTOR_VERSION,
        "fire_enabled": True,
        "fire_conf": 0.35,
        "smoke_conf": 0.50,
        "fire_confirm_frames": 3,
        "fall_enabled": True,
        "fall_conf": 0.45,
        "fall_confirm_sec": 3.5,
        "trophy_enabled": True,
        "trophy_channel_id": 2,
        "trophy_sensitivity": 0.55,
        "desk_drop_enabled": True,
        "desk_drop_sensitivity": 0.50,
        "cooldown_sec": 60,
        "bark_enabled": True,
        "bark_server_url": "",
        "bark_device_key": "",
        "bark_group": "",
        "bark_ttl": 600,
        "bark_critical_for_fire_fall": True,
        "webhook_enabled": False,
        "webhook_url": "",
        "webhook_secret": "",
        "public_base_url": "",
        "channel_zones": {
            "1": {"fire_ignore_zones": [], "watch_zones": []},
            "2": {
                "fire_ignore_zones": [
                    [[0.25, 0.64], [0.76, 0.64], [0.76, 1.00], [0.25, 1.00]],
                    [[0.41, 0.14], [0.81, 0.14], [0.81, 0.55], [0.41, 0.55]],
                ],
                "watch_zones": [
                    {
                        "name": "D2 奖牌奖杯展示架",
                        "kind": "trophy",
                        "points": [[0.86, 0.21], [0.99, 0.27], [0.96, 0.80], [0.80, 0.67]],
                    }
                ],
            },
            "3": {
                "fire_ignore_zones": [],
                "watch_zones": [
                    {
                        "name": "工位长桌",
                        "kind": "desk",
                        "points": [[0.06, 0.36], [0.14, 0.28], [0.51, 0.64], [0.43, 0.89], [0.06, 0.47]],
                    }
                ],
            },
            "4": {
                "fire_ignore_zones": [
                    [[0.30, 0.24], [0.36, 0.24], [0.36, 0.54], [0.30, 0.54]],
                ],
                "watch_zones": [
                    {
                        "name": "餐厅圆桌",
                        "kind": "desk",
                        "points": [[0.40, 0.44], [0.55, 0.44], [0.61, 0.54], [0.55, 0.64], [0.42, 0.62], [0.39, 0.51]],
                    }
                ],
            },
            "5": {
                "fire_ignore_zones": [
                    [[0.58, 0.54], [0.67, 0.54], [0.67, 0.69], [0.58, 0.69]],
                    [[0.46, 0.30], [0.54, 0.30], [0.54, 0.40], [0.46, 0.40]],
                ],
                "watch_zones": [
                    {
                        "name": "配餐间桌面",
                        "kind": "desk",
                        "points": [[0.12, 0.70], [0.24, 0.70], [0.22, 0.98], [0.06, 0.98]],
                    }
                ],
            },
            "6": {
                "fire_ignore_zones": [],
                "watch_zones": [
                    {
                        "name": "前台台面",
                        "kind": "desk",
                        # Notched around the 3D printer, whose moving head looks like a falling object
                        "points": [
                            [0.73, 0.29],
                            [0.80, 0.29],
                            [0.74, 0.98],
                            [0.59, 0.98],
                            [0.614, 0.80],
                            [0.715, 0.80],
                            [0.715, 0.56],
                            [0.652, 0.56],
                        ],
                    }
                ],
            },
            "7": {
                "fire_ignore_zones": [],
                "watch_zones": [
                    {
                        "name": "开放区工位桌",
                        "kind": "desk",
                        "points": [[0.44, 0.72], [0.87, 0.41], [0.93, 0.49], [0.62, 0.94], [0.52, 0.94]],
                    }
                ],
            },
            "8": {
                "fire_ignore_zones": [
                    [[0.00, 0.60], [0.35, 0.60], [0.35, 1.00], [0.00, 1.00]],
                    [[0.00, 0.14], [0.26, 0.14], [0.26, 0.49], [0.00, 0.49]],
                ],
                "watch_zones": [],
            },
        },
    }

    @staticmethod
    def _clean_polygon(poly: Any) -> list[list[float]] | None:
        if not isinstance(poly, (list, tuple)) or len(poly) < 3:
            return None
        pts: list[list[float]] = []
        for p in poly[:32]:
            if not isinstance(p, (list, tuple)) or len(p) < 2:
                return None
            try:
                x = float(p[0])
                y = float(p[1])
            except (TypeError, ValueError):
                return None
            if not (x == x and y == y):  # NaN guard
                return None
            pts.append([round(max(0.0, min(1.0, x)), 4), round(max(0.0, min(1.0, y)), 4)])
        return pts if len(pts) >= 3 else None

    @classmethod
    def _normalize_channel_zones(cls, raw: Any) -> dict[str, dict[str, Any]]:
        out = copy.deepcopy(cls.DEFAULT_SAFETY_CONFIG["channel_zones"])
        if not isinstance(raw, dict):
            return out
        for ch_key, entry in raw.items():
            if not str(ch_key).isdigit():
                continue
            key = str(int(ch_key))
            if not isinstance(entry, dict):
                continue
            fire_ignores: list[list[list[float]]] = []
            for poly in (entry.get("fire_ignore_zones") or [])[:20]:
                cleaned = cls._clean_polygon(poly)
                if cleaned:
                    fire_ignores.append(cleaned)
            watch_zones: list[dict[str, Any]] = []
            for z in (entry.get("watch_zones") or [])[:20]:
                if not isinstance(z, dict):
                    continue
                pts = cls._clean_polygon(z.get("points"))
                if not pts:
                    continue
                kind = "trophy" if z.get("kind") == "trophy" else "desk"
                name = str(z.get("name") or ("奖杯/展架区" if kind == "trophy" else "桌面守护区")).strip()[:40]
                watch_zones.append({"name": name, "kind": kind, "points": pts})
            out[key] = {"fire_ignore_zones": fire_ignores, "watch_zones": watch_zones}
        return out

    def get_safety_config(self) -> dict[str, Any]:
        cfg = copy.deepcopy(self.DEFAULT_SAFETY_CONFIG)
        stored = self.get_kv("safety_config")
        if isinstance(stored, dict):
            zones_stored = stored.get("channel_zones")
            # Thresholds tuned for older detectors mean something else now, so they fall back to defaults
            skip = {"channel_zones", "detector_version"}
            if stored.get("detector_version") != DETECTOR_VERSION:
                skip |= {
                    "fire_conf",
                    "smoke_conf",
                    "fire_confirm_frames",
                    "trophy_sensitivity",
                    "desk_drop_sensitivity",
                }
            for k, v in stored.items():
                if k in skip:
                    continue
                if k in cfg:
                    cfg[k] = v
            if isinstance(zones_stored, dict):
                merged = copy.deepcopy(cfg["channel_zones"])
                merged.update(zones_stored)
                cfg["channel_zones"] = self._normalize_channel_zones(merged)
        return cfg

    def save_safety_config(self, patch: dict[str, Any]) -> dict[str, Any]:
        cfg = self.get_safety_config()
        for k, v in patch.items():
            if k == "channel_zones" and isinstance(v, dict):
                merged = copy.deepcopy(cfg["channel_zones"])
                merged.update(v)
                cfg["channel_zones"] = self._normalize_channel_zones(merged)
            elif k in cfg:
                cfg[k] = v

        cfg["enabled"] = bool(cfg.get("enabled", True))
        raw_chs = cfg.get("channels") or []
        chs = sorted({int(c) for c in raw_chs if str(c).isdigit() and 1 <= int(c) <= 64})
        cfg["channels"] = chs
        cfg["fire_enabled"] = bool(cfg.get("fire_enabled", True))
        cfg["fire_conf"] = round(max(0.15, min(0.95, float(cfg.get("fire_conf", 0.35)))), 2)
        cfg["smoke_conf"] = round(max(0.15, min(0.95, float(cfg.get("smoke_conf", 0.50)))), 2)
        cfg["fire_confirm_frames"] = max(1, min(15, int(cfg.get("fire_confirm_frames", 3))))
        cfg["fall_enabled"] = bool(cfg.get("fall_enabled", True))
        cfg["fall_conf"] = round(max(0.15, min(0.95, float(cfg.get("fall_conf", 0.45)))), 2)
        cfg["fall_confirm_sec"] = round(max(0.5, min(20.0, float(cfg.get("fall_confirm_sec", 3.5)))), 1)
        cfg["trophy_enabled"] = bool(cfg.get("trophy_enabled", True))
        cfg["trophy_channel_id"] = max(1, min(64, int(cfg.get("trophy_channel_id", 2))))
        cfg["trophy_sensitivity"] = round(max(0.1, min(0.95, float(cfg.get("trophy_sensitivity", 0.55)))), 2)
        cfg["desk_drop_enabled"] = bool(cfg.get("desk_drop_enabled", True))
        cfg["desk_drop_sensitivity"] = round(max(0.1, min(0.95, float(cfg.get("desk_drop_sensitivity", 0.50)))), 2)
        cfg["cooldown_sec"] = max(5, min(3600, int(cfg.get("cooldown_sec", 60))))
        cfg["bark_enabled"] = bool(cfg.get("bark_enabled", True))
        cfg["bark_server_url"] = str(cfg.get("bark_server_url") or "").strip()
        cfg["bark_device_key"] = str(cfg.get("bark_device_key") or "").strip()
        cfg["bark_group"] = str(cfg.get("bark_group") or "").strip()[:40]
        cfg["bark_ttl"] = max(60, min(86400, int(cfg.get("bark_ttl", 600))))
        cfg["bark_critical_for_fire_fall"] = bool(cfg.get("bark_critical_for_fire_fall", True))
        cfg["webhook_enabled"] = bool(cfg.get("webhook_enabled", False))
        cfg["webhook_url"] = str(cfg.get("webhook_url") or "").strip()
        cfg["webhook_secret"] = str(cfg.get("webhook_secret") or "").strip()
        cfg["public_base_url"] = str(cfg.get("public_base_url") or "").strip().rstrip("/")
        cfg["channel_zones"] = self._normalize_channel_zones(cfg.get("channel_zones"))
        self.set_kv("safety_config", cfg)
        return cfg

    @staticmethod
    def _enrich_safety_alert(row: dict[str, Any]) -> dict[str, Any]:
        out = dict(row)
        try:
            out["bbox"] = json.loads(out.pop("bbox_json", "[]") or "[]")
        except Exception:
            out["bbox"] = []
        try:
            out["meta"] = json.loads(out.pop("meta_json", "{}") or "{}")
        except Exception:
            out["meta"] = {}
        snap = out.get("snapshot_path") or ""
        out["snapshot_url"] = f"/api/safety/alerts/{out['id']}/image.jpg" if snap else ""
        return out

    def insert_safety_alert(
        self,
        *,
        date_str: str,
        event_time: str,
        channel_id: int,
        channel_name: str,
        alert_type: str,
        severity: str,
        title: str,
        summary: str = "",
        confidence: float = 0.0,
        zone_name: str = "",
        bbox: list[Any] | None = None,
        meta: dict[str, Any] | None = None,
        snapshot_path: str = "",
        status: str = "open",
        push_status: str = "pending",
        push_detail: str = "",
    ) -> dict[str, Any]:
        now = self._now_iso()
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO safety_alerts
                    (date_str, event_time, channel_id, channel_name, alert_type, severity,
                     title, summary, confidence, zone_name, bbox_json, meta_json,
                     snapshot_path, status, push_status, push_detail, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    date_str,
                    event_time,
                    int(channel_id),
                    channel_name,
                    alert_type,
                    severity,
                    title,
                    summary,
                    round(float(confidence), 3),
                    zone_name,
                    json.dumps(bbox or [], ensure_ascii=False),
                    json.dumps(meta or {}, ensure_ascii=False),
                    snapshot_path,
                    status,
                    push_status,
                    push_detail,
                    now,
                ),
            )
            self._conn.commit()
            aid = int(cur.lastrowid)
            row = self._conn.execute("SELECT * FROM safety_alerts WHERE id = ?", (aid,)).fetchone()
        return self._enrich_safety_alert(dict(row))

    def get_safety_alert(self, alert_id: int) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM safety_alerts WHERE id = ?", (alert_id,)).fetchone()
        return self._enrich_safety_alert(dict(row)) if row else None

    def update_safety_alert_push(
        self, alert_id: int, push_status: str, push_detail: str
    ) -> dict[str, Any] | None:
        with self._lock:
            cur = self._conn.execute(
                "UPDATE safety_alerts SET push_status = ?, push_detail = ? WHERE id = ?",
                (push_status, push_detail[:500], alert_id),
            )
            if cur.rowcount == 0:
                return None
            self._conn.commit()
            row = self._conn.execute("SELECT * FROM safety_alerts WHERE id = ?", (alert_id,)).fetchone()
        return self._enrich_safety_alert(dict(row)) if row else None

    def update_safety_alert_status(self, alert_id: int, status: str) -> dict[str, Any] | None:
        if status not in ("open", "acknowledged", "false_positive"):
            raise ValueError("status must be open, acknowledged, or false_positive")
        with self._lock:
            cur = self._conn.execute(
                "UPDATE safety_alerts SET status = ? WHERE id = ?",
                (status, alert_id),
            )
            if cur.rowcount == 0:
                return None
            self._conn.commit()
            row = self._conn.execute("SELECT * FROM safety_alerts WHERE id = ?", (alert_id,)).fetchone()
        return self._enrich_safety_alert(dict(row)) if row else None

    def delete_safety_alert(self, alert_id: int) -> str | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT snapshot_path FROM safety_alerts WHERE id = ?", (alert_id,)
            ).fetchone()
            if not row:
                return None
            snap = row["snapshot_path"] or ""
            self._conn.execute("DELETE FROM safety_alerts WHERE id = ?", (alert_id,))
            self._conn.commit()
        return snap

    def list_safety_alerts(
        self,
        *,
        date_str: str | None = None,
        channel_id: int | None = None,
        alert_type: str | None = None,
        status: str | None = None,
        limit: int = 200,
    ) -> list[dict[str, Any]]:
        sql = "SELECT * FROM safety_alerts WHERE 1=1"
        params: list[Any] = []
        if date_str:
            sql += " AND date_str = ?"
            params.append(date_str)
        if channel_id is not None:
            sql += " AND channel_id = ?"
            params.append(int(channel_id))
        if alert_type:
            sql += " AND alert_type = ?"
            params.append(alert_type)
        if status:
            sql += " AND status = ?"
            params.append(status)
        sql += " ORDER BY event_time DESC, id DESC LIMIT ?"
        params.append(limit)
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        return [self._enrich_safety_alert(dict(r)) for r in rows]

    def count_safety_alerts(self, date_str: str, *, only_open: bool = False) -> int:
        sql = "SELECT COUNT(*) AS cnt FROM safety_alerts WHERE date_str = ?"
        params: list[Any] = [date_str]
        if only_open:
            sql += " AND status = 'open'"
        with self._lock:
            row = self._conn.execute(sql, params).fetchone()
        return int(row["cnt"]) if row else 0

    # ------------------------------------------------------------------
    # Persons, Embeddings, Door Events, and Zone Sightings
    # ------------------------------------------------------------------
    @staticmethod
    def _person_image_url(rel_path: str) -> str:
        return f"/api/people/images/{rel_path}" if rel_path else ""

    def _enrich_person(self, r: dict[str, Any]) -> dict[str, Any]:
        out = dict(r)
        out["is_known"] = bool(out.get("is_known"))
        out["avatar_url"] = self._person_image_url(out.get("avatar_path") or "")
        return out

    def _enrich_door_event(self, r: dict[str, Any]) -> dict[str, Any]:
        out = dict(r)
        out["snapshot_url"] = self._person_image_url(out.get("snapshot_path") or "")
        out["face_url"] = self._person_image_url(out.get("face_path") or "")
        return out

    def create_person(
        self,
        name: str,
        *,
        role: str = "同事",
        is_known: bool = True,
        avatar_path: str = "",
        status: str = "out",
    ) -> dict[str, Any]:
        now = self._now_iso()
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO persons
                    (name, role, is_known, avatar_path, status, last_direction,
                     last_event_at, last_zone_channel_id, last_zone_name, last_seen_at,
                     created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, '', '', NULL, '', '', ?, ?)
                """,
                (name.strip(), role.strip() or "同事", int(is_known), avatar_path, status, now, now),
            )
            self._conn.commit()
            pid = int(cur.lastrowid)
        return self.get_person(pid)  # type: ignore[return-value]

    def get_next_unknown_name(self) -> str:
        with self._lock:
            rows = self._conn.execute("SELECT name FROM persons WHERE name LIKE '未命名人物 #%'").fetchall()
        max_n = 0
        for r in rows:
            tail = r["name"].split("#")[-1].strip()
            if tail.isdigit():
                max_n = max(max_n, int(tail))
        return f"未命名人物 #{max_n + 1}"

    def get_person(self, person_id: int) -> dict[str, Any] | None:
        with self._lock:
            r = self._conn.execute("SELECT * FROM persons WHERE id = ?", (person_id,)).fetchone()
        return self._enrich_person(dict(r)) if r else None

    def list_persons(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM persons ORDER BY (status = 'in') DESC, is_known DESC, last_seen_at DESC, id ASC"
            ).fetchall()
            counts = {
                row["person_id"]: {"face": row["face_cnt"], "body": row["body_cnt"]}
                for row in self._conn.execute(
                    """
                    SELECT person_id,
                           SUM(CASE WHEN kind = 'face' THEN 1 ELSE 0 END) AS face_cnt,
                           SUM(CASE WHEN kind = 'body_day' THEN 1 ELSE 0 END) AS body_cnt
                    FROM person_embeddings GROUP BY person_id
                    """
                ).fetchall()
            }
        res = []
        for r in rows:
            p = self._enrich_person(dict(r))
            c = counts.get(p["id"], {"face": 0, "body": 0})
            p["face_count"] = int(c["face"] or 0)
            p["body_count"] = int(c["body"] or 0)
            res.append(p)
        return res

    def update_person(
        self,
        person_id: int,
        *,
        name: str | None = None,
        role: str | None = None,
        is_known: bool | None = None,
        avatar_path: str | None = None,
        status: str | None = None,
    ) -> dict[str, Any] | None:
        curr = self.get_person(person_id)
        if not curr:
            return None
        new_name = name.strip() if name is not None and name.strip() else curr["name"]
        new_role = role.strip() if role is not None and role.strip() else curr["role"]
        new_known = int(is_known) if is_known is not None else int(curr["is_known"])
        new_avatar = avatar_path if avatar_path is not None else curr["avatar_path"]
        new_status = status if status in ("in", "out") else curr["status"]
        now = self._now_iso()
        with self._lock:
            self._conn.execute(
                """
                UPDATE persons
                SET name = ?, role = ?, is_known = ?, avatar_path = ?, status = ?, updated_at = ?
                WHERE id = ?
                """,
                (new_name, new_role, new_known, new_avatar, new_status, now, person_id),
            )
            if new_name != curr["name"]:
                self._conn.execute(
                    "UPDATE door_events SET person_name = ? WHERE person_id = ?",
                    (new_name, person_id),
                )
                self._conn.execute(
                    "UPDATE person_zone_sightings SET person_name = ? WHERE person_id = ?",
                    (new_name, person_id),
                )
            self._conn.commit()
        return self.get_person(person_id)

    def set_person_presence_manual(self, person_id: int, status: str) -> dict[str, Any] | None:
        curr = self.get_person(person_id)
        if not curr:
            return None
        now = self._now_iso()
        norm_status = "in" if status == "in" else "out"
        with self._lock:
            self._conn.execute(
                """
                UPDATE persons
                SET status = ?, last_direction = ?, last_event_at = ?, last_seen_at = ?, updated_at = ?
                WHERE id = ?
                """,
                (norm_status, norm_status, now, now, now, person_id),
            )
            self._conn.commit()
        return self.get_person(person_id)

    def reset_stale_presence(self, today_str: str) -> int:
        now = self._now_iso()
        with self._lock:
            cur = self._conn.execute(
                """
                UPDATE persons
                SET status = 'out', updated_at = ?
                WHERE status = 'in' AND (last_event_at = '' OR substr(last_event_at, 1, 10) < ?)
                """,
                (now, today_str),
            )
            self._conn.commit()
            return int(cur.rowcount or 0)

    def add_person_embedding(
        self,
        *,
        person_id: int,
        kind: str,
        vector_bytes: bytes,
        model: str,
        date_str: str = "",
        quality: float = 0.0,
        image_path: str = "",
        source: str = "door",
        max_keep: int = 8,
    ) -> int:
        now = self._now_iso()
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO person_embeddings
                    (person_id, kind, date_str, vector_blob, quality, image_path, source, model, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (person_id, kind, date_str, vector_bytes, round(float(quality), 4), image_path, source, model, now),
            )
            row_id = int(cur.lastrowid)
            if kind == "face":
                rows = self._conn.execute(
                    "SELECT id FROM person_embeddings WHERE person_id = ? AND kind = 'face' AND model = ? "
                    "ORDER BY quality DESC, id DESC",
                    (person_id, model),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT id FROM person_embeddings WHERE person_id = ? AND kind = 'body_day' AND date_str = ? "
                    "AND model = ? ORDER BY quality DESC, id DESC",
                    (person_id, date_str, model),
                ).fetchall()
            if len(rows) > max_keep:
                drop_ids = [r["id"] for r in rows[max_keep:]]
                self._conn.executemany("DELETE FROM person_embeddings WHERE id = ?", [(i,) for i in drop_ids])
            self._conn.commit()
        return row_id

    def list_embeddings_by_kind(self, kind: str, *, model: str, date_str: str = "") -> list[dict[str, Any]]:
        sql = (
            "SELECT e.id, e.person_id, p.name AS person_name, p.status AS person_status, "
            "p.is_known AS is_known, e.vector_blob, e.quality, e.date_str "
            "FROM person_embeddings e JOIN persons p ON p.id = e.person_id "
            "WHERE e.kind = ? AND e.model = ?"
        )
        params: list[Any] = [kind, model]
        if date_str:
            sql += " AND e.date_str = ?"
            params.append(date_str)
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        return [dict(r) for r in rows]

    def list_embeddings_with_other_model(self, kind: str, model: str) -> list[dict[str, Any]]:
        """Rows of `kind` not produced by `model`; callers re-embed them from `image_path` or delete them."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, person_id, date_str, quality, image_path, source FROM person_embeddings "
                "WHERE kind = ? AND model != ? ORDER BY id ASC",
                (kind, model),
            ).fetchall()
        return [dict(r) for r in rows]

    def replace_embedding_vector(self, embedding_id: int, vector_bytes: bytes, model: str) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE person_embeddings SET vector_blob = ?, model = ? WHERE id = ?",
                (vector_bytes, model, embedding_id),
            )
            self._conn.commit()

    def delete_embedding(self, embedding_id: int) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM person_embeddings WHERE id = ?", (embedding_id,))
            self._conn.commit()

    def merge_persons(self, source_id: int, target_id: int) -> dict[str, Any] | None:
        if source_id == target_id:
            return self.get_person(target_id)
        src = self.get_person(source_id)
        dst = self.get_person(target_id)
        if not src or not dst:
            return None
        now = self._now_iso()
        with self._lock:
            self._conn.execute(
                "UPDATE person_embeddings SET person_id = ? WHERE person_id = ?",
                (target_id, source_id),
            )
            self._conn.execute(
                "UPDATE door_events SET person_id = ?, person_name = ? WHERE person_id = ?",
                (target_id, dst["name"], source_id),
            )
            self._conn.execute(
                "UPDATE person_zone_sightings SET person_id = ?, person_name = ? WHERE person_id = ?",
                (target_id, dst["name"], source_id),
            )
            latest_ev = self._conn.execute(
                "SELECT direction, event_time FROM door_events WHERE person_id = ? "
                "ORDER BY event_time DESC, id DESC LIMIT 1",
                (target_id,),
            ).fetchone()
            latest_zone = self._conn.execute(
                "SELECT channel_id, zone, seen_at FROM person_zone_sightings WHERE person_id = ? "
                "ORDER BY seen_at DESC, id DESC LIMIT 1",
                (target_id,),
            ).fetchone()
            new_avatar = dst["avatar_path"] or src["avatar_path"]
            new_status = latest_ev["direction"] if latest_ev else dst["status"]
            new_dir = latest_ev["direction"] if latest_ev else dst["last_direction"]
            new_ev_at = latest_ev["event_time"] if latest_ev else dst["last_event_at"]
            new_z_ch = latest_zone["channel_id"] if latest_zone else dst["last_zone_channel_id"]
            new_z_name = latest_zone["zone"] if latest_zone else dst["last_zone_name"]
            new_seen = max(new_ev_at or "", latest_zone["seen_at"] if latest_zone else "", dst["last_seen_at"] or "")
            self._conn.execute(
                """
                UPDATE persons
                SET avatar_path = ?, status = ?, last_direction = ?, last_event_at = ?,
                    last_zone_channel_id = ?, last_zone_name = ?, last_seen_at = ?, updated_at = ?
                WHERE id = ?
                """,
                (new_avatar, new_status, new_dir, new_ev_at, new_z_ch, new_z_name, new_seen, now, target_id),
            )
            self._conn.execute("DELETE FROM persons WHERE id = ?", (source_id,))
            self._conn.commit()
        return self.get_person(target_id)

    def delete_person(self, person_id: int) -> list[str]:
        rel_paths: list[str] = []
        with self._lock:
            p = self._conn.execute("SELECT avatar_path FROM persons WHERE id = ?", (person_id,)).fetchone()
            if p and p["avatar_path"]:
                rel_paths.append(p["avatar_path"])
            for r in self._conn.execute(
                "SELECT image_path FROM person_embeddings WHERE person_id = ?", (person_id,)
            ).fetchall():
                if r["image_path"]:
                    rel_paths.append(r["image_path"])
            for r in self._conn.execute(
                "SELECT snapshot_path, face_path FROM door_events WHERE person_id = ?", (person_id,)
            ).fetchall():
                if r["snapshot_path"]:
                    rel_paths.append(r["snapshot_path"])
                if r["face_path"]:
                    rel_paths.append(r["face_path"])
            self._conn.execute("DELETE FROM person_embeddings WHERE person_id = ?", (person_id,))
            self._conn.execute("DELETE FROM door_events WHERE person_id = ?", (person_id,))
            self._conn.execute("DELETE FROM person_zone_sightings WHERE person_id = ?", (person_id,))
            self._conn.execute("DELETE FROM persons WHERE id = ?", (person_id,))
            self._conn.commit()
        return rel_paths

    def insert_door_event(
        self,
        *,
        person_id: int,
        person_name: str,
        date_str: str,
        event_time: str,
        channel_id: int,
        direction: str,
        match_method: str,
        match_score: float,
        snapshot_path: str = "",
        face_path: str = "",
        track_id: int = 0,
        update_person_state: bool = True,
    ) -> dict[str, Any]:
        now = self._now_iso()
        with self._lock:
            # Deduplicate identical backfill event within +/- 6s for same person & direction
            existing = self._conn.execute(
                "SELECT id FROM door_events WHERE person_id = ? AND date_str = ? AND direction = ? "
                "AND abs(strftime('%s', event_time) - strftime('%s', ?)) <= 6 LIMIT 1",
                (person_id, date_str, direction, event_time),
            ).fetchone()
            if existing:
                row = self._conn.execute("SELECT * FROM door_events WHERE id = ?", (existing["id"],)).fetchone()
                return self._enrich_door_event(dict(row))

            cur = self._conn.execute(
                """
                INSERT INTO door_events
                    (person_id, person_name, date_str, event_time, channel_id, direction,
                     match_method, match_score, snapshot_path, face_path, track_id, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    person_id,
                    person_name,
                    date_str,
                    event_time,
                    channel_id,
                    direction,
                    match_method,
                    round(float(match_score), 3),
                    snapshot_path,
                    face_path,
                    track_id,
                    now,
                ),
            )
            ev_id = int(cur.lastrowid)
            if update_person_state:
                p_row = self._conn.execute(
                    "SELECT last_event_at, avatar_path FROM persons WHERE id = ?", (person_id,)
                ).fetchone()
                should_update = not p_row or not p_row["last_event_at"] or event_time >= p_row["last_event_at"]
                if should_update:
                    new_avatar = (p_row["avatar_path"] if p_row and p_row["avatar_path"] else "") or face_path or snapshot_path
                    self._conn.execute(
                        """
                        UPDATE persons
                        SET status = ?, last_direction = ?, last_event_at = ?, last_seen_at = ?,
                            avatar_path = ?, updated_at = ?
                        WHERE id = ?
                        """,
                        (direction, direction, event_time, event_time, new_avatar, now, person_id),
                    )
            self._conn.commit()
            row = self._conn.execute("SELECT * FROM door_events WHERE id = ?", (ev_id,)).fetchone()
        return self._enrich_door_event(dict(row))

    def _recompute_person_status_locked(self, person_id: int) -> None:
        """Recompute persons.status / last_direction / last_event_at from remaining door_events."""
        now = self._now_iso()
        latest = self._conn.execute(
            "SELECT direction, event_time FROM door_events WHERE person_id = ? "
            "ORDER BY event_time DESC, id DESC LIMIT 1",
            (person_id,),
        ).fetchone()
        if latest:
            self._conn.execute(
                "UPDATE persons SET status = ?, last_direction = ?, last_event_at = ?, updated_at = ? WHERE id = ?",
                (latest["direction"], latest["direction"], latest["event_time"], now, person_id),
            )
        else:
            self._conn.execute(
                "UPDATE persons SET status = 'out', last_direction = '', last_event_at = '', updated_at = ? WHERE id = ?",
                (now, person_id),
            )

    def update_door_event_direction(self, event_id: int, direction: str) -> dict[str, Any] | None:
        if direction not in ("in", "out"):
            raise ValueError("direction must be 'in' or 'out'")
        with self._lock:
            row = self._conn.execute("SELECT * FROM door_events WHERE id = ?", (event_id,)).fetchone()
            if not row:
                return None
            person_id = int(row["person_id"])
            self._conn.execute(
                "UPDATE door_events SET direction = ? WHERE id = ?",
                (direction, event_id),
            )
            self._recompute_person_status_locked(person_id)
            self._conn.commit()
            updated = self._conn.execute("SELECT * FROM door_events WHERE id = ?", (event_id,)).fetchone()
        return self._enrich_door_event(dict(updated)) if updated else None

    def delete_door_event(self, event_id: int) -> tuple[int, list[str]] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT person_id, snapshot_path, face_path FROM door_events WHERE id = ?",
                (event_id,),
            ).fetchone()
            if not row:
                return None
            person_id = int(row["person_id"])
            rel_paths = [p for p in (row["snapshot_path"], row["face_path"]) if p]
            self._conn.execute("DELETE FROM door_events WHERE id = ?", (event_id,))
            self._recompute_person_status_locked(person_id)
            self._conn.commit()
        return person_id, rel_paths

    def list_door_events(self, date_str: str, limit: int = 200) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM door_events WHERE date_str = ? ORDER BY event_time DESC, id DESC LIMIT ?",
                (date_str, limit),
            ).fetchall()
        return [self._enrich_door_event(dict(r)) for r in rows]

    def record_zone_sighting(
        self,
        *,
        person_id: int,
        person_name: str,
        channel_id: int,
        channel_name: str,
        zone: str,
        date_str: str,
        seen_at: str,
        match_method: str,
        match_score: float,
        bbox: dict[str, Any],
    ) -> int:
        now = self._now_iso()
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO person_zone_sightings
                    (person_id, person_name, channel_id, channel_name, zone, date_str,
                     seen_at, match_method, match_score, bbox_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    person_id,
                    person_name,
                    channel_id,
                    channel_name,
                    zone,
                    date_str,
                    seen_at,
                    match_method,
                    round(float(match_score), 3),
                    json.dumps(bbox, ensure_ascii=False),
                ),
            )
            self._conn.execute(
                """
                UPDATE persons
                SET last_zone_channel_id = ?, last_zone_name = ?, last_seen_at = ?, updated_at = ?
                WHERE id = ?
                """,
                (channel_id, f"D{channel_id} · {zone}", seen_at, now, person_id),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def get_person_daily_overview(self, date_str: str) -> dict[str, Any]:
        today_str = datetime.now(self.tz).strftime("%Y-%m-%d")
        is_today = date_str == today_str
        now_dt = datetime.now(self.tz)
        persons = self.list_persons()
        events = self.list_door_events(date_str, limit=500)

        with self._lock:
            ev_asc = self._conn.execute(
                "SELECT person_id, event_time, direction FROM door_events "
                "WHERE date_str = ? ORDER BY event_time ASC, id ASC",
                (date_str,),
            ).fetchall()
            sightings = self._conn.execute(
                "SELECT person_id, person_name, channel_id, channel_name, zone, seen_at "
                "FROM person_zone_sightings WHERE date_str = ? ORDER BY seen_at DESC, id DESC",
                (date_str,),
            ).fetchall()

        per_person_events: dict[int, list[tuple[str, str]]] = {}
        for r in ev_asc:
            per_person_events.setdefault(int(r["person_id"]), []).append((r["event_time"], r["direction"]))

        latest_sighting_per_person: dict[int, dict[str, Any]] = {}
        zone_presence_map: dict[int, dict[int, dict[str, Any]]] = {}
        cutoff_dt = now_dt - timedelta(minutes=15)
        for s in sightings:
            pid = int(s["person_id"])
            ch_id = int(s["channel_id"])
            if pid not in latest_sighting_per_person:
                latest_sighting_per_person[pid] = dict(s)
            try:
                seen_dt = datetime.fromisoformat(s["seen_at"])
            except Exception:
                seen_dt = None
            if (not is_today) or (seen_dt and seen_dt >= cutoff_dt):
                ch_bucket = zone_presence_map.setdefault(ch_id, {})
                if pid not in ch_bucket:
                    ch_bucket[pid] = {
                        "person_id": pid,
                        "name": s["person_name"],
                        "seen_at": s["seen_at"],
                    }

        avatar_map = {p["id"]: p["avatar_url"] for p in persons}
        enriched_persons: list[dict[str, Any]] = []
        today_in_events = 0
        today_out_events = 0
        arrived_ids: set[int] = set()

        for p in persons:
            pid = p["id"]
            evs = per_person_events.get(pid, [])
            in_cnt = sum(1 for _, d in evs if d == "in")
            out_cnt = sum(1 for _, d in evs if d == "out")
            today_in_events += in_cnt
            today_out_events += out_cnt
            if evs or (is_today and p["status"] == "in"):
                arrived_ids.add(pid)

            first_in = next((t for t, d in evs if d == "in"), "")
            last_ev = evs[-1][0] if evs else p["last_event_at"]
            dwell_sec = 0.0
            open_in_dt: datetime | None = None
            for t_str, d in evs:
                try:
                    dt = datetime.fromisoformat(t_str)
                except Exception:
                    continue
                if d == "in":
                    if open_in_dt is None:
                        open_in_dt = dt
                elif d == "out" and open_in_dt is not None:
                    dwell_sec += max(0.0, (dt - open_in_dt).total_seconds())
                    open_in_dt = None
            if open_in_dt is not None and is_today and p["status"] == "in":
                dwell_sec += max(0.0, (now_dt - open_in_dt).total_seconds())

            ls = latest_sighting_per_person.get(pid)
            day_status = p["status"] if is_today else (evs[-1][1] if evs else "out")
            enriched_persons.append(
                {
                    **p,
                    "day_status": day_status,
                    "first_in_at": first_in,
                    "day_last_event_at": last_ev,
                    "in_count": in_cnt,
                    "out_count": out_cnt,
                    "dwell_minutes": round(dwell_sec / 60.0, 1),
                    "day_zone_channel_id": ls["channel_id"] if ls else p["last_zone_channel_id"],
                    "day_zone_name": f"D{ls['channel_id']} · {ls['zone']}" if ls else p["last_zone_name"],
                    "day_seen_at": ls["seen_at"] if ls else p["last_seen_at"],
                }
            )

        in_office = [p for p in enriched_persons if p["day_status"] == "in"]
        left_today = [p for p in enriched_persons if p["day_status"] == "out" and (p["in_count"] > 0 or p["out_count"] > 0)]

        zone_presence: dict[str, list[dict[str, Any]]] = {}
        for ch_id, bucket in zone_presence_map.items():
            items = []
            for item in bucket.values():
                items.append({**item, "avatar_url": avatar_map.get(item["person_id"], "")})
            zone_presence[str(ch_id)] = items

        return {
            "date": date_str,
            "is_today": is_today,
            "in_office_count": len(in_office),
            "today_arrived_count": len(arrived_ids),
            "today_in_events": today_in_events,
            "today_out_events": today_out_events,
            "in_office_persons": in_office,
            "left_today_persons": left_today,
            "all_persons": enriched_persons,
            "events": events,
            "zone_presence": zone_presence,
        }

    def enrich_transcripts_with_persons(
        self,
        date_str: str,
        transcripts: list[dict[str, Any]],
        *,
        window_minutes: int = 15,
    ) -> list[dict[str, Any]]:
        if not transcripts:
            return transcripts
        with self._lock:
            sightings = self._conn.execute(
                "SELECT s.person_id, s.person_name, s.channel_id, s.seen_at, p.avatar_path, p.is_known "
                "FROM person_zone_sightings s LEFT JOIN persons p ON p.id = s.person_id "
                "WHERE s.date_str = ? ORDER BY s.seen_at ASC",
                (date_str,),
            ).fetchall()

        # channel -> (sighting times, people), both in time order
        by_ch: dict[int, tuple[list[datetime], list[dict[str, Any]]]] = {}
        for r in sightings:
            try:
                dt = datetime.fromisoformat(r["seen_at"])
            except Exception:
                continue
            times, people = by_ch.setdefault(int(r["channel_id"]), ([], []))
            times.append(dt)
            people.append(
                {
                    "person_id": int(r["person_id"]),
                    "name": r["person_name"],
                    "is_known": bool(r["is_known"]),
                    "avatar_url": self._person_image_url(r["avatar_path"] or ""),
                }
            )

        half_win = timedelta(minutes=window_minutes)
        for tx in transcripts:
            ch_id = int(tx.get("channel_id") or 0)
            cands = by_ch.get(ch_id)
            if not cands:
                tx["present_persons"] = []
                continue
            try:
                tx_start = datetime.fromisoformat(tx["start_time"])
                tx_end = datetime.fromisoformat(tx["end_time"])
            except Exception:
                tx["present_persons"] = []
                continue
            times, people = cands
            nearby = people[bisect_left(times, tx_start - half_win) : bisect_right(times, tx_end + half_win)]
            tx["present_persons"] = list({p["person_id"]: p for p in nearby}.values())
        return transcripts

    def close(self) -> None:
        with self._lock:
            self._conn.close()
