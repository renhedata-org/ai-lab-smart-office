"""SQLite storage layer (WAL mode) for Smart Office AI Hub."""

from __future__ import annotations

import json
import shutil
import sqlite3
import threading
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any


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
                """
            )
            cols = {
                row["name"]
                for row in self._conn.execute("PRAGMA table_info(transcripts)").fetchall()
            }
            if "audio_path" not in cols:
                self._conn.execute(
                    "ALTER TABLE transcripts ADD COLUMN audio_path TEXT NOT NULL DEFAULT ''"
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

    def list_channels(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT channel_id, name, zone, count_enabled, audio_enabled, updated_at "
                "FROM channels ORDER BY channel_id ASC"
            ).fetchall()
        return [
            {
                "channel_id": r["channel_id"],
                "name": r["name"],
                "zone": r["zone"],
                "count_enabled": bool(r["count_enabled"]),
                "audio_enabled": bool(r["audio_enabled"]),
                "updated_at": r["updated_at"],
            }
            for r in rows
        ]

    def get_channel(self, channel_id: int) -> dict[str, Any] | None:
        with self._lock:
            r = self._conn.execute(
                "SELECT channel_id, name, zone, count_enabled, audio_enabled, updated_at "
                "FROM channels WHERE channel_id = ?",
                (channel_id,),
            ).fetchone()
        if not r:
            return None
        return {
            "channel_id": r["channel_id"],
            "name": r["name"],
            "zone": r["zone"],
            "count_enabled": bool(r["count_enabled"]),
            "audio_enabled": bool(r["audio_enabled"]),
            "updated_at": r["updated_at"],
        }

    def update_channel(
        self,
        channel_id: int,
        *,
        name: str | None = None,
        zone: str | None = None,
        count_enabled: bool | None = None,
        audio_enabled: bool | None = None,
    ) -> dict[str, Any] | None:
        current = self.get_channel(channel_id)
        if not current:
            return None
        new_name = name.strip() if name is not None and name.strip() else current["name"]
        new_zone = zone.strip() if zone is not None and zone.strip() else current["zone"]
        new_count = int(count_enabled) if count_enabled is not None else int(current["count_enabled"])
        new_audio = int(audio_enabled) if audio_enabled is not None else int(current["audio_enabled"])
        now = self._now_iso()
        with self._lock:
            self._conn.execute(
                """
                UPDATE channels
                SET name = ?, zone = ?, count_enabled = ?, audio_enabled = ?, updated_at = ?
                WHERE channel_id = ?
                """,
                (new_name, new_zone, new_count, new_audio, now, channel_id),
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
    ) -> dict[str, Any] | None:
        """Insert a transcript segment unless a near-duplicate exists within ±4 seconds."""
        cleaned = text.strip()
        if not cleaned:
            return None
        try:
            start_dt = datetime.fromisoformat(start_time)
            window_lo = (start_dt - timedelta(seconds=4)).isoformat(timespec="seconds")
            window_hi = (start_dt + timedelta(seconds=4)).isoformat(timespec="seconds")
        except ValueError:
            window_lo = start_time
            window_hi = start_time

        now = self._now_iso()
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

            cur = self._conn.execute(
                """
                INSERT INTO transcripts
                    (channel_id, channel_name, date_str, start_time, end_time,
                     duration_sec, text, source, audio_rms, audio_path, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                "created_at": now,
            }
        )

    def get_transcript(self, transcript_id: int) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT id, channel_id, channel_name, date_str, start_time, end_time, "
                "duration_sec, text, source, audio_rms, audio_path, created_at "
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
            "duration_sec, text, source, audio_rms, audio_path, created_at "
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
        limit: int = 1200,
    ) -> list[dict[str, Any]]:
        sql = (
            "SELECT id, channel_id, channel_name, date_str, start_time, end_time, "
            "duration_sec, text, source, audio_rms, audio_path, created_at "
            "FROM transcripts WHERE date_str = ?"
        )
        params: list[Any] = [date_str]
        if channel_id is not None:
            sql += " AND channel_id = ?"
            params.append(channel_id)
        sql += " ORDER BY start_time ASC, id ASC LIMIT ?"
        params.append(limit)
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
        sql += " ORDER BY start_time DESC, id DESC LIMIT ?"
        params.append(limit)
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        return [self._enrich_recording(dict(r)) for r in rows]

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
            self._conn.commit()
        if recordings_root and recordings_root.exists():
            for child in recordings_root.iterdir():
                if child.is_dir() and len(child.name) == 10 and child.name < cutoff_date:
                    shutil.rmtree(child, ignore_errors=True)

    def close(self) -> None:
        with self._lock:
            self._conn.close()
