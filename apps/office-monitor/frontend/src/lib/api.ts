export interface DetectionBox {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  conf: number;
}

export interface ChannelItem {
  channel_id: number;
  name: string;
  zone: string;
  count_enabled: boolean;
  audio_enabled: boolean;
  updated_at: string;
  count: number;
  boxes: DetectionBox[];
  inference_ms: number;
  vision_error: string;
  sampled_at: string;
  has_snapshot: boolean;
  audio_state: "listening" | "connecting" | "reconnecting" | "stopped" | string;
  last_audio_at: string;
  audio_error: string;
}

export interface OccupancySample {
  id: number;
  sampled_at: string;
  date_str: string;
  total_count: number;
  channel_counts: Record<string, number>;
}

export interface TranscriptItem {
  id: number;
  channel_id: number;
  channel_name: string;
  date_str: string;
  start_time: string;
  end_time: string;
  duration_sec: number;
  text: string;
  source: "live" | "backfill" | "recording" | string;
  audio_rms: number;
  audio_path: string;
  has_audio: boolean;
  audio_url: string;
  created_at: string;
}

export interface RecordingItem {
  id: number;
  channel_id: number;
  channel_name: string;
  date_str: string;
  start_time: string;
  end_time: string;
  duration_sec: number;
  file_path: string;
  size_bytes: number;
  source: "live" | "backfill" | string;
  created_at: string;
  stream_url: string;
  download_url: string;
}

export interface SummaryTopic {
  time_range?: string;
  channels?: string[];
  title?: string;
  summary?: string;
  key_points?: string[];
}

export interface SummaryItem {
  id: number;
  date_str: string;
  scope: string;
  summary_markdown: string;
  topics: {
    overview?: string;
    topics?: SummaryTopic[];
    decisions?: string[];
    action_items?: string[];
  };
  transcript_count: number;
  model_name: string;
  created_at: string;
}

export interface BackfillJob {
  id: string;
  date_str: string;
  channels: number[];
  status: "queued" | "running" | "completed" | "failed" | string;
  progress_text: string;
  segments_total: number;
  segments_done: number;
  transcripts_added: number;
  error: string;
  started_at: string;
  finished_at: string;
}

export interface SystemHealth {
  nvr: { reachable: boolean; model: string; device_name: string; host: string; error: string };
  llm: { reachable: boolean; model: string; available_models: string[]; error: string };
  asr: { reachable: boolean; model: string; url: string; vad_loaded: boolean; error: string };
  yolo_loaded: boolean;
  yolo_model: string;
  asr_loaded: boolean;
}

export interface NvrSegmentItem {
  start_time: string;
  end_time: string;
  start_sec: number;
  end_sec: number;
  duration_sec: number;
  size_bytes: number;
}

export interface TranscriptMarkerItem {
  id: number;
  start_time: string;
  start_sec: number;
  duration_sec: number;
  text: string;
}

export interface NvrRecordingsResponse {
  channel_id: number;
  date: string;
  is_today: boolean;
  now_sec: number;
  segments: NvrSegmentItem[];
  transcript_markers: TranscriptMarkerItem[];
}

export interface PlaybackJumpTarget {
  channelId: number;
  date: string;
  sec: number;
  nonce: number;
}

export interface DashboardData {
  date: string;
  today: string;
  current_total: number;
  counted_channels: number;
  audio_active_channels: number;
  peak_count: number;
  avg_count: number;
  last_poll_at: string;
  poll_interval_seconds: number;
  channels: ChannelItem[];
  occupancy_history: OccupancySample[];
  transcript_count: number;
  transcripts: TranscriptItem[];
  recording_count: number;
  recordings: RecordingItem[];
  latest_summary: SummaryItem | null;
  backfill_jobs: BackfillJob[];
  system: SystemHealth;
}

export class UnauthorizedError extends Error {
  constructor() {
    super("未登录或会话已过期");
  }
}

async function requestJson<T>(url: string, init: RequestInit = {}): Promise<T> {
  const resp = await fetch(url, {
    credentials: "same-origin",
    headers: {
      "Content-Type": "application/json",
      ...(init.headers || {}),
    },
    ...init,
  });
  if (resp.status === 401) {
    throw new UnauthorizedError();
  }
  if (!resp.ok) {
    let detail = `HTTP ${resp.status}`;
    try {
      const data = await resp.json();
      if (data?.detail) detail = String(data.detail);
    } catch {
      // ignore non-json error body
    }
    throw new Error(detail);
  }
  return resp.json() as Promise<T>;
}

export function formatTimeShort(iso?: string): string {
  if (!iso) return "--";
  const m = String(iso).match(/T(\d{2}:\d{2}:\d{2})/);
  return m ? m[1] : iso;
}

export function formatHm(iso?: string): string {
  if (!iso) return "--";
  const m = String(iso).match(/T(\d{2}:\d{2})/);
  return m ? m[1] : iso;
}

export function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export function formatSecOfDay(sec: number): string {
  const clamped = Math.max(0, Math.min(86399, Math.floor(sec)));
  const h = Math.floor(clamped / 3600);
  const m = Math.floor((clamped % 3600) / 60);
  const s = clamped % 60;
  return `${String(h).padStart(2, "0")}:${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
}

export function parseIsoToDateAndSec(iso?: string): { date: string; sec: number } | null {
  if (!iso) return null;
  const m = String(iso).match(/^(\d{4}-\d{2}-\d{2})T(\d{2}):(\d{2}):(\d{2})/);
  if (!m) return null;
  const sec = Number(m[2]) * 3600 + Number(m[3]) * 60 + Number(m[4]);
  return { date: m[1], sec };
}

export function buildLocalIso(dateStr: string, sec: number): string {
  return `${dateStr}T${formatSecOfDay(sec)}`;
}

export function parseHhmmssToSec(text: string): number | null {
  const m = text.trim().match(/^(\d{1,2}):(\d{2})(?::(\d{2}))?$/);
  if (!m) return null;
  const h = Number(m[1]);
  const min = Number(m[2]);
  const s = Number(m[3] || "0");
  if (h > 23 || min > 59 || s > 59) return null;
  return h * 3600 + min * 60 + s;
}

export const api = {
  me: () => requestJson<{ authenticated: boolean; username: string | null }>("/api/auth/me"),
  login: (username: string, password: string) =>
    requestJson<{ authenticated: boolean; username: string }>("/api/auth/login", {
      method: "POST",
      body: JSON.stringify({ username, password }),
    }),
  logout: () => requestJson<{ authenticated: boolean }>("/api/auth/logout", { method: "POST" }),
  dashboard: (date?: string) =>
    requestJson<DashboardData>(
      `/api/dashboard${date ? `?date=${encodeURIComponent(date)}` : ""}`,
    ),
  refreshOccupancy: () =>
    requestJson<{ sampled_at: string; total_count: number }>("/api/occupancy/refresh", {
      method: "POST",
    }),
  patchChannel: (
    channelId: number,
    patch: Partial<Pick<ChannelItem, "name" | "zone" | "count_enabled" | "audio_enabled">>,
  ) =>
    requestJson<ChannelItem>(`/api/channels/${channelId}`, {
      method: "PATCH",
      body: JSON.stringify(patch),
    }),
  transcripts: (params: { date?: string; channel_id?: string; q?: string }) => {
    const qs = new URLSearchParams();
    if (params.date) qs.set("date", params.date);
    if (params.channel_id) qs.set("channel_id", params.channel_id);
    if (params.q) qs.set("q", params.q);
    return requestJson<{ date: string; total: number; items: TranscriptItem[] }>(
      `/api/transcripts?${qs.toString()}`,
    );
  },
  recordings: (params: { date?: string; channel_id?: string }) => {
    const qs = new URLSearchParams();
    if (params.date) qs.set("date", params.date);
    if (params.channel_id) qs.set("channel_id", params.channel_id);
    return requestJson<{ date: string; total: number; items: RecordingItem[] }>(
      `/api/recordings?${qs.toString()}`,
    );
  },
  transcribeRecording: (recordingId: number) =>
    requestJson<{ recording_id: number; transcripts_added: number }>(
      `/api/recordings/file/${recordingId}/transcribe`,
      { method: "POST" },
    ),
  generateSummary: (date: string, channelId?: number | null) =>
    requestJson<SummaryItem>("/api/summaries/generate", {
      method: "POST",
      body: JSON.stringify({ date, channel_id: channelId || null }),
    }),
  startBackfill: (payload: {
    date: string;
    channels: number[];
    start_time: string;
    end_time: string;
    max_minutes_per_channel: number;
  }) =>
    requestJson<BackfillJob>("/api/backfill", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  backfillJobs: () => requestJson<BackfillJob[]>("/api/backfill/jobs"),
  chat: (payload: { date: string; question: string; channel_id?: number | null }) =>
    requestJson<{ date: string; question: string; answer: string; transcript_count: number }>(
      "/api/chat",
      {
        method: "POST",
        body: JSON.stringify(payload),
      },
    ),
  nvrRecordings: (channelId: number, date?: string) =>
    requestJson<NvrRecordingsResponse>(
      `/api/channels/${channelId}/nvr-recordings${date ? `?date=${encodeURIComponent(date)}` : ""}`,
    ),
};
