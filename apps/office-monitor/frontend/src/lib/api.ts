export interface DetectionBox {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  conf: number;
  person_id?: number;
  person_name?: string;
}

/** Normalized polygon (0..1 coordinates of the frame), at least 3 points. */
export type IgnoreZone = [number, number][];

export interface ChannelItem {
  channel_id: number;
  name: string;
  zone: string;
  count_enabled: boolean;
  audio_enabled: boolean;
  updated_at: string;
  /** Temporally smoothed count (median of the last polls); totals use this. */
  count: number;
  /** Counted boxes in the latest frame after min_conf + ignore zones. */
  raw_count: number;
  boxes: DetectionBox[];
  /** Boxes >= min_conf whose center lies inside an ignore polygon. */
  ignored_boxes: DetectionBox[];
  ignore_zones: IgnoreZone[];
  /** Per-channel override; null = global default. */
  min_conf: number | null;
  effective_min_conf: number;
  inference_ms: number;
  vision_error: string;
  sampled_at: string;
  has_snapshot: boolean;
  audio_state: "listening" | "connecting" | "reconnecting" | "stopped" | string;
  last_audio_at: string;
  audio_error: string;
}

export interface ChannelPatch {
  name?: string;
  zone?: string;
  count_enabled?: boolean;
  audio_enabled?: boolean;
  ignore_zones?: IgnoreZone[];
  /** Explicit null clears the override; omitted keeps it. */
  min_conf?: number | null;
}

export interface OccupancySample {
  id: number;
  sampled_at: string;
  date_str: string;
  total_count: number;
  channel_counts: Record<string, number>;
}

export interface OccupancyChannelUpdate {
  channel_id: number;
  count: number;
  raw_count: number;
  boxes: DetectionBox[];
  ignored_boxes: DetectionBox[];
  inference_ms: number;
  vision_error: string;
  sampled_at: string;
}

/** Payload of the SSE `occupancy` event. */
export interface OccupancyEvent {
  sampled_at: string;
  date_str: string;
  total_count: number;
  channel_counts: Record<string, number>;
  sample: OccupancySample;
  channels: OccupancyChannelUpdate[];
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
  /** Agreement with a second recognizer (0-1); null for rows transcribed without one. */
  confidence: number | null;
  present_persons?: Array<{ person_id: number; name: string; is_known: boolean; avatar_url: string }>;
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
  transcript_count?: number;
  preview_text?: string;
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
  face_loaded?: boolean;
  reid_loaded?: boolean;
  fire_loaded?: boolean;
  pose_loaded?: boolean;
  /** "cuda" | "cpu" | "mixed" */
  inference_provider?: string;
  ffmpeg_nvdec?: boolean;
  ffmpeg_nvenc?: boolean;
}

export type SafetyAlertType =
  | "fire"
  | "smoke"
  | "person_fall"
  | "trophy_drop"
  | "desk_drop"
  | "test";

export type SafetyAlertStatus = "open" | "acknowledged" | "false_positive";

export interface SafetyAlertItem {
  id: number;
  date_str: string;
  event_time: string;
  channel_id: number;
  channel_name: string;
  alert_type: SafetyAlertType | string;
  severity: "critical" | "warning" | "info" | string;
  title: string;
  summary: string;
  confidence: number;
  zone_name: string;
  bbox: Array<{ x1: number; y1: number; x2: number; y2: number }>;
  meta: Record<string, unknown>;
  snapshot_path: string;
  snapshot_url: string;
  status: SafetyAlertStatus | string;
  push_status: "pending" | "sent" | "failed" | "skipped" | string;
  push_detail: string;
  created_at: string;
}

export interface SafetyWatchZone {
  name: string;
  kind: "trophy" | "desk";
  points: IgnoreZone;
}

export interface SafetyChannelZones {
  fire_ignore_zones: IgnoreZone[];
  watch_zones: SafetyWatchZone[];
}

export interface SafetyEnvDefaults {
  bark_server_url: string;
  bark_device_key_set: boolean;
  bark_group: string;
  bark_ttl: number;
  webhook_url_set: boolean;
  public_base_url: string;
}

export interface SafetyConfig {
  enabled: boolean;
  channels: number[];
  fire_enabled: boolean;
  fire_conf: number;
  smoke_conf: number;
  fire_confirm_frames: number;
  fall_enabled: boolean;
  fall_conf: number;
  fall_confirm_sec: number;
  trophy_enabled: boolean;
  trophy_channel_id: number;
  trophy_sensitivity: number;
  desk_drop_enabled: boolean;
  desk_drop_sensitivity: number;
  cooldown_sec: number;
  bark_enabled: boolean;
  bark_server_url: string;
  bark_device_key: string;
  bark_group: string;
  bark_ttl: number;
  bark_critical_for_fire_fall: boolean;
  webhook_enabled: boolean;
  webhook_url: string;
  webhook_secret: string;
  public_base_url: string;
  channel_zones: Record<string, SafetyChannelZones>;
  env_defaults?: SafetyEnvDefaults;
}

export interface SafetyWorkerStatus {
  enabled: boolean;
  configured_channels: number[];
  running_channels: number;
  fire_loaded: boolean;
  fire_model: string;
  pose_loaded: boolean;
  pose_model: string;
  channels: Record<string, { state: string; last_frame_at: string; last_error: string }>;
}

export interface SafetyOverviewResponse {
  date: string;
  today_total: number;
  today_open: number;
  alerts: SafetyAlertItem[];
  config: SafetyConfig;
  status: SafetyWorkerStatus;
}

export interface SafetyTestNotifyResult {
  ok: boolean;
  bark: { attempted: boolean; ok: boolean; detail: string };
  webhook: { attempted: boolean; ok: boolean; detail: string };
}

export interface PersonItem {
  id: number;
  name: string;
  role: string;
  is_known: boolean;
  avatar_path: string;
  avatar_url: string;
  status: "in" | "out" | string;
  day_status?: "in" | "out" | string;
  last_direction: string;
  last_event_at: string;
  last_zone_channel_id: number | null;
  last_zone_name: string;
  last_seen_at: string;
  face_count?: number;
  body_count?: number;
  first_in_at?: string;
  day_last_event_at?: string;
  in_count?: number;
  out_count?: number;
  dwell_minutes?: number;
  day_zone_channel_id?: number | null;
  day_zone_name?: string;
  day_seen_at?: string;
}

export interface DoorEventItem {
  id: number;
  person_id: number;
  person_name: string;
  date_str: string;
  event_time: string;
  channel_id: number;
  direction: "in" | "out" | string;
  /** `reid_guess` = low-confidence forced assignment of an OUT crossing. */
  match_method: "face" | "reid_day" | "reid_guess" | "new_unknown" | (string & {});
  match_score: number;
  snapshot_path: string;
  snapshot_url: string;
  face_path: string;
  face_url: string;
  track_id: number;
}

export interface DoorConfig {
  channel_id: number;
  enabled: boolean;
  line_x1: number;
  line_y1: number;
  line_x2: number;
  line_y2: number;
  in_side: "positive" | "negative" | string;
  zone_channels: number[];
  face_threshold: number;
  reid_threshold: number;
}

export interface DoorStatus {
  state: string;
  channel_id?: number;
  enabled?: boolean;
  last_frame_at?: string;
  last_error?: string;
  backfill?: { running: boolean; text: string; events_added: number };
}

export interface PeopleOverviewResponse {
  date: string;
  is_today: boolean;
  in_office_count: number;
  today_arrived_count: number;
  today_in_events: number;
  today_out_events: number;
  in_office_persons: PersonItem[];
  left_today_persons: PersonItem[];
  all_persons: PersonItem[];
  events: DoorEventItem[];
  zone_presence: Record<string, Array<{ person_id: number; name: string; seen_at: string; avatar_url: string }>>;
  door_config: DoorConfig;
  door_status: DoorStatus;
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
  real_in_office_count?: number;
  today_arrived_count?: number;
  in_office_persons?: PersonItem[];
  zone_presence?: Record<string, Array<{ person_id: number; name: string; seen_at: string; avatar_url: string }>>;
  door_status?: DoorStatus;
  safety_status?: SafetyWorkerStatus;
  safety_today_alerts?: number;
  safety_open_alerts?: number;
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

/** "D3" when the channel still has its default name ("通道 D3" / empty), else "D3 · 前台". */
export function channelLabel(channelId: number, name?: string | null): string {
  const code = `D${channelId}`;
  const trimmed = name?.trim() ?? "";
  if (!trimmed || trimmed === code || trimmed === `通道 ${code}` || trimmed === `通道${code}`) return code;
  return `${code} · ${trimmed}`;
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
  patchChannel: (channelId: number, patch: ChannelPatch) =>
    requestJson<ChannelItem>(`/api/channels/${channelId}`, {
      method: "PATCH",
      body: JSON.stringify(patch),
    }),
  transcripts: (params: { date?: string; channel_id?: string; q?: string; limit?: number }) => {
    const qs = new URLSearchParams();
    if (params.date) qs.set("date", params.date);
    if (params.channel_id) qs.set("channel_id", params.channel_id);
    if (params.q) qs.set("q", params.q);
    if (params.limit) qs.set("limit", String(params.limit));
    return requestJson<{ date: string; total: number; items: TranscriptItem[] }>(
      `/api/transcripts?${qs.toString()}`,
    );
  },
  recordings: (params: { date?: string; channel_id?: string; only_with_speech?: boolean; limit?: number }) => {
    const qs = new URLSearchParams();
    if (params.date) qs.set("date", params.date);
    if (params.channel_id) qs.set("channel_id", params.channel_id);
    if (params.only_with_speech) qs.set("only_with_speech", "true");
    if (params.limit) qs.set("limit", String(params.limit));
    return requestJson<{ date: string; total: number; items: RecordingItem[] }>(
      `/api/recordings?${qs.toString()}`,
    );
  },
  deleteTranscript: (transcriptId: number) =>
    requestJson<{ deleted: boolean }>(`/api/transcripts/${transcriptId}`, {
      method: "DELETE",
    }),
  cleanupTranscripts: (date?: string) =>
    requestJson<{
      date: string;
      deleted_count: number;
      hallucination_count: number;
      echo_count: number;
    }>("/api/transcripts/cleanup", {
      method: "POST",
      body: JSON.stringify({ date: date || null }),
    }),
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
  peopleOverview: (date?: string) =>
    requestJson<PeopleOverviewResponse>(
      `/api/people/overview${date ? `?date=${encodeURIComponent(date)}` : ""}`,
    ),
  getDoorConfig: () => requestJson<DoorConfig>("/api/people/door-config"),
  saveDoorConfig: (cfg: DoorConfig) =>
    requestJson<DoorConfig>("/api/people/door-config", {
      method: "PUT",
      body: JSON.stringify(cfg),
    }),
  createPerson: (payload: { name: string; role: string; image_base64?: string }) =>
    requestJson<PersonItem>("/api/people/persons", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  patchPerson: (personId: number, payload: { name?: string; role?: string; is_known?: boolean }) =>
    requestJson<PersonItem>(`/api/people/persons/${personId}`, {
      method: "PATCH",
      body: JSON.stringify(payload),
    }),
  uploadPersonFace: (personId: number, image_base64: string) =>
    requestJson<{ face_quality: number; image_url: string }>(
      `/api/people/persons/${personId}/faces`,
      {
        method: "POST",
        body: JSON.stringify({ image_base64 }),
      },
    ),
  setPersonPresence: (personId: number, status: "in" | "out") =>
    requestJson<PersonItem>(`/api/people/persons/${personId}/presence`, {
      method: "POST",
      body: JSON.stringify({ status }),
    }),
  mergePersons: (source_id: number, target_id: number) =>
    requestJson<PersonItem>("/api/people/persons/merge", {
      method: "POST",
      body: JSON.stringify({ source_id, target_id }),
    }),
  deletePerson: (personId: number) =>
    requestJson<{ deleted: boolean }>(`/api/people/persons/${personId}`, {
      method: "DELETE",
    }),
  updateDoorEventDirection: (eventId: number, direction: "in" | "out") =>
    requestJson<DoorEventItem>(`/api/people/events/${eventId}`, {
      method: "PATCH",
      body: JSON.stringify({ direction }),
    }),
  deleteDoorEvent: (eventId: number) =>
    requestJson<{ deleted: boolean }>(`/api/people/events/${eventId}`, {
      method: "DELETE",
    }),
  startDoorBackfill: (payload: { date: string; start_time: string; end_time: string }) =>
    requestJson<{ running: boolean; text: string; events_added: number }>("/api/people/backfill", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  safetyOverview: (params: {
    date?: string;
    channel_id?: number | string;
    alert_type?: string;
    status?: string;
    limit?: number;
  }) => {
    const qs = new URLSearchParams();
    if (params.date) qs.set("date", params.date);
    if (params.channel_id) qs.set("channel_id", String(params.channel_id));
    if (params.alert_type) qs.set("alert_type", params.alert_type);
    if (params.status) qs.set("status", params.status);
    if (params.limit) qs.set("limit", String(params.limit));
    return requestJson<SafetyOverviewResponse>(`/api/safety/overview?${qs.toString()}`);
  },
  getSafetyConfig: () => requestJson<SafetyConfig>("/api/safety/config"),
  saveSafetyConfig: (cfg: Partial<SafetyConfig>) =>
    requestJson<SafetyConfig>("/api/safety/config", {
      method: "PUT",
      body: JSON.stringify(cfg),
    }),
  testSafetyNotify: (payload: Partial<SafetyConfig>) =>
    requestJson<SafetyTestNotifyResult>("/api/safety/test-notify", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  resetSafetyBaseline: (channelId: number) =>
    requestJson<{ ok: boolean; channel_id: number }>(`/api/safety/reset-baseline/${channelId}`, {
      method: "POST",
    }),
  safetyAlert: (alertId: number) => requestJson<SafetyAlertItem>(`/api/safety/alerts/${alertId}`),
  patchSafetyAlert: (alertId: number, status: SafetyAlertStatus) =>
    requestJson<SafetyAlertItem>(`/api/safety/alerts/${alertId}`, {
      method: "PATCH",
      body: JSON.stringify({ status }),
    }),
  deleteSafetyAlert: (alertId: number) =>
    requestJson<{ deleted: boolean }>(`/api/safety/alerts/${alertId}`, {
      method: "DELETE",
    }),
};
