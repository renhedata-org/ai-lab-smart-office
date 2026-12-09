import { AudioLines, History, Sparkles, Video } from "lucide-react";
import { useCallback, useEffect, useState } from "react";
import { AnimatedBadge } from "@/components/motion/animated-badge";
import { Button } from "@/components/motion/button/base";
import { StatefulButton, type ButtonState } from "@/components/motion/button/stateful";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/motion/card";
import { Checkbox } from "@/components/motion/checkbox";
import { DateTimePicker } from "@/components/motion/date-time-picker";
import { Input } from "@/components/motion/input";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/motion/select";
import { Switch } from "@/components/motion/switch";
import { AudioClipPlayer } from "@/components/office/audio-clip-player";
import {
  api,
  channelLabel,
  formatBytes,
  formatTimeShort,
  type BackfillJob,
  type ChannelItem,
  type RecordingItem,
} from "@/lib/api";

interface RecordingsPanelProps {
  date: string;
  channels: ChannelItem[];
  recordings: RecordingItem[];
  jobs: BackfillJob[];
  onReload: () => Promise<void>;
  onJumpToVideo?: (channelId: number, isoTime: string) => void;
  onToast: (title: string, status?: "info" | "success" | "error") => void;
}

function pad2(n: number): string {
  return String(n).padStart(2, "0");
}

function formatLocalDateTime(dt: Date): string {
  return `${dt.getFullYear()}-${pad2(dt.getMonth() + 1)}-${pad2(dt.getDate())}T${pad2(dt.getHours())}:${pad2(dt.getMinutes())}`;
}

const PRESETS = [
  { mins: 30, label: "最近 30 分钟" },
  { mins: 120, label: "最近 2 小时" },
  { mins: 0, label: "今日全天 (08:00-当前)" },
];

export function RecordingsPanel({
  date,
  channels,
  recordings,
  jobs,
  onReload,
  onJumpToVideo,
  onToast,
}: RecordingsPanelProps) {
  const [startDt, setStartDt] = useState(() => {
    const d = new Date();
    d.setMinutes(d.getMinutes() - 30);
    return formatLocalDateTime(d);
  });
  const [endDt, setEndDt] = useState(() => formatLocalDateTime(new Date()));
  const [maxMins, setMaxMins] = useState("60");
  const [selectedChannels, setSelectedChannels] = useState<number[]>(() =>
    channels.filter((c) => c.audio_enabled).map((c) => c.channel_id),
  );
  const [backfillState, setBackfillState] = useState<ButtonState>("idle");
  const [filterCh, setFilterCh] = useState("all");
  const [onlyWithSpeech, setOnlyWithSpeech] = useState(true);
  const [fetchedRecordings, setFetchedRecordings] = useState<RecordingItem[] | null>(null);
  const [transcribingIds, setTranscribingIds] = useState<Record<number, ButtonState>>({});

  const loadRecordings = useCallback(async () => {
    try {
      const res = await api.recordings({
        date,
        channel_id: filterCh === "all" ? undefined : filterCh,
        only_with_speech: onlyWithSpeech,
        limit: 200,
      });
      setFetchedRecordings(res.items);
    } catch {
      // Keep fallback prop list if network hiccups
    }
  }, [date, filterCh, onlyWithSpeech]);

  useEffect(() => {
    loadRecordings();
  }, [loadRecordings, recordings.length]);

  useEffect(() => {
    if (selectedChannels.length === 0 && channels.length > 0) {
      const defaults = channels.filter((c) => c.audio_enabled).map((c) => c.channel_id);
      setSelectedChannels(defaults.length ? defaults : channels.map((c) => c.channel_id));
    }
  }, [channels, selectedChannels.length]);

  const applyPreset = (mins: number) => {
    const now = new Date();
    const baseDate = date || formatLocalDateTime(now).slice(0, 10);
    if (mins === 0) {
      setStartDt(`${baseDate}T08:00`);
      setEndDt(`${baseDate}T${pad2(now.getHours())}:${pad2(now.getMinutes())}`);
      return;
    }
    const start = new Date(now.getTime() - mins * 60_000);
    setStartDt(formatLocalDateTime(start));
    setEndDt(formatLocalDateTime(now));
  };

  const toggleChannel = (cid: number, checked: boolean) => {
    setSelectedChannels((prev) =>
      checked ? Array.from(new Set([...prev, cid])) : prev.filter((id) => id !== cid),
    );
  };

  const handleStartBackfill = async () => {
    if (selectedChannels.length === 0) {
      onToast("请至少选择一个通道", "error");
      return;
    }
    setBackfillState("loading");
    try {
      const targetDate = startDt.slice(0, 10) || date;
      await api.startBackfill({
        date: targetDate,
        channels: selectedChannels,
        start_time: startDt.slice(11, 16) || "08:00",
        end_time: endDt.slice(11, 16) || "23:59",
        max_minutes_per_channel: Math.max(5, Number(maxMins) || 60),
      });
      await onReload();
      setBackfillState("success");
      onToast("NVR 历史录音回溯任务已启动", "success");
      setTimeout(() => setBackfillState("idle"), 1500);
    } catch (err) {
      setBackfillState("error");
      onToast(err instanceof Error ? err.message : "启动回溯失败", "error");
      setTimeout(() => setBackfillState("idle"), 2000);
    }
  };

  const handleTranscribeRecording = async (recId: number) => {
    setTranscribingIds((prev) => ({ ...prev, [recId]: "loading" }));
    try {
      const res = await api.transcribeRecording(recId);
      setTranscribingIds((prev) => ({ ...prev, [recId]: "success" }));
      onToast(`录音识别完成，新增 ${res.transcripts_added} 条转写`, "success");
      await onReload();
      await loadRecordings();
    } catch (err) {
      setTranscribingIds((prev) => ({ ...prev, [recId]: "error" }));
      onToast(err instanceof Error ? err.message : "识别失败", "error");
    } finally {
      setTimeout(() => {
        setTranscribingIds((prev) => ({ ...prev, [recId]: "idle" }));
      }, 1800);
    }
  };

  const visibleRecordings =
    fetchedRecordings ??
    (filterCh === "all"
      ? recordings
      : recordings.filter((r) => String(r.channel_id) === filterCh));

  return (
    <div className="grid grid-cols-1 items-start gap-5 p-4 md:p-6 xl:grid-cols-[minmax(0,0.9fr)_minmax(0,1.1fr)]">
      {/* Left: NVR Backfill & Jobs */}
      <Card className="min-w-0">
        <CardHeader>
          <CardTitle as="h2">回溯 NVR 历史录像</CardTitle>
          <CardDescription>
            按时间段从海康 NVR 抽取音轨，生成 MP3 连续录音并交由 FunASR-Nano 转写
          </CardDescription>
        </CardHeader>

        <CardContent className="space-y-6">
          <fieldset className="space-y-3">
            <legend className="mb-3 text-xs font-medium text-muted-foreground">时间范围</legend>
            <div className="flex flex-wrap gap-2">
              {PRESETS.map((preset) => (
                <Button
                  key={preset.mins}
                  type="button"
                  variant="outline"
                  size="sm"
                  onClick={() => applyPreset(preset.mins)}
                >
                  {preset.label}
                </Button>
              ))}
            </div>
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
              <DateTimePicker label="开始时间" value={startDt} onValueChange={setStartDt} />
              <DateTimePicker label="结束时间" value={endDt} onValueChange={setEndDt} />
            </div>
          </fieldset>

          <fieldset className="space-y-3">
            <legend className="mb-3 flex w-full items-center justify-between gap-2 text-xs font-medium text-muted-foreground">
              <span>回溯通道</span>
              <span className="tabular-nums">
                已选 {selectedChannels.length}/{channels.length}
              </span>
            </legend>
            <div className="grid grid-cols-2 gap-2 sm:grid-cols-3 2xl:grid-cols-4">
              {channels.map((ch) => {
                const text = channelLabel(ch.channel_id, ch.name);
                return (
                  <div
                    key={ch.channel_id}
                    title={text}
                    className="min-w-0 rounded-lg bg-muted/50 px-3 py-2.5 [&_label>span>span]:block [&_label>span>span]:truncate"
                  >
                    <Checkbox
                      checked={selectedChannels.includes(ch.channel_id)}
                      onCheckedChange={(checked) => toggleChannel(ch.channel_id, checked)}
                      label={text}
                      className="w-full"
                    />
                  </div>
                );
              })}
            </div>
          </fieldset>

          <div className="flex flex-col gap-3 sm:flex-row sm:items-end">
            <Input
              label="单通道时长上限（分钟）"
              type="number"
              inputMode="numeric"
              min={5}
              max={480}
              value={maxMins}
              onChange={setMaxMins}
              className="sm:w-56 sm:shrink-0"
              classNames={{ field: "h-10", input: "text-sm tabular-nums" }}
            />
            <StatefulButton
              state={backfillState}
              loadingText="提交中..."
              successText="已启动"
              errorText="启动失败"
              icon={<History className="size-4" />}
              onClick={handleStartBackfill}
              className="w-full sm:flex-1"
            >
              开始回溯录音与识别
            </StatefulButton>
          </div>

          {jobs.length > 0 && (
            <section className="space-y-2 border-t border-border pt-5">
              <h3 className="text-xs font-medium text-muted-foreground">最近回溯任务</h3>
              <ul className="space-y-2">
                {jobs.slice(0, 5).map((job) => {
                  const pct =
                    job.segments_total > 0
                      ? Math.round((job.segments_done / job.segments_total) * 100)
                      : 0;
                  const running = job.status !== "completed" && job.status !== "failed";
                  const channelsText = job.channels.map((c) => channelLabel(c)).join("、");
                  return (
                    <li key={job.id} className="space-y-2 rounded-lg bg-muted/50 p-3 text-xs">
                      <div className="flex items-center justify-between gap-2">
                        <span
                          className="min-w-0 truncate font-medium text-foreground tabular-nums"
                          title={`${job.date_str} · ${channelsText}`}
                        >
                          {job.date_str} · {channelsText}
                        </span>
                        <AnimatedBadge
                          status={
                            job.status === "completed"
                              ? "success"
                              : job.status === "failed"
                                ? "danger"
                                : "loading"
                          }
                          size="sm"
                          contentKey={job.status}
                          className="shrink-0 tabular-nums"
                        >
                          {job.status === "completed"
                            ? "已完成"
                            : job.status === "failed"
                              ? "失败"
                              : `处理中 ${pct}%`}
                        </AnimatedBadge>
                      </div>
                      {running && (
                        <div
                          role="progressbar"
                          aria-valuemin={0}
                          aria-valuemax={100}
                          aria-valuenow={pct}
                          aria-label="回溯进度"
                          className="h-1 overflow-hidden rounded-full bg-background"
                        >
                          <div
                            className="h-full rounded-full bg-primary transition-[width] duration-500"
                            style={{ width: `${pct}%` }}
                          />
                        </div>
                      )}
                      <p
                        className="line-clamp-2 text-muted-foreground"
                        title={job.progress_text}
                      >
                        {job.progress_text} · 新增{" "}
                        <span className="tabular-nums">{job.transcripts_added}</span> 条对话
                      </p>
                    </li>
                  );
                })}
              </ul>
            </section>
          )}
        </CardContent>
      </Card>

      {/* Right: Saved Continuous Audio Recordings */}
      <Card className="min-w-0">
        <CardHeader>
          <CardTitle as="h2">办公室连续录音库（MP3）</CardTitle>
          <CardDescription>
            自动按 3 分钟分段录制各监听通道音频，支持在线播放、下载与 FunASR 重识别
          </CardDescription>
        </CardHeader>

        <CardContent className="space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-x-4 gap-y-2">
            <label className="flex cursor-pointer items-center gap-2 text-xs text-muted-foreground">
              <Switch
                checked={onlyWithSpeech}
                onCheckedChange={setOnlyWithSpeech}
                ariaLabel="仅看含对话录音"
              />
              <span>仅看含对话录音</span>
            </label>
            <Select value={filterCh} onValueChange={setFilterCh} className="w-full sm:w-44">
              <SelectTrigger className="h-9 text-xs">
                <SelectValue placeholder="全部通道" />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="all">全部通道</SelectItem>
                {channels.map((ch) => (
                  <SelectItem key={ch.channel_id} value={String(ch.channel_id)}>
                    {channelLabel(ch.channel_id, ch.name)}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          </div>

          <div className="max-h-[680px] space-y-2.5 overflow-y-auto pr-1">
            {visibleRecordings.length === 0 ? (
              <div className="flex flex-col items-center justify-center gap-3 rounded-xl bg-muted/50 px-6 py-10 text-center">
                <span className="grid size-10 place-items-center rounded-full bg-background text-muted-foreground">
                  <AudioLines className="size-5" />
                </span>
                <p className="max-w-sm text-sm leading-relaxed text-muted-foreground">
                  {onlyWithSpeech
                    ? "当日暂无包含人声对话的录音片段。"
                    : "当日暂无已落盘连续录音。系统检测到人声时自动落盘 MP3，也可通过左侧回溯立即生成。"}
                </p>
                {onlyWithSpeech && (
                  <Button
                    type="button"
                    variant="secondary"
                    size="sm"
                    onClick={() => setOnlyWithSpeech(false)}
                  >
                    查看全部连续录音
                  </Button>
                )}
              </div>
            ) : (
              visibleRecordings.map((rec) => {
                const txCnt = rec.transcript_count ?? 0;
                return (
                  <article key={rec.id} className="space-y-3 rounded-xl bg-muted/50 p-3.5">
                    <header className="flex flex-wrap items-center justify-between gap-2">
                      <div className="flex min-w-0 flex-wrap items-center gap-1.5">
                        <AnimatedBadge status="info" size="sm" showIcon={false}>
                          {channelLabel(rec.channel_id, rec.channel_name)}
                        </AnimatedBadge>
                        <AnimatedBadge
                          status={rec.source === "live" ? "success" : "neutral"}
                          size="sm"
                          showIcon={false}
                        >
                          {rec.source === "backfill" ? "回溯录制" : "实时录制"}
                        </AnimatedBadge>
                        {txCnt > 0 ? (
                          <AnimatedBadge status="success" size="sm" showIcon={false} className="tabular-nums">
                            含 {txCnt} 条对话
                          </AnimatedBadge>
                        ) : (
                          <AnimatedBadge status="neutral" size="sm" showIcon={false}>
                            静音片段
                          </AnimatedBadge>
                        )}
                      </div>
                      <span className="text-xs tabular-nums text-muted-foreground">
                        {formatTimeShort(rec.start_time)}–{formatTimeShort(rec.end_time)} ·{" "}
                        {Math.round(rec.duration_sec)}s · {formatBytes(rec.size_bytes)}
                      </span>
                    </header>

                    {rec.preview_text && (
                      <p
                        className="truncate text-xs text-muted-foreground"
                        title={rec.preview_text}
                      >
                        「{rec.preview_text}」
                      </p>
                    )}

                    <div className="flex flex-col gap-2 sm:flex-row sm:items-center">
                      <AudioClipPlayer
                        src={rec.stream_url}
                        downloadHref={rec.download_url}
                        label={channelLabel(rec.channel_id)}
                        durationHint={rec.duration_sec}
                        className="sm:flex-1"
                      />
                      <div className="flex flex-wrap items-center justify-end gap-2 sm:shrink-0">
                        {onJumpToVideo && (
                          <Button
                            type="button"
                            variant="secondary"
                            size="sm"
                            onClick={() => onJumpToVideo(rec.channel_id, rec.start_time)}
                          >
                            <Video className="size-3.5" />
                            回看画面
                          </Button>
                        )}
                        <StatefulButton
                          variant="secondary"
                          size="sm"
                          state={transcribingIds[rec.id] || "idle"}
                          loadingText="识别中..."
                          successText="完成"
                          errorText="失败"
                          icon={<Sparkles className="size-3.5" />}
                          onClick={() => handleTranscribeRecording(rec.id)}
                        >
                          FunASR 识别
                        </StatefulButton>
                      </div>
                    </div>
                  </article>
                );
              })
            )}
          </div>
        </CardContent>
      </Card>
    </div>
  );
}
