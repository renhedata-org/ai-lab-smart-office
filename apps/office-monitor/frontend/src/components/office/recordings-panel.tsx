import { AudioLines, History, Sparkles, Video } from "lucide-react";
import { useCallback, useEffect, useState } from "react";
import { AnimatedBadge } from "@/components/motion/animated-badge";
import { Button } from "@/components/motion/button/base";
import { StatefulButton, type ButtonState } from "@/components/motion/button/stateful";
import {
  Card,
  CardAction,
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
    <div className="grid grid-cols-1 gap-6 p-4 md:p-6 xl:grid-cols-[minmax(0,0.9fr)_minmax(0,1.1fr)]">
      {/* Left: NVR Backfill & Jobs */}
      <Card className="min-w-0">
        <CardHeader>
          <div>
            <CardTitle>回溯 NVR 历史录像并保存录音</CardTitle>
            <CardDescription>
              按时间段从海康 NVR 抽取音轨，生成 MP3 连续录音并交由 FunASR-Nano 转写
            </CardDescription>
          </div>
          <CardAction>
            <History className="size-4 text-primary" />
          </CardAction>
        </CardHeader>

        <CardContent className="space-y-4">
          <div className="flex flex-wrap gap-2">
            <Button type="button" variant="secondary" size="sm" onClick={() => applyPreset(30)}>
              最近 30 分钟
            </Button>
            <Button type="button" variant="secondary" size="sm" onClick={() => applyPreset(120)}>
              最近 2 小时
            </Button>
            <Button type="button" variant="secondary" size="sm" onClick={() => applyPreset(0)}>
              今日全天 (08:00-当前)
            </Button>
          </div>

          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
            <DateTimePicker label="开始时间" value={startDt} onValueChange={setStartDt} />
            <DateTimePicker label="结束时间" value={endDt} onValueChange={setEndDt} />
          </div>

          <Input
            label="单通道回溯时长上限（分钟）"
            type="number"
            min={5}
            max={480}
            value={maxMins}
            onChange={setMaxMins}
          />

          <div className="space-y-2">
            <div className="text-xs font-medium text-muted-foreground">选择回溯通道</div>
            <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
              {channels.map((ch) => (
                <div
                  key={ch.channel_id}
                  className="rounded-xl border border-border bg-muted/30 px-2.5 py-2"
                >
                  <Checkbox
                    checked={selectedChannels.includes(ch.channel_id)}
                    onCheckedChange={(checked) => toggleChannel(ch.channel_id, checked)}
                    label={`D${ch.channel_id} ${ch.name}`}
                    className="text-xs"
                  />
                </div>
              ))}
            </div>
          </div>

          <StatefulButton
            state={backfillState}
            loadingText="提交中..."
            successText="已启动"
            errorText="启动失败"
            onClick={handleStartBackfill}
            className="w-full"
          >
            开始回溯录音与识别
          </StatefulButton>

          {jobs.length > 0 && (
            <div className="space-y-2 pt-2">
              <div className="text-xs font-semibold text-muted-foreground">最近回溯任务</div>
              {jobs.slice(0, 5).map((job) => {
                const pct =
                  job.segments_total > 0
                    ? Math.round((job.segments_done / job.segments_total) * 100)
                    : 0;
                const badgeStatus =
                  job.status === "completed"
                    ? "success"
                    : job.status === "failed"
                      ? "danger"
                      : "loading";
                return (
                  <div
                    key={job.id}
                    className="space-y-1 rounded-xl border border-border bg-muted/25 p-3 text-xs"
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-medium">
                        {job.date_str} · 通道 {job.channels.map((c) => `D${c}`).join(", ")}
                      </span>
                      <AnimatedBadge status={badgeStatus} size="sm">
                        {job.status === "completed"
                          ? "已完成"
                          : job.status === "failed"
                            ? "失败"
                            : `处理中 ${pct}%`}
                      </AnimatedBadge>
                    </div>
                    <p className="text-muted-foreground">
                      {job.progress_text} · 新增 {job.transcripts_added} 条对话
                    </p>
                  </div>
                );
              })}
            </div>
          )}
        </CardContent>
      </Card>

      {/* Right: Saved Continuous Audio Recordings */}
      <Card className="min-w-0">
        <CardHeader>
          <div>
            <CardTitle>办公室连续录音库（MP3）</CardTitle>
            <CardDescription>
              自动按 3 分钟分段录制各监听通道音频，支持在线播放、下载与 FunASR 重识别
            </CardDescription>
          </div>
          <CardAction className="flex flex-wrap items-center gap-3">
            <label className="flex cursor-pointer items-center gap-2 text-xs text-muted-foreground">
              <Switch
                checked={onlyWithSpeech}
                onCheckedChange={setOnlyWithSpeech}
                ariaLabel="仅看含对话录音"
              />
              <span>仅看含对话录音</span>
            </label>
            <Select value={filterCh} onValueChange={setFilterCh}>
              <SelectTrigger className="h-8 w-36 rounded-full text-xs">
                <SelectValue placeholder="全部通道" />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="all">全部通道</SelectItem>
                {channels.map((ch) => (
                  <SelectItem key={ch.channel_id} value={String(ch.channel_id)}>
                    D{ch.channel_id} · {ch.name}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          </CardAction>
        </CardHeader>

        <CardContent>
          <div className="max-h-[680px] space-y-3 overflow-y-auto pr-1">
            {visibleRecordings.length === 0 ? (
              <div className="flex flex-col items-center justify-center gap-2 rounded-xl border border-dashed border-border p-10 text-center text-sm text-muted-foreground">
                <AudioLines className="size-6 opacity-60" />
                <span>
                  {onlyWithSpeech
                    ? "当日暂无包含人声对话的录音片段，可关闭「仅看含对话录音」查看全部连续录制文件。"
                    : "当日暂无已落盘连续录音，系统仅在检测到人声说话时自动落盘 MP3，也可通过左侧回溯立即生成。"}
                </span>
              </div>
            ) : (
              visibleRecordings.map((rec) => {
                const txCnt = rec.transcript_count ?? 0;
                return (
                <div
                  key={rec.id}
                  className="space-y-2.5 rounded-xl border border-border bg-muted/25 p-3"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                    <div className="flex flex-wrap items-center gap-2">
                      <AnimatedBadge status="info" size="sm" showIcon={false}>
                        D{rec.channel_id} · {rec.channel_name}
                      </AnimatedBadge>
                      <AnimatedBadge
                        status={rec.source === "live" ? "success" : "neutral"}
                        size="sm"
                        showIcon={false}
                      >
                        {rec.source === "backfill" ? "回溯录制" : "实时录制"}
                      </AnimatedBadge>
                      {txCnt > 0 ? (
                        <AnimatedBadge status="success" size="sm" showIcon={false}>
                          含 {txCnt} 条对话
                        </AnimatedBadge>
                      ) : (
                        <AnimatedBadge status="neutral" size="sm" showIcon={false}>
                          静音片段
                        </AnimatedBadge>
                      )}
                    </div>
                    <span className="text-muted-foreground">
                      {formatTimeShort(rec.start_time)}–{formatTimeShort(rec.end_time)} ·{" "}
                      {Math.round(rec.duration_sec)}s · {formatBytes(rec.size_bytes)}
                    </span>
                  </div>

                  {rec.preview_text && (
                    <p className="truncate rounded-lg bg-muted/40 px-2.5 py-1.5 text-xs text-muted-foreground">
                      「{rec.preview_text}」
                    </p>
                  )}

                  <div className="flex flex-wrap items-center gap-2">
                    <AudioClipPlayer
                      src={rec.stream_url}
                      downloadHref={rec.download_url}
                      label={`D${rec.channel_id}`}
                      durationHint={rec.duration_sec}
                      className="min-w-[200px] flex-1"
                    />
                    {onJumpToVideo && (
                      <Button
                        type="button"
                        variant="secondary"
                        size="sm"
                        onClick={() => onJumpToVideo(rec.channel_id, rec.start_time)}
                        className="shrink-0"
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
                      className="shrink-0"
                    >
                      FunASR 识别
                    </StatefulButton>
                  </div>
                </div>
                );
              })
            )}
          </div>
        </CardContent>
      </Card>
    </div>
  );
}
