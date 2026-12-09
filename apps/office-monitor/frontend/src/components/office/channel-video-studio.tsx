import {
  ChevronLeft,
  ChevronRight,
  Download,
  History,
  Maximize2,
  Pause,
  Play,
  Radio,
  RefreshCw,
  SkipForward,
  Volume2,
  VolumeX,
} from "lucide-react";
import { memo, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { AnimatedBadge } from "@/components/motion/animated-badge";
import { Button, ButtonLink } from "@/components/motion/button/base";
import { Input } from "@/components/motion/input";
import { InlineSlider } from "@/components/motion/range-slider-inline";
import { Tabs, TabsList, TabsTrigger } from "@/components/motion/tabs";
import { TextShimmer } from "@/components/motion/text-shimmer";
import { DetectionBoxesOverlay } from "@/components/office/detection-overlay";
import {
  Fmp4VideoPlayer,
  type VideoPlayerStatus,
} from "@/components/office/fmp4-video-player";
import {
  api,
  buildLocalIso,
  channelLabel,
  formatBytes,
  formatSecOfDay,
  parseHhmmssToSec,
  type ChannelItem,
  type NvrRecordingsResponse,
  type NvrSegmentItem,
  type TranscriptMarkerItem,
} from "@/lib/api";
import { cn } from "@/lib/utils";

const CHUNK_DURATION_SEC = 600;
const HOUR_TICKS = [0, 4, 8, 12, 16, 20, 24];

const NO_SEGMENTS: NvrSegmentItem[] = [];
const NO_MARKERS: TranscriptMarkerItem[] = [];

/**
 * Static layers of the 24h timeline (recorded spans, future mask, speech
 * markers). Memoized so the per-second playhead update leaves them alone.
 */
const TimelineMarks = memo(function TimelineMarks({
  segments,
  markers,
  nowSec,
  onSeekMarker,
}: {
  segments: NvrSegmentItem[];
  markers: TranscriptMarkerItem[];
  /** Seconds of the day already elapsed when browsing today, otherwise null. */
  nowSec: number | null;
  onSeekMarker: (startSec: number) => void;
}) {
  return (
    <>
      {/* Recorded video segments */}
      {segments.map((seg, i) => {
        const leftPct = (seg.start_sec / 86400) * 100;
        const widthPct = Math.max(0.4, ((seg.end_sec - seg.start_sec) / 86400) * 100);
        return (
          <div
            key={i}
            title={`录像 ${formatSecOfDay(seg.start_sec)} - ${formatSecOfDay(seg.end_sec)} (${formatBytes(seg.size_bytes)})`}
            style={{ left: `${leftPct}%`, width: `${widthPct}%` }}
            className="absolute inset-y-1.5 rounded-xs bg-success/50 transition-colors hover:bg-success/70"
          />
        );
      })}

      {/* Future / unrecorded mask for today */}
      {nowSec !== null && nowSec < 86400 && (
        <div
          style={{
            left: `${(nowSec / 86400) * 100}%`,
            width: `${((86400 - nowSec) / 86400) * 100}%`,
          }}
          className="pointer-events-none absolute inset-y-0 bg-muted-foreground/10"
        />
      )}

      {/* Transcript speech markers */}
      {markers.map((m) => (
        <button
          key={m.id}
          type="button"
          title={`${formatSecOfDay(m.start_sec)}：${m.text}`}
          aria-label={`跳转到 ${formatSecOfDay(m.start_sec)} 的对话`}
          onClick={(e) => {
            e.stopPropagation();
            onSeekMarker(m.start_sec);
          }}
          style={{ left: `${(m.start_sec / 86400) * 100}%` }}
          className="absolute top-1 z-10 h-3 w-1.5 -translate-x-1/2 rounded-full bg-warning shadow-sm transition-transform hover:scale-150"
        />
      ))}
    </>
  );
});

interface ChannelVideoStudioProps {
  channel: ChannelItem;
  defaultDate: string;
  initialMode?: "live" | "playback";
  jumpRequest?: { date: string; sec: number; nonce: number } | null;
  showBoxes?: boolean;
  posterUrl?: string;
  onPlaybackSync?: (info: {
    date: string;
    currentWallSec: number;
    data: NvrRecordingsResponse | null;
  }) => void;
  onToast: (title: string, status?: "info" | "success" | "error") => void;
}

export function ChannelVideoStudio({
  channel,
  defaultDate,
  initialMode = "live",
  jumpRequest,
  showBoxes = false,
  posterUrl,
  onPlaybackSync,
  onToast,
}: ChannelVideoStudioProps) {
  const playerBoxRef = useRef<HTMLDivElement | null>(null);
  const debounceSeekRef = useRef<number | null>(null);
  const lastDragAtRef = useRef<number>(0);

  const [mode, setMode] = useState<"live" | "playback">(initialMode);
  const [quality, setQuality] = useState<"sd" | "hd">(initialMode === "live" ? "hd" : "sd");
  const [audioOn, setAudioOn] = useState(true);
  const [playerStatus, setPlayerStatus] = useState<VideoPlayerStatus>("connecting");
  const [reloadKey, setReloadKey] = useState(0);

  // Playback state
  const [playbackDate, setPlaybackDate] = useState(jumpRequest?.date || defaultDate);
  const [recData, setRecData] = useState<NvrRecordingsResponse | null>(null);
  const [loadingRecs, setLoadingRecs] = useState(false);
  const [committedStartSec, setCommittedStartSec] = useState<number>(() =>
    jumpRequest ? Math.max(0, jumpRequest.sec) : 0,
  );
  const [videoOffsetSec, setVideoOffsetSec] = useState(0);
  // The <video> fires timeupdate ~4x/s; only whole-second changes re-render.
  const videoOffsetRef = useRef(videoOffsetSec);
  videoOffsetRef.current = videoOffsetSec;
  const [sliderDraftSec, setSliderDraftSec] = useState(committedStartSec);
  const [playbackPaused, setPlaybackPaused] = useState(false);
  const [jumpInput, setJumpInput] = useState(() => formatSecOfDay(committedStartSec));
  const [hasExplicitSeek, setHasExplicitSeek] = useState(Boolean(jumpRequest));

  useEffect(() => {
    setMode(initialMode);
  }, [initialMode]);

  useEffect(() => {
    if (!jumpRequest) return;
    setMode("playback");
    setPlaybackDate(jumpRequest.date);
    if (jumpRequest.sec < 0) {
      setHasExplicitSeek(false);
      setVideoOffsetSec(0);
      setPlaybackPaused(false);
      setReloadKey((k) => k + 1);
      return;
    }
    setHasExplicitSeek(true);
    const targetSec = Math.max(0, Math.min(86385, Math.floor(jumpRequest.sec)));
    setCommittedStartSec(targetSec);
    setSliderDraftSec(targetSec);
    setJumpInput(formatSecOfDay(targetSec));
    setVideoOffsetSec(0);
    setPlaybackPaused(false);
    setReloadKey((k) => k + 1);
  }, [jumpRequest]);

  // Reset default start position when switching channel without an explicit pending jump
  const prevChannelRef = useRef(channel.channel_id);
  useEffect(() => {
    if (prevChannelRef.current !== channel.channel_id) {
      prevChannelRef.current = channel.channel_id;
      if (!jumpRequest) {
        setHasExplicitSeek(false);
      }
      setVideoOffsetSec(0);
      setPlaybackPaused(false);
    }
  }, [channel.channel_id, jumpRequest]);

  useEffect(() => {
    if (mode !== "playback" || !playbackDate) return;
    let cancelled = false;
    setLoadingRecs(true);
    api
      .nvrRecordings(channel.channel_id, playbackDate)
      .then((res) => {
        if (cancelled) return;
        setRecData(res);
        if (!hasExplicitSeek) {
          const lastSeg = res.segments[res.segments.length - 1];
          const fallbackEnd = lastSeg ? lastSeg.end_sec : res.now_sec;
          const autoStart = Math.max(0, fallbackEnd - 300);
          setCommittedStartSec(autoStart);
          setSliderDraftSec(autoStart);
          setJumpInput(formatSecOfDay(autoStart));
          setVideoOffsetSec(0);
        }
      })
      .catch((err) => {
        if (!cancelled) {
          onToast(err instanceof Error ? err.message : "查询 NVR 录像索引失败", "error");
        }
      })
      .finally(() => {
        if (!cancelled) setLoadingRecs(false);
      });
    return () => {
      cancelled = true;
    };
  }, [channel.channel_id, mode, playbackDate, hasExplicitSeek, onToast]);

  const maxDaySec = useMemo(() => {
    if (!recData) return 86390;
    return recData.is_today ? Math.max(60, recData.now_sec - 5) : 86390;
  }, [recData]);

  const currentWallSec = useMemo(
    () => Math.max(0, Math.min(86399, committedStartSec + Math.floor(videoOffsetSec))),
    [committedStartSec, videoOffsetSec],
  );

  useEffect(() => {
    if (mode === "playback") {
      onPlaybackSync?.({ date: playbackDate, currentWallSec, data: recData });
    }
  }, [mode, playbackDate, currentWallSec, recData, onPlaybackSync]);

  useEffect(() => {
    if (Date.now() - lastDragAtRef.current > 650) {
      setSliderDraftSec(currentWallSec);
    }
  }, [currentWallSec]);

  useEffect(() => {
    return () => {
      if (debounceSeekRef.current !== null) window.clearTimeout(debounceSeekRef.current);
    };
  }, []);

  const commitSeek = useCallback(
    (targetSec: number) => {
      const clamped = Math.max(0, Math.min(maxDaySec, Math.floor(targetSec)));
      setHasExplicitSeek(true);
      setCommittedStartSec(clamped);
      setSliderDraftSec(clamped);
      setJumpInput(formatSecOfDay(clamped));
      setVideoOffsetSec(0);
      setPlaybackPaused(false);
      setReloadKey((k) => k + 1);
    },
    [maxDaySec],
  );

  const commitSeekRef = useRef(commitSeek);
  commitSeekRef.current = commitSeek;
  const handleSeekMarker = useCallback((startSec: number) => {
    commitSeekRef.current(Math.max(0, startSec - 5));
  }, []);

  const handleSliderChange = (nextVal: number) => {
    lastDragAtRef.current = Date.now();
    const clamped = Math.max(0, Math.min(maxDaySec, Math.round(nextVal)));
    setSliderDraftSec(clamped);
    setJumpInput(formatSecOfDay(clamped));
    if (debounceSeekRef.current !== null) window.clearTimeout(debounceSeekRef.current);
    debounceSeekRef.current = window.setTimeout(() => {
      commitSeek(clamped);
    }, 350);
  };

  const handleManualJump = () => {
    const parsed = parseHhmmssToSec(jumpInput);
    if (parsed === null) {
      onToast("请输入有效时间格式，如 10:25:00", "error");
      return;
    }
    commitSeek(parsed);
  };

  const handleJumpLatest = () => {
    if (recData?.segments.length) {
      const lastEnd = recData.segments[recData.segments.length - 1].end_sec;
      commitSeek(Math.max(0, lastEnd - 120));
      return;
    }
    commitSeek(Math.max(0, maxDaySec - 120));
  };

  const handleTimelineClick = (e: React.MouseEvent<HTMLDivElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    if (!rect.width) return;
    const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    commitSeek(Math.round(ratio * 86400));
  };

  const handleTimelineKeyDown = (e: React.KeyboardEvent<HTMLDivElement>) => {
    const delta =
      e.key === "ArrowLeft" ? -30 : e.key === "ArrowRight" ? 30 : e.key === "PageDown" ? -300 : e.key === "PageUp" ? 300 : 0;
    if (!delta) return;
    e.preventDefault();
    commitSeek(currentWallSec + delta);
  };

  const handleToggleFullscreen = () => {
    const el = playerBoxRef.current;
    if (!el) return;
    if (document.fullscreenElement) {
      document.exitFullscreen().catch(() => {});
    } else {
      el.requestFullscreen?.().catch(() => {});
    }
  };

  const liveSrc = useMemo(() => {
    const liveQ = quality === "hd" ? "hd" : "grid";
    return `/api/channels/${channel.channel_id}/live.mp4?quality=${liveQ}&audio=${audioOn ? 1 : 0}`;
  }, [channel.channel_id, quality, audioOn]);

  const playbackSrc = useMemo(() => {
    const startIso = buildLocalIso(playbackDate, committedStartSec);
    return `/api/channels/${channel.channel_id}/playback.mp4?start=${encodeURIComponent(startIso)}&duration=${CHUNK_DURATION_SEC}&quality=${quality}&audio=${audioOn ? 1 : 0}`;
  }, [channel.channel_id, playbackDate, committedStartSec, quality, audioOn]);

  const clipDownloadUrl = useMemo(() => {
    const startIso = buildLocalIso(playbackDate, currentWallSec);
    return `/api/channels/${channel.channel_id}/playback/clip.mp4?start=${encodeURIComponent(startIso)}&duration=30&quality=${quality}`;
  }, [channel.channel_id, playbackDate, currentWallSec, quality]);

  const segments = recData?.segments ?? NO_SEGMENTS;
  const markers = recData?.transcript_markers ?? NO_MARKERS;
  const timelineNowSec = recData?.is_today ? recData.now_sec : null;

  const label = channelLabel(channel.channel_id, channel.name);
  const statusText =
    mode === "live"
      ? playerStatus === "playing"
        ? "实时直播中"
        : playerStatus === "connecting"
          ? "接入中"
          : "连接异常"
      : playbackPaused
        ? "已暂停"
        : playerStatus === "playing"
          ? `回放中 ${formatSecOfDay(currentWallSec)}`
          : playerStatus === "connecting"
            ? "定位录像中"
            : "录像就绪";

  return (
    <div className="flex flex-col gap-3">
      {/* Mode + state on the left, stream options on the right */}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex min-w-0 flex-wrap items-center gap-2">
          <Tabs
            value={mode}
            onValueChange={(v) => {
              const nextMode = v === "playback" ? "playback" : "live";
              setMode(nextMode);
              setVideoOffsetSec(0);
              setPlaybackPaused(false);
            }}
            variant="segment"
          >
            <TabsList aria-label="视频模式" wrapperClassName="w-auto">
              <TabsTrigger value="live" icon={<Radio className="size-3.5" />} className="h-7 gap-1.5 px-3 py-0 text-xs">
                实时视频
              </TabsTrigger>
              <TabsTrigger value="playback" icon={<History className="size-3.5" />} className="h-7 gap-1.5 px-3 py-0 text-xs">
                历史回溯
              </TabsTrigger>
            </TabsList>
          </Tabs>

          <AnimatedBadge
            status={
              playerStatus === "playing"
                ? "success"
                : playerStatus === "error"
                  ? "danger"
                  : "loading"
            }
            size="sm"
            className="tabular-nums"
            // Keyed on the state, not the text: the per-second clock updates in
            // place instead of replaying the roll animation every second.
            contentKey={mode === "live" ? `live-${playerStatus}` : playbackPaused ? "paused" : `pb-${playerStatus}`}
          >
            {statusText}
          </AnimatedBadge>
        </div>

        <div role="group" aria-label="播放选项" className="flex items-center gap-1">
          <Button
            type="button"
            variant="secondary"
            size="sm"
            aria-pressed={quality === "hd"}
            title={quality === "hd" ? "当前高清 720p+，点击切换为标清省流" : "当前标清省流，点击切换为高清 720p+"}
            onClick={() => setQuality((q) => (q === "hd" ? "sd" : "hd"))}
            className="h-8 rounded-lg px-2.5"
          >
            <span className={cn("text-[10px] font-bold", quality === "hd" ? "text-primary" : "text-muted-foreground")}>
              {quality === "hd" ? "HD" : "SD"}
            </span>
            {quality === "hd" ? "高清" : "标清"}
          </Button>
          <Button
            type="button"
            variant="secondary"
            size="sm"
            aria-pressed={audioOn}
            title={audioOn ? "点击静音" : "点击开启声音"}
            onClick={() => setAudioOn((v) => !v)}
            className="h-8 rounded-lg px-2.5"
          >
            {audioOn ? <Volume2 className="size-3.5" /> : <VolumeX className="size-3.5" />}
            {audioOn ? "声音" : "静音"}
          </Button>
          <Button
            type="button"
            variant="secondary"
            size="icon"
            aria-label="重连视频流"
            title="重连视频流"
            onClick={() => setReloadKey((k) => k + 1)}
          >
            <RefreshCw className="size-3.5" />
          </Button>
          <Button
            type="button"
            variant="secondary"
            size="icon"
            aria-label="全屏播放"
            title="全屏播放"
            onClick={handleToggleFullscreen}
          >
            <Maximize2 className="size-3.5" />
          </Button>
        </div>
      </div>

      {/* Video Surface */}
      <div ref={playerBoxRef} className="relative aspect-video w-full overflow-hidden rounded-xl bg-black">
        {(mode === "live" || hasExplicitSeek || recData !== null) && (
          <Fmp4VideoPlayer
            src={mode === "live" ? liveSrc : playbackSrc}
            mode={mode}
            hasAudio={audioOn}
            muted={!audioOn}
            paused={mode === "playback" && playbackPaused}
            poster={mode === "live" ? posterUrl : undefined}
            reloadKey={reloadKey}
            className="h-full w-full"
            videoClassName="object-contain"
            onStatusChange={setPlayerStatus}
            onTimeUpdate={(sec) => {
              if (mode !== "playback") return;
              const whole = Math.floor(sec);
              if (whole !== videoOffsetRef.current) {
                videoOffsetRef.current = whole;
                setVideoOffsetSec(whole);
              }
            }}
            onEnded={() => {
              if (mode === "playback") {
                const nextChunk = committedStartSec + CHUNK_DURATION_SEC;
                if (nextChunk < maxDaySec - 5) {
                  commitSeek(nextChunk);
                }
              }
            }}
          />
        )}

        {mode === "live" && (
          <DetectionBoxesOverlay
            boxes={channel.boxes}
            ignoredBoxes={channel.ignored_boxes}
            visible={showBoxes}
          />
        )}

        <div className="pointer-events-none absolute inset-x-2.5 top-2.5 flex flex-wrap items-center gap-1.5">
          <span
            className="max-w-full truncate rounded-md bg-background/85 px-2 py-0.5 text-xs font-semibold text-foreground shadow-sm backdrop-blur-sm"
            title={label}
          >
            {label}
          </span>
          {mode === "playback" && (
            <span className="rounded-md bg-primary px-2 py-0.5 font-mono text-xs font-semibold text-primary-foreground tabular-nums shadow-sm">
              {playbackDate} {formatSecOfDay(currentWallSec)}
            </span>
          )}
        </div>
      </div>

      {/* Historical Playback Controls & 24h Visual Timeline */}
      {mode === "playback" && (
        <div className="flex flex-col gap-3 rounded-xl bg-muted p-2 sm:p-3">
          <div className="flex flex-wrap items-center gap-2">
            <div role="group" aria-label="日期与时间定位" className="flex flex-wrap items-center gap-1 rounded-lg bg-background p-1">
              <Input
                aria-label="回溯录像日期"
                type="date"
                value={playbackDate}
                onChange={(nextDate) => {
                  if (!nextDate) return;
                  setPlaybackDate(nextDate);
                  setHasExplicitSeek(false);
                }}
                className="w-44"
                classNames={{ field: "h-8 rounded-md px-2 text-xs tabular-nums" }}
              />
              <Input
                aria-label="跳转到指定时刻"
                placeholder="HH:MM:SS"
                value={jumpInput}
                onChange={setJumpInput}
                onKeyDown={(e) => {
                  if (e.key === "Enter") {
                    e.preventDefault();
                    handleManualJump();
                  }
                }}
                className="w-32"
                classNames={{ field: "h-8 rounded-md px-2 font-mono text-xs tabular-nums" }}
              />
              <Button
                type="button"
                variant="secondary"
                size="sm"
                onClick={handleManualJump}
                title="跳转到输入的时刻"
                className="h-8 rounded-md px-2.5"
              >
                跳转
              </Button>
            </div>

            <div role="group" aria-label="步进与播放" className="flex flex-wrap items-center gap-1 rounded-lg bg-background p-1">
              <Button
                type="button"
                variant="ghost"
                size="sm"
                aria-label="后退 5 分钟"
                onClick={() => commitSeek(currentWallSec - 300)}
                className="h-8 rounded-md px-1.5 tabular-nums"
              >
                -5分
              </Button>
              <Button
                type="button"
                variant="ghost"
                size="sm"
                aria-label="后退 30 秒"
                onClick={() => commitSeek(currentWallSec - 30)}
                className="h-8 gap-0.5 rounded-md px-1.5 tabular-nums"
              >
                <ChevronLeft className="size-3.5" />
                30s
              </Button>
              <Button
                type="button"
                variant="primary"
                size="sm"
                onClick={() => setPlaybackPaused((p) => !p)}
                className="h-8 rounded-md px-2.5"
              >
                {playbackPaused ? <Play className="size-3.5" /> : <Pause className="size-3.5" />}
                {playbackPaused ? "继续" : "暂停"}
              </Button>
              <Button
                type="button"
                variant="ghost"
                size="sm"
                aria-label="前进 30 秒"
                onClick={() => commitSeek(currentWallSec + 30)}
                className="h-8 gap-0.5 rounded-md px-1.5 tabular-nums"
              >
                30s
                <ChevronRight className="size-3.5" />
              </Button>
              <Button
                type="button"
                variant="ghost"
                size="sm"
                aria-label="前进 5 分钟"
                onClick={() => commitSeek(currentWallSec + 300)}
                className="h-8 rounded-md px-1.5 tabular-nums"
              >
                +5分
              </Button>
              <Button
                type="button"
                variant="ghost"
                size="sm"
                aria-label="跳到最新录像"
                title="跳到最新录像"
                onClick={handleJumpLatest}
                className="h-8 min-w-8 rounded-md px-2"
              >
                <SkipForward className="size-3.5" />
                <span className="hidden sm:inline">最新</span>
              </Button>
            </div>

            <div role="group" aria-label="导出" className="ml-auto flex items-center rounded-lg bg-background p-1">
              <ButtonLink
                href={clipDownloadUrl}
                download
                variant="ghost"
                size="sm"
                title="下载当前时刻起 30 秒 MP4 片段"
                className="h-8 rounded-md px-2.5"
              >
                <Download className="size-3.5" />
                下载 30s 片段
              </ButtonLink>
            </div>
          </div>

          {/* 24h NVR Recording Coverage + FunASR Speech Markers Bar */}
          <div className="flex flex-col gap-1.5">
            <div className="flex flex-wrap items-center justify-between gap-x-4 gap-y-1 text-[11px] text-muted-foreground">
              {loadingRecs ? (
                <TextShimmer>正在索引 NVR 录像…</TextShimmer>
              ) : (
                <span className="tabular-nums">
                  全天录像 {segments.length} 段{markers.length > 0 ? ` · 对话 ${markers.length} 处` : ""}
                </span>
              )}
              <span className="flex items-center gap-3">
                <span className="inline-flex items-center gap-1">
                  <span className="inline-block h-2 w-3 rounded-xs bg-success/60" />
                  已有录像
                </span>
                <span className="inline-flex items-center gap-1">
                  <span className="inline-block h-2.5 w-1.5 rounded-full bg-warning" />
                  对话节点
                </span>
                <span className="inline-flex items-center gap-1">
                  <span className="inline-block h-2.5 w-0.5 bg-foreground" />
                  当前位置
                </span>
              </span>
            </div>

            <div
              role="slider"
              tabIndex={0}
              aria-label="24 小时录像时间轴"
              aria-valuemin={0}
              aria-valuemax={86400}
              aria-valuenow={currentWallSec}
              aria-valuetext={formatSecOfDay(currentWallSec)}
              onClick={handleTimelineClick}
              onKeyDown={handleTimelineKeyDown}
              className="relative h-9 w-full cursor-pointer overflow-hidden rounded-lg bg-background outline-none focus-visible:ring-2 focus-visible:ring-ring"
            >
              {HOUR_TICKS.slice(1, -1).map((h) => (
                <span
                  key={h}
                  aria-hidden
                  style={{ left: `${(h / 24) * 100}%` }}
                  className="pointer-events-none absolute inset-y-0 w-px bg-border"
                />
              ))}
              <TimelineMarks
                segments={segments}
                markers={markers}
                nowSec={timelineNowSec}
                onSeekMarker={handleSeekMarker}
              />

              {/* Playhead needle */}
              <div
                style={{ left: `${(currentWallSec / 86400) * 100}%` }}
                className="pointer-events-none absolute inset-y-0 z-20 w-0.5 -translate-x-1/2 bg-foreground"
              />
            </div>

            {/* Labels sit on the same percentage stops as the bar's hour lines. */}
            <div aria-hidden className="relative h-3.5 font-mono text-[10px] leading-none text-muted-foreground tabular-nums">
              {HOUR_TICKS.map((h, i) => (
                <span
                  key={h}
                  style={{ left: `${(h / 24) * 100}%` }}
                  className={cn(
                    "absolute top-0",
                    i === 0 ? "" : i === HOUR_TICKS.length - 1 ? "-translate-x-full" : "-translate-x-1/2",
                  )}
                >
                  {String(h).padStart(2, "0")}:00
                </span>
              ))}
            </div>
          </div>

          {/* Fine scrubber */}
          <InlineSlider
            label="精细拖动"
            min={0}
            max={maxDaySec}
            step={10}
            value={Math.min(sliderDraftSec, maxDaySec)}
            onValueChange={handleSliderChange}
            format={(v) => formatSecOfDay(v)}
            showTicks={false}
            className="bg-background"
          />
        </div>
      )}
    </div>
  );
}
