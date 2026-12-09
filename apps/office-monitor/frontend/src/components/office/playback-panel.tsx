import { MessageSquareText, Play, VideoOff } from "lucide-react";
import { memo, useCallback, useEffect, useRef, useState } from "react";
import { AnimatedBadge } from "@/components/motion/animated-badge";
import { Button } from "@/components/motion/button/base";
import {
  Card,
  CardAction,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/motion/card";
import { Tabs, TabsList, TabsTrigger } from "@/components/motion/tabs";
import { ChannelVideoStudio } from "@/components/office/channel-video-studio";
import {
  channelLabel,
  formatSecOfDay,
  type ChannelItem,
  type NvrRecordingsResponse,
  type PlaybackJumpTarget,
  type TranscriptMarkerItem,
} from "@/lib/api";
import { cn } from "@/lib/utils";

/** A marker stays highlighted from this long before it until this long after it ends. */
const MARKER_NEAR_SEC = 15;
const NO_MARKERS: TranscriptMarkerItem[] = [];

interface PlaybackPanelProps {
  date: string;
  channels: ChannelItem[];
  jumpTarget: PlaybackJumpTarget | null;
  onToast: (title: string, status?: "info" | "success" | "error") => void;
}

/** Index of the marker being played (markers sorted by start_sec), or -1. */
function findActiveMarker(markers: TranscriptMarkerItem[], wallSec: number): number {
  // Last marker whose window has started: start_sec - NEAR <= wallSec.
  let lo = 0;
  let hi = markers.length - 1;
  let idx = -1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    if (markers[mid].start_sec - MARKER_NEAR_SEC <= wallSec) {
      idx = mid;
      lo = mid + 1;
    } else {
      hi = mid - 1;
    }
  }
  if (idx < 0) return -1;
  const m = markers[idx];
  return wallSec <= m.start_sec + Math.max(0, m.duration_sec) + MARKER_NEAR_SEC ? idx : -1;
}

const MarkerRow = memo(function MarkerRow({
  startSec,
  durationSec,
  text,
  active,
  onReplay,
}: {
  startSec: number;
  durationSec: number;
  text: string;
  active: boolean;
  onReplay: (startSec: number) => void;
}) {
  const time = formatSecOfDay(startSec);
  return (
    <li
      aria-current={active || undefined}
      className={cn(
        "flex items-start gap-2.5 rounded-lg px-2.5 py-2 transition-colors [contain-intrinsic-size:auto_56px] [content-visibility:auto]",
        active ? "bg-primary/10" : "hover:bg-muted",
      )}
    >
      <AnimatedBadge
        status={active ? "success" : "neutral"}
        size="sm"
        showIcon={false}
        title={`时长 ${durationSec.toFixed(1)}s`}
        className="shrink-0 font-mono tabular-nums"
      >
        {time}
      </AnimatedBadge>
      <p className="line-clamp-2 min-w-0 flex-1 pt-0.5 text-xs leading-5 text-foreground" title={text}>
        {text}
      </p>
      <Button
        type="button"
        variant="ghost"
        size="sm"
        aria-label={`从 ${time} 前 5 秒回看`}
        onClick={() => onReplay(startSec)}
        className="h-6 shrink-0 gap-1 rounded-md px-2 text-[11px]"
      >
        <Play className="size-3" />
        回看
      </Button>
    </li>
  );
});

export function PlaybackPanel({
  date,
  channels,
  jumpTarget,
  onToast,
}: PlaybackPanelProps) {
  const [selectedChannelId, setSelectedChannelId] = useState<number>(
    () => jumpTarget?.channelId ?? channels[0]?.channel_id ?? 1,
  );
  // Sorted by start_sec; the binary search below depends on it.
  const [markers, setMarkers] = useState<TranscriptMarkerItem[]>(NO_MARKERS);
  const [activeMarkerIdx, setActiveMarkerIdx] = useState(-1);
  const [activeDate, setActiveDate] = useState(jumpTarget?.date || date);
  const [localJump, setLocalJump] = useState<{ date: string; sec: number; nonce: number } | null>(
    () =>
      jumpTarget
        ? { date: jumpTarget.date, sec: jumpTarget.sec, nonce: jumpTarget.nonce }
        : null,
  );
  const markersSourceRef = useRef<TranscriptMarkerItem[] | null>(null);
  const sortedMarkersRef = useRef<TranscriptMarkerItem[]>(NO_MARKERS);
  const activeDateRef = useRef(activeDate);
  activeDateRef.current = activeDate;

  useEffect(() => {
    if (!jumpTarget) return;
    setSelectedChannelId(jumpTarget.channelId);
    setLocalJump({
      date: jumpTarget.date,
      sec: jumpTarget.sec,
      nonce: jumpTarget.nonce,
    });
  }, [jumpTarget]);

  const activeChannel =
    channels.find((c) => c.channel_id === selectedChannelId) ?? channels[0];

  // Called about once per second while playing. Only a change of the active
  // marker index (or of the marker data) reaches React state.
  const handlePlaybackSync = useCallback(
    (info: {
      date: string;
      currentWallSec: number;
      data: NvrRecordingsResponse | null;
    }) => {
      setActiveDate(info.date);
      if (info.data && info.data.transcript_markers !== markersSourceRef.current) {
        markersSourceRef.current = info.data.transcript_markers;
        const sorted = [...info.data.transcript_markers].sort((a, b) => a.start_sec - b.start_sec);
        sortedMarkersRef.current = sorted;
        setMarkers(sorted);
      }
      setActiveMarkerIdx(findActiveMarker(sortedMarkersRef.current, info.currentWallSec));
    },
    [],
  );

  const handleReplay = useCallback((startSec: number) => {
    setLocalJump({
      date: activeDateRef.current,
      sec: Math.max(0, startSec - 5),
      nonce: Date.now(),
    });
  }, []);

  if (!activeChannel) {
    return (
      <div className="flex flex-col gap-5 p-4 md:p-6">
        <div className="flex flex-col items-center justify-center gap-2 rounded-2xl bg-muted px-6 py-16 text-center text-sm text-muted-foreground">
          <VideoOff className="size-6" />
          <span>暂无可用通道，NVR 通道同步完成后即可在此回放录像</span>
        </div>
      </div>
    );
  }

  const activeLabel = channelLabel(activeChannel.channel_id, activeChannel.name);

  return (
    <div className="flex flex-col gap-5 p-4 md:p-6">
      <Tabs
        value={String(activeChannel.channel_id)}
        onValueChange={(v) => {
          setSelectedChannelId(Number(v));
          setLocalJump(null);
        }}
        variant="pill"
      >
        <TabsList aria-label="选择回放通道" wrapperClassName="w-fit">
          {channels.map((ch) => {
            const chLabel = channelLabel(ch.channel_id, ch.name);
            return (
              <TabsTrigger
                key={ch.channel_id}
                value={String(ch.channel_id)}
                title={chLabel}
                className="h-7 max-w-[12rem] px-3 py-0 text-xs"
              >
                <span className="truncate">{chLabel}</span>
              </TabsTrigger>
            );
          })}
        </TabsList>
      </Tabs>

      <div className="grid grid-cols-1 gap-5 xl:grid-cols-[minmax(0,1.6fr)_minmax(18rem,1fr)]">
        <Card size="compact" className="min-w-0">
          <CardHeader>
            <CardTitle as="h2" className="truncate" title={`${activeLabel} 历史回放`}>
              {activeLabel} 历史回放
            </CardTitle>
            <CardDescription className="text-xs">
              直连海康 NVR 7×24h 录像，支持任意时间轴跳转与 30s MP4 片段导出
            </CardDescription>
          </CardHeader>
          <CardContent>
            <ChannelVideoStudio
              channel={activeChannel}
              defaultDate={date}
              initialMode="playback"
              jumpRequest={localJump}
              onPlaybackSync={handlePlaybackSync}
              onToast={onToast}
            />
          </CardContent>
        </Card>

        {/* On xl the list is sized by the player card's row and scrolls on its own. */}
        <Card size="compact" className="min-w-0">
          <CardHeader>
            <CardTitle as="h2">该通道对话定位点</CardTitle>
            <CardDescription className="text-xs">点击「回看」跳转到该句前 5 秒的监控画面</CardDescription>
            <CardAction>
              <AnimatedBadge status={markers.length > 0 ? "info" : "neutral"} size="sm" showIcon={false} className="tabular-nums">
                {markers.length} 条
              </AnimatedBadge>
            </CardAction>
          </CardHeader>
          <CardContent className="max-h-[28rem] overflow-y-auto overscroll-contain px-2 xl:h-0 xl:max-h-none xl:min-h-0 xl:flex-1">
            {markers.length === 0 ? (
              <div className="flex h-full min-h-40 flex-col items-center justify-center gap-2 rounded-xl bg-muted px-4 py-8 text-center text-xs text-muted-foreground">
                <MessageSquareText className="size-5" />
                <span>所选日期该通道暂无语音转写，可拖动左侧录像时间轴任意回看画面</span>
              </div>
            ) : (
              <ul aria-label={`${activeLabel} 对话定位点`} className="flex flex-col gap-0.5">
                {markers.map((m, idx) => (
                  <MarkerRow
                    key={m.id}
                    startSec={m.start_sec}
                    durationSec={m.duration_sec}
                    text={m.text}
                    active={idx === activeMarkerIdx}
                    onReplay={handleReplay}
                  />
                ))}
              </ul>
            )}
          </CardContent>
        </Card>
      </div>
    </div>
  );
}
