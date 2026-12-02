import { History, MessageSquareText, Play } from "lucide-react";
import { useCallback, useEffect, useState } from "react";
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
import { ChannelVideoStudio } from "@/components/office/channel-video-studio";
import {
  formatSecOfDay,
  type ChannelItem,
  type NvrRecordingsResponse,
  type PlaybackJumpTarget,
  type TranscriptMarkerItem,
} from "@/lib/api";
import { cn } from "@/lib/utils";

interface PlaybackPanelProps {
  date: string;
  channels: ChannelItem[];
  jumpTarget: PlaybackJumpTarget | null;
  onToast: (title: string, status?: "info" | "success" | "error") => void;
}

export function PlaybackPanel({
  date,
  channels,
  jumpTarget,
  onToast,
}: PlaybackPanelProps) {
  const [selectedChannelId, setSelectedChannelId] = useState<number>(
    () => jumpTarget?.channelId ?? channels[0]?.channel_id ?? 1,
  );
  const [markers, setMarkers] = useState<TranscriptMarkerItem[]>([]);
  const [activeWallSec, setActiveWallSec] = useState(0);
  const [activeDate, setActiveDate] = useState(jumpTarget?.date || date);
  const [localJump, setLocalJump] = useState<{ date: string; sec: number; nonce: number } | null>(
    () =>
      jumpTarget
        ? { date: jumpTarget.date, sec: jumpTarget.sec, nonce: jumpTarget.nonce }
        : null,
  );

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

  const handlePlaybackSync = useCallback(
    (info: {
      date: string;
      currentWallSec: number;
      data: NvrRecordingsResponse | null;
    }) => {
      setActiveDate(info.date);
      setActiveWallSec(info.currentWallSec);
      if (info.data) {
        setMarkers(info.data.transcript_markers);
      }
    },
    [],
  );

  if (!activeChannel) {
    return (
      <div className="p-6 text-sm text-muted-foreground">暂无可用通道</div>
    );
  }

  return (
    <div className="space-y-4 p-4 md:p-6">
      {/* Channel Selector Strip */}
      <div className="flex flex-wrap items-center gap-2">
        {channels.map((ch) => {
          const active = ch.channel_id === activeChannel.channel_id;
          return (
            <Button
              key={ch.channel_id}
              type="button"
              variant={active ? "primary" : "secondary"}
              size="sm"
              onClick={() => {
                setSelectedChannelId(ch.channel_id);
                setLocalJump(null);
              }}
              className="h-8 rounded-full px-3 text-xs"
            >
              D{ch.channel_id} · {ch.name}
            </Button>
          );
        })}
      </div>

      {/* Main Studio + Speech Events List */}
      <div className="grid grid-cols-1 gap-6 xl:grid-cols-[1.45fr_0.85fr]">
        <Card>
          <CardHeader>
            <div>
              <CardTitle>
                通道 D{activeChannel.channel_id} · {activeChannel.name} 历史监控回放
              </CardTitle>
              <CardDescription>
                直连海康 NVR 硬盘 7×24h 录像（无需额外存储），支持任意时间轴跳转与 30s MP4 片段导出
              </CardDescription>
            </div>
            <CardAction>
              <History className="size-4 text-primary" />
            </CardAction>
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

        <Card>
          <CardHeader>
            <div>
              <CardTitle>该通道对话定位点</CardTitle>
              <CardDescription>
                点击任意一句话即可直接跳转到该对话前 5 秒的监控画面
              </CardDescription>
            </div>
            <CardAction>
              <MessageSquareText className="size-4 text-amber-500" />
            </CardAction>
          </CardHeader>
          <CardContent>
            <div className="max-h-[620px] space-y-2.5 overflow-y-auto pr-1">
              {markers.length === 0 ? (
                <div className="rounded-xl border border-dashed border-border p-8 text-center text-xs text-muted-foreground">
                  所选日期在通道 D{activeChannel.channel_id} 暂无语音转写记录；可直接拖动左侧绿色录像时间轴任意回看画面。
                </div>
              ) : (
                markers.map((m) => {
                  const isNear = Math.abs(activeWallSec - m.start_sec) <= 15;
                  return (
                    <div
                      key={m.id}
                      className={cn(
                        "space-y-1.5 rounded-xl border p-3 text-xs transition-colors",
                        isNear
                          ? "border-primary bg-primary/10"
                          : "border-border bg-muted/25",
                      )}
                    >
                      <div className="flex items-center justify-between gap-2">
                        <AnimatedBadge
                          status={isNear ? "success" : "info"}
                          size="sm"
                          showIcon={false}
                        >
                          {formatSecOfDay(m.start_sec)} · {m.duration_sec.toFixed(1)}s
                        </AnimatedBadge>
                        <Button
                          type="button"
                          variant="secondary"
                          size="sm"
                          onClick={() =>
                            setLocalJump({
                              date: activeDate,
                              sec: Math.max(0, m.start_sec - 5),
                              nonce: Date.now(),
                            })
                          }
                          className="h-7 rounded-lg px-2 text-[11px]"
                        >
                          <Play className="size-3" />
                          从此处回看
                        </Button>
                      </div>
                      <p className="leading-relaxed text-foreground">{m.text}</p>
                    </div>
                  );
                })
              )}
            </div>
          </CardContent>
        </Card>
      </div>
    </div>
  );
}
