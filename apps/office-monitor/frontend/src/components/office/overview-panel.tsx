import { Camera, Expand, History, Radio, Save, SlidersHorizontal, Users, Volume2 } from "lucide-react";
import { memo, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { LineChart, type LineChartSeries } from "@/components/charts/line-chart";
import { AnimatedBadge } from "@/components/motion/animated-badge";
import { AnimatedNumber } from "@/components/motion/animated-number";
import { Button } from "@/components/motion/button/base";
import {
  Card,
  CardAction,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/motion/card";
import {
  CenterMorphModal,
  CenterMorphModalContent,
} from "@/components/motion/center-morph-modal";
import { Input } from "@/components/motion/input";
import { Switch } from "@/components/motion/switch";
import { Tabs, TabsList, TabsTrigger } from "@/components/motion/tabs";
import { ChannelVideoStudio } from "@/components/office/channel-video-studio";
import { DetectionBoxesOverlay } from "@/components/office/detection-overlay";
import { Fmp4VideoPlayer } from "@/components/office/fmp4-video-player";
import { IgnoreZoneEditor } from "@/components/office/ignore-zone-editor";
import {
  api,
  formatTimeShort,
  type ChannelItem,
  type DashboardData,
  type OccupancySample,
} from "@/lib/api";

/** Each live tile is an MSE decoder plus a server-side transcode; keep the wall bounded. */
const MAX_LIVE_PLAYERS = 4;
const CHART_MAX_POINTS = 80;

type ZonePerson = { person_id: number; name: string };
type ToastFn = (title: string, status?: "info" | "success" | "error") => void;

const NO_ZONE_PERSONS: ZonePerson[] = [];
const NO_LIVE_IDS: number[] = [];

interface OverviewPanelProps {
  dashboard: DashboardData;
  onChannelUpdated: (channel: ChannelItem) => void;
  onJumpToPlayback: (channelId: number) => void;
  onToast: ToastFn;
}

function snapshotUrl(channel: ChannelItem): string {
  // Cache-bust per detection sample so unchanged channels keep their decoded image.
  return `/api/channels/${channel.channel_id}/snapshot.jpg?t=${encodeURIComponent(channel.sampled_at || "0")}`;
}

const formatPeople = (v: number) => `${Math.round(v)} 人`;
const formatTickInt = (v: number) => `${Math.round(v)}`;

const OccupancyTrend = memo(function OccupancyTrend({ history }: { history: OccupancySample[] }) {
  const last = history[history.length - 1];
  // Keyed on the tail sample: identical data keeps the same series/categories
  // identities so the chart's springs do not restart.
  const chartData = useMemo(() => {
    const step = history.length > CHART_MAX_POINTS ? Math.ceil(history.length / CHART_MAX_POINTS) : 1;
    const sampled = history.filter((_, idx) => idx % step === 0 || idx === history.length - 1);
    const categories = sampled.map((s) => formatTimeShort(s.sampled_at));
    const series: LineChartSeries[] = [
      {
        id: "total",
        name: "在岗总人数",
        color: "var(--primary)",
        values: sampled.map((s) => s.total_count),
      },
    ];
    return { categories, series };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [history.length, last?.id, last?.total_count]);

  if (chartData.categories.length === 0) {
    return (
      <div className="flex h-44 items-center justify-center rounded-xl border border-dashed border-border text-sm text-muted-foreground">
        当日暂无人数采样记录
      </div>
    );
  }
  return (
    <LineChart
      series={chartData.series}
      categories={chartData.categories}
      variant="area"
      curve="monotone"
      label="今日办公室在岗人数趋势"
      formatValue={formatPeople}
      formatTick={formatTickInt}
    />
  );
});

interface ChannelCardProps {
  channel: ChannelItem;
  showBoxes: boolean;
  /** The wall is in live-video mode. */
  liveMode: boolean;
  /** This card holds one of the bounded live player slots. */
  liveActive: boolean;
  zonePersons: ZonePerson[];
  onOpenModal: (channelId: number) => void;
  onVisibleChange: (channelId: number, visible: boolean) => void;
  onJumpToPlayback: (channelId: number) => void;
  onChannelUpdated: (channel: ChannelItem) => void;
  onToast: ToastFn;
}

const ChannelCard = memo(function ChannelCard({
  channel,
  showBoxes,
  liveMode,
  liveActive,
  zonePersons,
  onOpenModal,
  onVisibleChange,
  onJumpToPlayback,
  onChannelUpdated,
  onToast,
}: ChannelCardProps) {
  const mediaRef = useRef<HTMLDivElement | null>(null);
  const [name, setName] = useState(channel.name);
  const [zone, setZone] = useState(channel.zone);
  const [saving, setSaving] = useState(false);
  const channelId = channel.channel_id;

  useEffect(() => {
    setName(channel.name);
    setZone(channel.zone);
  }, [channel.name, channel.zone]);

  // Live slots go to cards that are actually on screen. A card claims a slot
  // once a quarter of it is visible and releases it only when fully hidden.
  useEffect(() => {
    const el = mediaRef.current;
    if (!el) return;
    const observer = new IntersectionObserver(
      ([entry]) => {
        if (!entry.isIntersecting) onVisibleChange(channelId, false);
        else if (entry.intersectionRatio >= 0.25) onVisibleChange(channelId, true);
      },
      { threshold: [0, 0.25] },
    );
    observer.observe(el);
    return () => {
      observer.disconnect();
      onVisibleChange(channelId, false);
    };
  }, [channelId, onVisibleChange]);

  const audioBadge =
    channel.audio_state === "listening"
      ? { label: "拾音监听中", status: "success" as const }
      : channel.audio_state === "connecting" || channel.audio_state === "reconnecting"
        ? { label: "音频重连中", status: "warning" as const }
        : { label: "音频已关闭", status: "neutral" as const };

  const handleSaveMeta = async () => {
    setSaving(true);
    try {
      const updated = await api.patchChannel(channelId, {
        name: name.trim() || channel.name,
        zone: zone.trim() || channel.zone,
      });
      onChannelUpdated(updated);
      onToast(`通道 D${channelId} 已保存`, "success");
    } catch (err) {
      onToast(err instanceof Error ? err.message : "保存失败", "error");
    } finally {
      setSaving(false);
    }
  };

  const handleToggle = async (field: "count_enabled" | "audio_enabled", val: boolean) => {
    try {
      const updated = await api.patchChannel(channelId, { [field]: val });
      onChannelUpdated(updated);
      onToast(`通道 D${channelId} 配置已更新`, "success");
    } catch (err) {
      onToast(err instanceof Error ? err.message : "更新失败", "error");
    }
  };

  const snapSrc = snapshotUrl(channel);
  const ignoredCount = channel.ignored_boxes?.length ?? 0;

  return (
    <Card size="compact" className="overflow-hidden border-border bg-card">
      <div
        ref={mediaRef}
        role="button"
        tabIndex={0}
        aria-label={`打开通道 D${channelId} ${channel.name} 详情`}
        onClick={() => onOpenModal(channelId)}
        onKeyDown={(e) => {
          if (e.key === "Enter" || e.key === " ") {
            e.preventDefault();
            onOpenModal(channelId);
          }
        }}
        className="group relative aspect-video w-full cursor-pointer overflow-hidden bg-black/80"
      >
        {liveActive ? (
          <Fmp4VideoPlayer
            src={`/api/channels/${channelId}/live.mp4?quality=grid&audio=0`}
            mode="live"
            hasAudio={false}
            muted
            poster={snapSrc}
            className="h-full w-full"
            videoClassName="object-cover"
          />
        ) : (
          <img
            src={snapSrc}
            alt={channel.name}
            className="h-full w-full object-cover transition-transform duration-300 group-hover:scale-[1.02]"
            loading="lazy"
            decoding="async"
          />
        )}
        <DetectionBoxesOverlay
          boxes={channel.boxes}
          ignoredBoxes={channel.ignored_boxes}
          visible={showBoxes}
        />
        <div className="absolute top-2 left-2 flex items-center gap-1.5">
          <span className="flex items-center gap-1 rounded-md bg-black/75 px-2 py-0.5 text-xs font-semibold text-white">
            {liveActive && <span className="size-1.5 animate-pulse rounded-full bg-emerald-400" />}
            D{channelId}
            {liveActive ? " LIVE" : ""}
          </span>
          {liveMode && !liveActive && (
            <span className="rounded-md bg-black/65 px-1.5 py-0.5 text-[10px] text-white/80">
              抓图（最多 {MAX_LIVE_PLAYERS} 路同时直播）
            </span>
          )}
        </div>
        <div className="absolute top-2 right-2 flex items-center gap-1.5">
          <span
            title={`本帧 ${channel.raw_count ?? channel.count} 人${ignoredCount ? ` · 屏蔽 ${ignoredCount} 个` : ""}`}
            className="rounded-full border border-primary/50 bg-black/80 px-2.5 py-0.5 text-xs font-semibold text-white"
          >
            {channel.count} 人{channel.count_enabled ? "" : " (未计入)"}
          </span>
        </div>
        <div className="absolute right-2 bottom-2 rounded-md bg-black/65 p-1 text-white opacity-0 transition-opacity group-hover:opacity-100">
          <Expand className="size-3.5" />
        </div>
      </div>

      <CardContent className="space-y-3 pt-1">
        <div className="flex items-center gap-1.5">
          <Input
            aria-label={`通道 D${channelId} 名称`}
            value={name}
            onChange={setName}
            className="min-w-0 flex-1"
            classNames={{ field: "h-8 rounded-lg px-2.5 text-xs" }}
          />
          <Input
            aria-label={`通道 D${channelId} 区域`}
            value={zone}
            onChange={setZone}
            className="w-20 shrink-0"
            classNames={{ field: "h-8 rounded-lg px-2 text-xs" }}
          />
          <Button
            type="button"
            variant="secondary"
            size="sm"
            disabled={saving}
            onClick={handleSaveMeta}
            className="h-8 shrink-0 rounded-lg px-2.5"
          >
            <Save className="size-3.5" />
            保存
          </Button>
        </div>

        <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-muted-foreground">
          <label className="flex items-center gap-1.5">
            <Switch
              checked={channel.count_enabled}
              onCheckedChange={(v) => handleToggle("count_enabled", v)}
              ariaLabel={`D${channelId} 计入人数`}
              className="scale-75 origin-left"
            />
            <span>计入人数</span>
          </label>
          <label className="flex items-center gap-1.5">
            <Switch
              checked={channel.audio_enabled}
              onCheckedChange={(v) => handleToggle("audio_enabled", v)}
              ariaLabel={`D${channelId} 语音与录音`}
              className="scale-75 origin-left"
            />
            <span>拾音录音</span>
          </label>
          <Button
            type="button"
            variant="ghost"
            size="sm"
            onClick={() => onJumpToPlayback(channelId)}
            className="h-6 rounded-md px-2 text-[11px]"
          >
            <History className="size-3" />
            回溯
          </Button>
          <AnimatedBadge status={audioBadge.status} size="sm">
            {audioBadge.label}
          </AnimatedBadge>
        </div>

        {zonePersons.length > 0 && (
          <div className="flex flex-wrap items-center gap-1 pt-0.5 text-[11px]">
            <span className="text-muted-foreground">在场人物:</span>
            {zonePersons.slice(0, 4).map((zp) => (
              <AnimatedBadge key={zp.person_id} status="info" size="sm" showIcon={false}>
                {zp.name}
              </AnimatedBadge>
            ))}
          </div>
        )}

        {channel.vision_error && (
          <p className="text-xs text-destructive">画面异常: {channel.vision_error}</p>
        )}
      </CardContent>
    </Card>
  );
});

export function OverviewPanel({
  dashboard,
  onChannelUpdated,
  onJumpToPlayback,
  onToast,
}: OverviewPanelProps) {
  const [showBoxes, setShowBoxes] = useState(true);
  // Snapshots by default: every live tile costs a browser decoder and a server transcode.
  const [viewMode, setViewMode] = useState<"video" | "snapshot">("snapshot");
  const [modalChannelId, setModalChannelId] = useState<number | null>(null);
  const [modalTab, setModalTab] = useState<"video" | "counting">("video");
  const [modalLiveTick, setModalLiveTick] = useState(0);
  const [visibleIds, setVisibleIds] = useState<number[]>([]);

  const handleVisibleChange = useCallback((channelId: number, visible: boolean) => {
    setVisibleIds((prev) => {
      const has = prev.includes(channelId);
      if (has === visible) return prev;
      return visible ? [...prev, channelId] : prev.filter((id) => id !== channelId);
    });
  }, []);

  const handleOpenModal = useCallback((channelId: number) => {
    setModalChannelId(channelId);
    setModalTab("video");
    setModalLiveTick(Date.now());
  }, []);

  const activeModalChannel =
    modalChannelId === null
      ? null
      : (dashboard.channels.find((c) => c.channel_id === modalChannelId) ?? null);

  // The detail modal plays its own stream, so the wall releases every slot while it is open.
  const liveIds = useMemo(() => {
    if (viewMode !== "video" || modalChannelId !== null) return NO_LIVE_IDS;
    return dashboard.channels
      .filter((c) => visibleIds.includes(c.channel_id))
      .slice(0, MAX_LIVE_PLAYERS)
      .map((c) => c.channel_id);
  }, [viewMode, modalChannelId, dashboard.channels, visibleIds]);

  return (
    <div className="space-y-6 p-4 md:p-6">
      {/* KPI Cards */}
      <section className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <Card size="compact" className="border-primary/40 bg-primary/5">
          <CardHeader>
            <CardDescription>真实在办公室人数（D6 核定）</CardDescription>
            <CardTitle className="text-3xl font-bold">
              <AnimatedNumber value={dashboard.real_in_office_count ?? dashboard.current_total} /> 人
            </CardTitle>
            <CardAction>
              <Users className="size-5 text-primary" />
            </CardAction>
          </CardHeader>
          <CardContent className="text-xs text-muted-foreground">
            画面累计检出 {dashboard.current_total} 人 ·{" "}
            {(dashboard.in_office_persons?.length ?? 0) > 0
              ? `在岗: ${dashboard.in_office_persons!.slice(0, 4).map((p) => p.name).join("、")}${
                  dashboard.in_office_persons!.length > 4 ? " 等" : ""
                }`
              : `更新于 ${formatTimeShort(dashboard.last_poll_at)}`}
          </CardContent>
        </Card>

        <Card size="compact">
          <CardHeader>
            <CardDescription>今日人数峰值 / 平均</CardDescription>
            <CardTitle className="text-3xl font-bold">
              <AnimatedNumber value={dashboard.peak_count} /> /{" "}
              <AnimatedNumber
                value={dashboard.avg_count}
                format={(n) => n.toFixed(1)}
              />
            </CardTitle>
          </CardHeader>
          <CardContent className="text-xs text-muted-foreground">
            当日共 {dashboard.occupancy_history.length} 次采样（每 {dashboard.poll_interval_seconds} 秒）
          </CardContent>
        </Card>

        <Card size="compact">
          <CardHeader>
            <CardDescription>今日对话 / 录音片段</CardDescription>
            <CardTitle className="text-3xl font-bold">
              <AnimatedNumber value={dashboard.transcript_count} /> /{" "}
              <AnimatedNumber value={dashboard.recording_count} />
            </CardTitle>
            <CardAction>
              <Volume2 className="size-5 text-emerald-500" />
            </CardAction>
          </CardHeader>
          <CardContent className="text-xs text-muted-foreground">
            已开启 {dashboard.audio_active_channels} 路实时拾音与 MP3 录音
          </CardContent>
        </Card>

        <Card size="compact">
          <CardHeader>
            <CardDescription>本地 AI 引擎状态</CardDescription>
            <CardTitle className="text-base font-semibold">
              {dashboard.system.yolo_loaded ? "YOLO11s 就绪" : "YOLO 异常"} ·{" "}
              {dashboard.system.asr?.reachable ? "FunASR-Nano 在线" : "ASR 离线"}
            </CardTitle>
          </CardHeader>
          <CardContent className="text-xs text-muted-foreground">
            模型：{dashboard.system.asr?.model || "Fun-ASR-Nano-2512"} +{" "}
            {dashboard.system.llm?.model || "vLLM"}
          </CardContent>
        </Card>
      </section>

      {/* Occupancy Trend LineChart */}
      <Card>
        <CardHeader>
          <div>
            <CardTitle>今日人数变化趋势</CardTitle>
            <CardDescription>基于海康 NVR 定时抓图与纯 CPU YOLO11s 实时统计</CardDescription>
          </div>
          <CardAction>
            <label className="flex cursor-pointer items-center gap-2 text-xs text-muted-foreground">
              <Switch checked={showBoxes} onCheckedChange={setShowBoxes} ariaLabel="显示人形检测框" />
              <span>显示人形检测框</span>
            </label>
          </CardAction>
        </CardHeader>
        <CardContent>
          <OccupancyTrend history={dashboard.occupancy_history || []} />
        </CardContent>
      </Card>

      {/* 8 Channels Grid */}
      <section className="space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-base font-semibold">8 路监控通道状态与实时画面</h2>
            <span className="text-xs text-muted-foreground">
              点击画面可打开高清实时流、历史回溯与计数设置（屏蔽区域 / 置信度）；关闭重复视角镜头的「计入人数」可避免重复统计
            </span>
          </div>

          <Tabs
            value={viewMode}
            onValueChange={(v) => setViewMode(v === "video" ? "video" : "snapshot")}
            variant="segment"
          >
            <TabsList className="h-8">
              <TabsTrigger value="snapshot" className="text-xs">
                <Camera className="size-3.5" />
                定时抓图
              </TabsTrigger>
              <TabsTrigger value="video" className="text-xs">
                <Radio className="size-3.5" />
                实时视频
              </TabsTrigger>
            </TabsList>
          </Tabs>
        </div>
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
          {dashboard.channels.map((ch) => (
            <ChannelCard
              key={ch.channel_id}
              channel={ch}
              showBoxes={showBoxes}
              liveMode={viewMode === "video"}
              liveActive={liveIds.includes(ch.channel_id)}
              zonePersons={dashboard.zone_presence?.[String(ch.channel_id)] ?? NO_ZONE_PERSONS}
              onOpenModal={handleOpenModal}
              onVisibleChange={handleVisibleChange}
              onJumpToPlayback={onJumpToPlayback}
              onChannelUpdated={onChannelUpdated}
              onToast={onToast}
            />
          ))}
        </div>
      </section>

      {/* Enlarged Live / Historical Playback / Counting Settings Modal */}
      <CenterMorphModal
        open={activeModalChannel !== null}
        onOpenChange={(open) => {
          if (!open) setModalChannelId(null);
        }}
      >
        <CenterMorphModalContent ariaLabel="通道视频直播、历史回溯与计数设置" className="max-w-5xl">
          {activeModalChannel && (
            <div className="space-y-3 p-4">
              <div className="flex flex-wrap items-center justify-between gap-2 pr-10">
                <div>
                  <h3 className="text-base font-semibold">
                    D{activeModalChannel.channel_id} · {activeModalChannel.name} ({activeModalChannel.zone})
                  </h3>
                  <p className="text-xs text-muted-foreground">
                    当前识别 {activeModalChannel.count} 人（本帧 {activeModalChannel.raw_count ?? activeModalChannel.count} 人
                    {activeModalChannel.ignored_boxes?.length
                      ? `，屏蔽 ${activeModalChannel.ignored_boxes.length} 个`
                      : ""}
                    ）· 检测耗时 {activeModalChannel.inference_ms || 0} ms
                  </p>
                </div>
                <Tabs
                  value={modalTab}
                  onValueChange={(v) => setModalTab(v === "counting" ? "counting" : "video")}
                  variant="segment"
                >
                  <TabsList className="h-8">
                    <TabsTrigger value="video" className="text-xs">
                      <Radio className="size-3.5" />
                      视频画面
                    </TabsTrigger>
                    <TabsTrigger value="counting" className="text-xs">
                      <SlidersHorizontal className="size-3.5" />
                      计数设置
                    </TabsTrigger>
                  </TabsList>
                </Tabs>
              </div>
              {modalTab === "video" ? (
                <ChannelVideoStudio
                  channel={activeModalChannel}
                  defaultDate={dashboard.date}
                  initialMode="live"
                  showBoxes={showBoxes}
                  posterUrl={`/api/channels/${activeModalChannel.channel_id}/snapshot.jpg?live=1&t=${modalLiveTick}`}
                  onToast={onToast}
                />
              ) : (
                <IgnoreZoneEditor
                  channel={activeModalChannel}
                  onSaved={onChannelUpdated}
                  onToast={onToast}
                />
              )}
            </div>
          )}
        </CenterMorphModalContent>
      </CenterMorphModal>
    </div>
  );
}
