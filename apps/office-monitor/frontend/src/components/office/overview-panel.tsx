import {
  AlertTriangle,
  Camera,
  CameraOff,
  Cpu,
  Expand,
  History,
  LineChart as LineChartIcon,
  MessageSquareText,
  Radio,
  Save,
  SlidersHorizontal,
  TrendingUp,
  Users,
} from "lucide-react";
import {
  memo,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type ComponentType,
  type ReactNode,
} from "react";
import { LineChart, type LineChartSeries } from "@/components/charts/line-chart";
import { AnimatedBadge } from "@/components/motion/animated-badge";
import { AnimatedNumber } from "@/components/motion/animated-number";
import { Button } from "@/components/motion/button/base";
import {
  Card,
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
  channelLabel,
  formatTimeShort,
  type ChannelItem,
  type DashboardData,
  type OccupancySample,
} from "@/lib/api";
import { cn } from "@/lib/utils";

/** Each live tile is an MSE decoder plus a server-side transcode; keep the wall bounded. */
const MAX_LIVE_PLAYERS = 4;
const CHART_MAX_POINTS = 80;
const MAX_ZONE_PERSONS = 4;

type ZonePerson = { person_id: number; name: string };
type ToastFn = (title: string, status?: "info" | "success" | "error") => void;

const NO_ZONE_PERSONS: ZonePerson[] = [];
const NO_LIVE_IDS: number[] = [];

const PROVIDER_LABEL: Record<string, string> = { cuda: "GPU", cpu: "CPU", mixed: "GPU + CPU" };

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
const formatAvg = (n: number) => n.toFixed(1);

/** One KPI tile: label + icon, a large tabular value, one clamped line of context. */
function StatCard({
  label,
  icon: Icon,
  iconClassName,
  value,
  hint,
  highlight = false,
}: {
  label: string;
  icon: ComponentType<{ className?: string }>;
  iconClassName: string;
  value: ReactNode;
  hint: string;
  highlight?: boolean;
}) {
  return (
    <Card size="compact" variant="muted" className={cn("h-full gap-0", highlight && "bg-primary/10")}>
      <CardContent className="flex h-full flex-col gap-2">
        <div className="flex items-center justify-between gap-2 text-xs text-muted-foreground">
          <span className="truncate" title={label}>
            {label}
          </span>
          <Icon className={cn("size-4 shrink-0", iconClassName)} />
        </div>
        <div className="flex min-h-10 flex-wrap items-center gap-x-1 gap-y-1.5 text-3xl leading-none font-semibold tracking-tight text-foreground tabular-nums">
          {value}
        </div>
        <p className="mt-auto truncate text-xs text-muted-foreground" title={hint}>
          {hint}
        </p>
      </CardContent>
    </Card>
  );
}

const Unit = ({ children }: { children: ReactNode }) => (
  <span className="text-sm font-normal text-muted-foreground">{children}</span>
);

const OccupancyTrend = memo(function OccupancyTrend({ history }: { history: OccupancySample[] }) {
  const last = history[history.length - 1];
  // Keyed on the tail sample: identical data keeps the same series/categories
  // identities so the chart's springs do not restart.
  const chartData = useMemo(() => {
    const step = Math.ceil(history.length / CHART_MAX_POINTS);
    // Each point shows its interval's busiest sample, so the curve reaches the day's real peak
    const sampled: OccupancySample[] = [];
    for (let i = 0; i < history.length; i += step) {
      sampled.push(history.slice(i, i + step).reduce((a, b) => (b.total_count > a.total_count ? b : a)));
    }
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
      <div className="flex h-44 flex-col items-center justify-center gap-2 rounded-xl bg-muted text-center text-sm text-muted-foreground">
        <LineChartIcon className="size-6" />
        <span>今日暂无人数采样，首次抓图统计完成后自动绘制趋势</span>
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

/** Chip laid over camera imagery; follows the theme so it reads on any frame. */
const MEDIA_CHIP =
  "inline-flex items-center gap-1 rounded-md bg-background/85 px-2 py-0.5 text-xs text-foreground shadow-sm backdrop-blur-sm";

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
  const label = channelLabel(channelId, channel.name);
  const snapSrc = snapshotUrl(channel);
  const [snapFailed, setSnapFailed] = useState(false);

  useEffect(() => {
    setName(channel.name);
    setZone(channel.zone);
  }, [channel.name, channel.zone]);

  useEffect(() => setSnapFailed(false), [snapSrc]);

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
      onToast(`${channelLabel(channelId, updated.name)} 已保存`, "success");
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
      onToast(`${channelLabel(channelId, updated.name)} 配置已更新`, "success");
    } catch (err) {
      onToast(err instanceof Error ? err.message : "更新失败", "error");
    }
  };

  const ignoredCount = channel.ignored_boxes?.length ?? 0;
  const noFrame = !liveActive && snapFailed;
  const countTitle = `平滑后 ${channel.count} 人 · 本帧 ${channel.raw_count ?? channel.count} 人${
    ignoredCount ? ` · 屏蔽 ${ignoredCount} 个` : ""
  }${channel.count_enabled ? "" : " · 未计入总人数"}`;

  return (
    <Card size="compact" className="h-full gap-3 overflow-hidden pt-0">
      <div
        ref={mediaRef}
        role="button"
        tabIndex={0}
        aria-label={`打开 ${label} 详情`}
        onClick={() => onOpenModal(channelId)}
        onKeyDown={(e) => {
          if (e.key === "Enter" || e.key === " ") {
            e.preventDefault();
            onOpenModal(channelId);
          }
        }}
        className="group relative aspect-video w-full cursor-pointer overflow-hidden bg-muted outline-none focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-inset"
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
        ) : noFrame ? (
          <div className="flex h-full w-full flex-col items-center justify-center gap-1.5 text-muted-foreground">
            <CameraOff className="size-6" />
            <span className="text-xs">暂无画面，点击打开实时流</span>
          </div>
        ) : (
          <img
            src={snapSrc}
            alt={`${label} 抓图`}
            className="h-full w-full object-cover transition-transform duration-300 group-hover:scale-[1.02]"
            loading="lazy"
            decoding="async"
            onError={() => setSnapFailed(true)}
          />
        )}
        {!noFrame && (
          <DetectionBoxesOverlay
            boxes={channel.boxes}
            ignoredBoxes={channel.ignored_boxes}
            visible={showBoxes}
          />
        )}

        <div className="pointer-events-none absolute inset-x-2 top-2 flex items-start justify-between gap-2">
          <span className={cn(MEDIA_CHIP, "min-w-0 font-semibold")} title={label}>
            {liveActive && <span className="size-1.5 shrink-0 animate-pulse rounded-full bg-destructive" />}
            <span className="truncate">{label}</span>
            {liveActive && <span className="shrink-0 text-[10px] font-bold text-destructive">LIVE</span>}
          </span>
          <span
            title={countTitle}
            className={cn(
              "inline-flex shrink-0 items-center gap-1 rounded-full px-2.5 py-0.5 text-sm font-semibold shadow-sm tabular-nums",
              channel.count_enabled
                ? "bg-primary text-primary-foreground"
                : "bg-background/85 text-muted-foreground backdrop-blur-sm",
            )}
          >
            <Users className="size-3.5" />
            {channel.count}
            <span className="text-[11px] font-normal">{channel.count_enabled ? "人" : "人 · 未计入"}</span>
          </span>
        </div>

        <div className="pointer-events-none absolute inset-x-2 bottom-2 flex items-end justify-between gap-2">
          {channel.vision_error ? (
            <span
              className="inline-flex min-w-0 items-center gap-1 rounded-md bg-destructive px-2 py-0.5 text-[11px] font-medium text-destructive-foreground shadow-sm"
              title={channel.vision_error}
            >
              <AlertTriangle className="size-3 shrink-0" />
              <span className="truncate">画面异常</span>
            </span>
          ) : !liveActive && !noFrame && channel.sampled_at ? (
            <span
              className={cn(MEDIA_CHIP, "text-[11px] text-muted-foreground tabular-nums")}
              title={liveMode ? `为节省解码资源，最多 ${MAX_LIVE_PLAYERS} 路同时直播` : "最近一次抓图时间"}
            >
              <Camera className="size-3 shrink-0" />
              {liveMode ? `抓图 · 限 ${MAX_LIVE_PLAYERS} 路直播` : formatTimeShort(channel.sampled_at)}
            </span>
          ) : (
            <span />
          )}
          <span className="rounded-md bg-background/85 p-1 text-foreground opacity-0 shadow-sm backdrop-blur-sm transition-opacity group-hover:opacity-100 group-focus-visible:opacity-100">
            <Expand className="size-3.5" />
          </span>
        </div>
      </div>

      <CardContent className="flex flex-1 flex-col gap-3">
        <div className="flex items-center gap-1.5">
          <Input
            aria-label={`${label} 名称`}
            value={name}
            onChange={setName}
            className="min-w-0 flex-1"
            classNames={{ field: "h-8 rounded-lg px-2.5 text-xs" }}
          />
          <Input
            aria-label={`${label} 区域`}
            value={zone}
            onChange={setZone}
            className="w-20 shrink-0"
            classNames={{ field: "h-8 rounded-lg px-2 text-xs" }}
          />
          <Button
            type="button"
            variant="secondary"
            size="icon"
            disabled={saving}
            onClick={handleSaveMeta}
            aria-label={`保存 ${label} 名称与区域`}
            title="保存名称与区域"
            className="size-8 shrink-0"
          >
            <Save className="size-3.5" />
          </Button>
        </div>

        <div className="flex flex-wrap items-center gap-x-4 gap-y-2 text-xs text-muted-foreground">
          <label className="flex cursor-pointer items-center gap-1.5">
            <Switch
              checked={channel.count_enabled}
              onCheckedChange={(v) => handleToggle("count_enabled", v)}
              ariaLabel={`${label} 计入人数`}
              className="-mr-3 origin-left scale-75"
            />
            <span>计入人数</span>
          </label>
          <label className="flex cursor-pointer items-center gap-1.5">
            <Switch
              checked={channel.audio_enabled}
              onCheckedChange={(v) => handleToggle("audio_enabled", v)}
              ariaLabel={`${label} 语音与录音`}
              className="-mr-3 origin-left scale-75"
            />
            <span>拾音录音</span>
          </label>
        </div>

        {zonePersons.length > 0 && (
          <div className="flex flex-wrap items-center gap-1 text-[11px]">
            <span className="text-muted-foreground">在场</span>
            {zonePersons.slice(0, MAX_ZONE_PERSONS).map((zp) => (
              <AnimatedBadge key={zp.person_id} status="info" size="sm" showIcon={false}>
                {zp.name}
              </AnimatedBadge>
            ))}
            {zonePersons.length > MAX_ZONE_PERSONS && (
              <span
                className="text-muted-foreground tabular-nums"
                title={zonePersons.slice(MAX_ZONE_PERSONS).map((zp) => zp.name).join("、")}
              >
                +{zonePersons.length - MAX_ZONE_PERSONS}
              </span>
            )}
          </div>
        )}

        {channel.vision_error && (
          <p
            className="flex items-start gap-1.5 rounded-lg bg-destructive/10 px-2.5 py-1.5 text-xs text-destructive"
            title={channel.vision_error}
          >
            <AlertTriangle className="mt-0.5 size-3.5 shrink-0" />
            <span className="line-clamp-2 min-w-0">{channel.vision_error}</span>
          </p>
        )}

        <div className="mt-auto flex items-center justify-between gap-2">
          <AnimatedBadge
            status={audioBadge.status}
            size="sm"
            title={channel.audio_error || undefined}
          >
            {audioBadge.label}
          </AnimatedBadge>
          <Button
            type="button"
            variant="ghost"
            size="sm"
            onClick={() => onJumpToPlayback(channelId)}
            className="h-7 shrink-0 rounded-lg px-2 text-xs"
          >
            <History className="size-3.5" />
            回溯
          </Button>
        </div>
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

  const inOffice = dashboard.in_office_persons ?? [];
  const realCountHint = `画面累计检出 ${dashboard.current_total} 人 · ${
    inOffice.length > 0
      ? `在岗：${inOffice
          .slice(0, 4)
          .map((p) => p.name)
          .join("、")}${inOffice.length > 4 ? " 等" : ""}`
      : `更新于 ${formatTimeShort(dashboard.last_poll_at)}`
  }`;
  const system = dashboard.system;
  const provider = system.inference_provider ? PROVIDER_LABEL[system.inference_provider] : undefined;
  const engineHint = `${provider ? `${provider} 推理 · ` : ""}${system.asr?.model || "Fun-ASR-Nano-2512"} + ${
    system.llm?.model || "vLLM"
  }`;

  return (
    <div className="flex flex-col gap-5 p-4 md:p-6">
      <section aria-label="今日关键指标" className="grid grid-cols-1 gap-3 sm:grid-cols-2 xl:grid-cols-4">
        <StatCard
          label="真实在办公室人数（D6 核定）"
          icon={Users}
          iconClassName="text-primary"
          highlight
          value={
            <>
              <AnimatedNumber value={dashboard.real_in_office_count ?? dashboard.current_total} />
              <Unit>人</Unit>
            </>
          }
          hint={realCountHint}
        />
        <StatCard
          label="今日人数峰值 / 平均"
          icon={TrendingUp}
          iconClassName="text-primary"
          value={
            <>
              <AnimatedNumber value={dashboard.peak_count} />
              <Unit>/</Unit>
              <AnimatedNumber value={dashboard.avg_count} format={formatAvg} />
              <Unit>人</Unit>
            </>
          }
          hint={`当日共 ${dashboard.occupancy_history.length} 次采样（每 ${dashboard.poll_interval_seconds} 秒）`}
        />
        <StatCard
          label="今日对话 / 录音片段"
          icon={MessageSquareText}
          iconClassName="text-success"
          value={
            <>
              <AnimatedNumber value={dashboard.transcript_count} />
              <Unit>/</Unit>
              <AnimatedNumber value={dashboard.recording_count} />
            </>
          }
          hint={`已开启 ${dashboard.audio_active_channels} 路实时拾音与 MP3 录音`}
        />
        <StatCard
          label="本地 AI 引擎状态"
          icon={Cpu}
          iconClassName={system.yolo_loaded && system.asr?.reachable ? "text-success" : "text-warning"}
          value={
            <>
              <AnimatedBadge status={system.yolo_loaded ? "success" : "danger"} size="md">
                {system.yolo_loaded ? "YOLO11s 就绪" : "YOLO 异常"}
              </AnimatedBadge>
              <AnimatedBadge status={system.asr?.reachable ? "success" : "danger"} size="md">
                {system.asr?.reachable ? "ASR 在线" : "ASR 离线"}
              </AnimatedBadge>
            </>
          }
          hint={engineHint}
        />
      </section>

      <Card>
        <CardHeader>
          <CardTitle as="h2">今日人数变化趋势</CardTitle>
          <CardDescription>基于海康 NVR 定时抓图与 YOLO11s 实时统计</CardDescription>
        </CardHeader>
        <CardContent>
          <OccupancyTrend history={dashboard.occupancy_history || []} />
        </CardContent>
      </Card>

      <section aria-labelledby="overview-channel-wall" className="flex flex-col gap-3">
        <div className="flex flex-wrap items-end justify-between gap-x-4 gap-y-3">
          <div className="min-w-0 space-y-1.5">
            <h2 id="overview-channel-wall" className="text-[15px] leading-snug font-semibold text-foreground">
              监控通道 <span className="text-muted-foreground tabular-nums">{dashboard.channels.length} 路</span>
            </h2>
            <p className="text-sm leading-relaxed text-muted-foreground">
              点击画面查看高清实时流、历史回溯与计数设置；重复视角的镜头可关闭「计入人数」避免重复统计
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-x-4 gap-y-2">
            <label className="flex cursor-pointer items-center gap-1.5 text-xs text-muted-foreground">
              <Switch
                checked={showBoxes}
                onCheckedChange={setShowBoxes}
                ariaLabel="显示人形检测框"
                className="-mr-3 origin-left scale-75"
              />
              <span>人形检测框</span>
            </label>
            <Tabs
              value={viewMode}
              onValueChange={(v) => setViewMode(v === "video" ? "video" : "snapshot")}
              variant="segment"
            >
              <TabsList aria-label="通道画面模式" wrapperClassName="w-auto">
                <TabsTrigger value="snapshot" icon={<Camera className="size-3.5" />} className="h-7 gap-1.5 px-3 py-0 text-xs">
                  定时抓图
                </TabsTrigger>
                <TabsTrigger value="video" icon={<Radio className="size-3.5" />} className="h-7 gap-1.5 px-3 py-0 text-xs">
                  实时视频
                </TabsTrigger>
              </TabsList>
            </Tabs>
          </div>
        </div>

        <div className="grid grid-cols-[repeat(auto-fill,minmax(min(100%,15rem),1fr))] gap-4">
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
            <div className="flex flex-col gap-4 p-4 md:p-5">
              <div className="flex flex-wrap items-center justify-between gap-x-4 gap-y-3 pr-10">
                <div className="min-w-0 space-y-1">
                  <h3 className="flex min-w-0 items-baseline gap-2 text-base font-semibold text-foreground">
                    <span className="truncate" title={channelLabel(activeModalChannel.channel_id, activeModalChannel.name)}>
                      {channelLabel(activeModalChannel.channel_id, activeModalChannel.name)}
                    </span>
                    {activeModalChannel.zone && (
                      <span className="shrink-0 text-xs font-normal text-muted-foreground">
                        {activeModalChannel.zone}
                      </span>
                    )}
                  </h3>
                  <p className="text-xs text-muted-foreground tabular-nums">
                    当前识别 {activeModalChannel.count} 人 · 本帧{" "}
                    {activeModalChannel.raw_count ?? activeModalChannel.count} 人
                    {activeModalChannel.ignored_boxes?.length
                      ? ` · 屏蔽 ${activeModalChannel.ignored_boxes.length} 个`
                      : ""}
                    {" "}· 检测耗时 {activeModalChannel.inference_ms || 0} ms
                  </p>
                </div>
                <Tabs
                  value={modalTab}
                  onValueChange={(v) => setModalTab(v === "counting" ? "counting" : "video")}
                  variant="segment"
                >
                  <TabsList aria-label="通道详情视图" wrapperClassName="w-auto">
                    <TabsTrigger value="video" icon={<Radio className="size-3.5" />} className="h-7 gap-1.5 px-3 py-0 text-xs">
                      视频画面
                    </TabsTrigger>
                    <TabsTrigger
                      value="counting"
                      icon={<SlidersHorizontal className="size-3.5" />}
                      className="h-7 gap-1.5 px-3 py-0 text-xs"
                    >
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
