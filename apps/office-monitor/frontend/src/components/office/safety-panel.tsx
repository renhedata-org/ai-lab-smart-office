import {
  AlertTriangle,
  Bell,
  CheckCircle2,
  Flame,
  History,
  ImageOff,
  PackageOpen,
  PersonStanding,
  RefreshCw,
  Save,
  Send,
  ShieldAlert,
  ShieldCheck,
  Trash2,
  Trophy,
  XCircle,
} from "lucide-react";
import { useCallback, useEffect, useState, type ComponentType } from "react";
import { AnimatedBadge, type AnimatedBadgeStatus } from "@/components/motion/animated-badge";
import { AnimatedNumber } from "@/components/motion/animated-number";
import { Button } from "@/components/motion/button/base";
import { StatefulButton, type ButtonState } from "@/components/motion/button/stateful";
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
import { Loader } from "@/components/motion/loader";
import { InlineSlider } from "@/components/motion/range-slider-inline";
import { Switch } from "@/components/motion/switch";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/motion/tabs";
import { SafetyRoiEditor } from "@/components/office/safety-roi-editor";
import {
  api,
  channelLabel,
  formatTimeShort,
  type ChannelItem,
  type SafetyAlertItem,
  type SafetyAlertStatus,
  type SafetyConfig,
  type SafetyOverviewResponse,
  type SafetyTestNotifyResult,
} from "@/lib/api";
import { cn } from "@/lib/utils";

type ToastFn = (title: string, status?: "info" | "success" | "error") => void;
type SubTab = "alerts" | "zones" | "notify";

interface SafetyPanelProps {
  date: string;
  channels: ChannelItem[];
  refreshSignal: number;
  /** Alert opened from a push notification link. */
  linkedAlertId: number | null;
  onLinkedAlertOpened: () => void;
  onJumpToVideo: (channelId: number, isoTime: string) => void;
  onToast: ToastFn;
  onStatsChange?: (stats: { todayTotal: number; todayOpen: number }) => void;
}

const ALERT_TYPE_META: Record<
  string,
  { label: string; badge: AnimatedBadgeStatus; icon: ComponentType<{ className?: string }> }
> = {
  fire: { label: "明火预警", badge: "danger", icon: Flame },
  smoke: { label: "烟雾预警", badge: "warning", icon: Flame },
  person_fall: { label: "人员跌倒", badge: "danger", icon: PersonStanding },
  trophy_drop: { label: "D2 奖杯/展架", badge: "warning", icon: Trophy },
  desk_drop: { label: "物品跌落", badge: "info", icon: PackageOpen },
};

const STATUS_META: Record<string, { label: string; badge: AnimatedBadgeStatus }> = {
  open: { label: "待处理", badge: "danger" },
  acknowledged: { label: "已确认", badge: "success" },
  false_positive: { label: "误报", badge: "neutral" },
};

const PUSH_META: Record<string, { label: string; badge: AnimatedBadgeStatus }> = {
  sent: { label: "已推送", badge: "success" },
  pending: { label: "推送中", badge: "loading" },
  failed: { label: "推送失败", badge: "danger" },
  skipped: { label: "未推送", badge: "neutral" },
};

export function SafetyPanel({
  date,
  channels,
  refreshSignal,
  linkedAlertId,
  onLinkedAlertOpened,
  onJumpToVideo,
  onToast,
  onStatsChange,
}: SafetyPanelProps) {
  const [subTab, setSubTab] = useState<SubTab>("alerts");
  const [overview, setOverview] = useState<SafetyOverviewResponse | null>(null);
  const [configDraft, setConfigDraft] = useState<SafetyConfig | null>(null);
  const [loading, setLoading] = useState(true);
  const [typeFilter, setTypeFilter] = useState<string>("");
  const [statusFilter, setStatusFilter] = useState<string>("");
  const [channelFilter, setChannelFilter] = useState<string>("");
  const [saveState, setSaveState] = useState<ButtonState>("idle");
  const [testState, setTestState] = useState<ButtonState>("idle");
  const [testResult, setTestResult] = useState<SafetyTestNotifyResult | null>(null);
  const [previewAlert, setPreviewAlert] = useState<SafetyAlertItem | null>(null);

  const loadOverview = useCallback(
    async (keepDraft = false) => {
      try {
        const res = await api.safetyOverview({
          date,
          channel_id: channelFilter || undefined,
          alert_type: typeFilter || undefined,
          status: statusFilter || undefined,
        });
        setOverview(res);
        if (!keepDraft) {
          setConfigDraft(res.config);
        }
        onStatsChange?.({ todayTotal: res.today_total, todayOpen: res.today_open });
      } catch (err) {
        onToast(err instanceof Error ? err.message : "加载安全预警失败", "error");
      } finally {
        setLoading(false);
      }
    },
    [channelFilter, date, onStatsChange, onToast, statusFilter, typeFilter],
  );

  useEffect(() => {
    setLoading(true);
    loadOverview(false);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [date]);

  useEffect(() => {
    loadOverview(true);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [typeFilter, statusFilter, channelFilter, refreshSignal]);

  useEffect(() => {
    if (linkedAlertId === null) return;
    api
      .safetyAlert(linkedAlertId)
      .then(setPreviewAlert)
      .catch((err) => onToast(err instanceof Error ? err.message : "打开预警失败", "error"))
      .finally(onLinkedAlertOpened);
  }, [linkedAlertId, onLinkedAlertOpened, onToast]);

  const updateDraft = useCallback((patch: Partial<SafetyConfig>) => {
    setConfigDraft((prev) => (prev ? { ...prev, ...patch } : prev));
  }, []);

  const toggleMonitorChannel = (chId: number) => {
    if (!configDraft) return;
    const set = new Set(configDraft.channels);
    if (set.has(chId)) set.delete(chId);
    else set.add(chId);
    updateDraft({ channels: Array.from(set).sort((a, b) => a - b) });
  };

  const handleSaveConfig = async (section: "zones" | "notify") => {
    if (!configDraft) return;
    setSaveState("loading");
    try {
      const payload: Partial<SafetyConfig> =
        section === "zones"
          ? {
              enabled: configDraft.enabled,
              channels: configDraft.channels,
              fire_enabled: configDraft.fire_enabled,
              fire_conf: configDraft.fire_conf,
              smoke_conf: configDraft.smoke_conf,
              fire_confirm_frames: configDraft.fire_confirm_frames,
              fall_enabled: configDraft.fall_enabled,
              fall_conf: configDraft.fall_conf,
              fall_confirm_sec: configDraft.fall_confirm_sec,
              trophy_enabled: configDraft.trophy_enabled,
              trophy_channel_id: configDraft.trophy_channel_id,
              trophy_sensitivity: configDraft.trophy_sensitivity,
              desk_drop_enabled: configDraft.desk_drop_enabled,
              desk_drop_sensitivity: configDraft.desk_drop_sensitivity,
              cooldown_sec: configDraft.cooldown_sec,
              channel_zones: configDraft.channel_zones,
            }
          : {
              bark_enabled: configDraft.bark_enabled,
              bark_server_url: configDraft.bark_server_url,
              bark_device_key: configDraft.bark_device_key,
              bark_group: configDraft.bark_group,
              bark_ttl: configDraft.bark_ttl,
              bark_critical_for_fire_fall: configDraft.bark_critical_for_fire_fall,
              webhook_enabled: configDraft.webhook_enabled,
              webhook_url: configDraft.webhook_url,
              webhook_secret: configDraft.webhook_secret,
              public_base_url: configDraft.public_base_url,
            };
      const saved = await api.saveSafetyConfig(payload);
      setConfigDraft(saved);
      setOverview((prev) => (prev ? { ...prev, config: saved } : prev));
      setSaveState("success");
      onToast(section === "zones" ? "检测规则与守护区已保存并热生效" : "Bark / Webhook 推送配置已保存", "success");
    } catch (err) {
      setSaveState("error");
      onToast(err instanceof Error ? err.message : "保存失败", "error");
    } finally {
      window.setTimeout(() => setSaveState("idle"), 1500);
    }
  };

  const handleTestNotify = async () => {
    if (!configDraft) return;
    setTestState("loading");
    setTestResult(null);
    try {
      const res = await api.testSafetyNotify({
        bark_enabled: configDraft.bark_enabled,
        bark_server_url: configDraft.bark_server_url,
        bark_device_key: configDraft.bark_device_key,
        bark_group: configDraft.bark_group,
        bark_ttl: configDraft.bark_ttl,
        bark_critical_for_fire_fall: configDraft.bark_critical_for_fire_fall,
        webhook_enabled: configDraft.webhook_enabled,
        webhook_url: configDraft.webhook_url,
        webhook_secret: configDraft.webhook_secret,
        public_base_url: configDraft.public_base_url,
      });
      setTestResult(res);
      setTestState(res.ok ? "success" : "error");
      onToast(res.ok ? "测试推送已发送，请检查手机 Bark / Webhook" : "测试推送失败，请查看下方详情", res.ok ? "success" : "error");
    } catch (err) {
      setTestState("error");
      onToast(err instanceof Error ? err.message : "测试推送请求失败", "error");
    } finally {
      window.setTimeout(() => setTestState("idle"), 1800);
    }
  };

  const handleAlertStatus = async (alertId: number, status: SafetyAlertStatus) => {
    try {
      const updated = await api.patchSafetyAlert(alertId, status);
      setOverview((prev) =>
        prev
          ? {
              ...prev,
              alerts: prev.alerts.map((a) => (a.id === alertId ? updated : a)),
            }
          : prev,
      );
      loadOverview(true);
      onToast(status === "acknowledged" ? "已确认处理" : "已标记为误报", "success");
    } catch (err) {
      onToast(err instanceof Error ? err.message : "更新状态失败", "error");
    }
  };

  const handleResolveAll = async (status: SafetyAlertStatus) => {
    const open = (overview?.alerts ?? []).filter((a) => a.status === "open");
    try {
      await Promise.all(open.map((a) => api.patchSafetyAlert(a.id, status)));
      onToast(`已将 ${open.length} 条${status === "acknowledged" ? "确认处理" : "标记为误报"}`, "success");
    } catch (err) {
      onToast(err instanceof Error ? err.message : "更新状态失败", "error");
    } finally {
      loadOverview(true);
    }
  };

  const handleDeleteAlert = async (alertId: number) => {
    try {
      await api.deleteSafetyAlert(alertId);
      setOverview((prev) =>
        prev
          ? {
              ...prev,
              alerts: prev.alerts.filter((a) => a.id !== alertId),
            }
          : prev,
      );
      loadOverview(true);
      onToast("已删除该预警记录", "info");
    } catch (err) {
      onToast(err instanceof Error ? err.message : "删除失败", "error");
    }
  };

  if (loading && !overview) {
    return (
      <div className="flex h-64 items-center justify-center">
        <Loader variant="spinner" size={32} />
      </div>
    );
  }

  const workerStatus = overview?.status;
  const alerts = overview?.alerts ?? [];
  const openCount = alerts.filter((a) => a.status === "open").length;
  const envDefaults = configDraft?.env_defaults ?? overview?.config.env_defaults;
  const barkConfigured = Boolean(
    configDraft?.bark_device_key?.trim() ||
      envDefaults?.bark_device_key_set ||
      (configDraft?.bark_server_url && configDraft.bark_server_url.includes("api.day.app/")),
  );
  const webhookConfigured = Boolean(configDraft?.webhook_url?.trim() || envDefaults?.webhook_url_set);

  return (
    <div className="space-y-4 p-4 md:p-6">
      {/* KPI Overview */}
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
        <Card size="compact" variant="muted" className="gap-0">
          <CardContent className="flex flex-col gap-1.5">
            <div className="flex items-center justify-between text-xs text-muted-foreground">
              <span>今日预警</span>
              <ShieldAlert
                className={cn("size-4", overview?.today_open ? "text-destructive" : "text-muted-foreground")}
              />
            </div>
            <div className="flex items-baseline gap-2 tabular-nums">
              <span className="text-3xl font-semibold tracking-tight">
                <AnimatedNumber value={overview?.today_total ?? 0} />
              </span>
              <span className="text-xs text-muted-foreground">条</span>
              {(overview?.today_open ?? 0) > 0 && (
                <AnimatedBadge status="danger" size="sm">
                  {overview?.today_open} 待处理
                </AnimatedBadge>
              )}
            </div>
            <p className="text-xs text-muted-foreground">自动抓取告警瞬间画面并支持回放核实</p>
          </CardContent>
        </Card>

        <Card size="compact" variant="muted" className="gap-0">
          <CardContent className="flex flex-col gap-1.5">
            <div className="flex items-center justify-between text-xs text-muted-foreground">
              <span>视觉安全引擎</span>
              <ShieldCheck className={cn("size-4", workerStatus?.running_channels ? "text-success" : "text-warning")} />
            </div>
            <div className="flex flex-wrap items-center gap-1.5">
              <span className="text-2xl font-semibold tracking-tight tabular-nums">
                {workerStatus?.running_channels ?? 0}/{workerStatus?.configured_channels.length ?? 0}
              </span>
              <span className="text-xs text-muted-foreground">路在线</span>
            </div>
            <div className="flex flex-wrap items-center gap-1.5 pt-0.5">
              <AnimatedBadge status={workerStatus?.fire_loaded ? "success" : "warning"} size="sm" showIcon={false}>
                烟火模型 {workerStatus?.fire_loaded ? "就绪" : "未加载"}
              </AnimatedBadge>
              <AnimatedBadge status={workerStatus?.pose_loaded ? "success" : "warning"} size="sm" showIcon={false}>
                跌倒姿态 {workerStatus?.pose_loaded ? "就绪" : "未加载"}
              </AnimatedBadge>
            </div>
          </CardContent>
        </Card>

        <Card size="compact" variant="muted" className="gap-0">
          <CardContent className="flex flex-col gap-1.5">
            <div className="flex items-center justify-between text-xs text-muted-foreground">
              <span>Bark / Webhook 推送</span>
              <Bell className="size-4 text-primary" />
            </div>
            <div className="flex flex-wrap items-center gap-1.5">
              <AnimatedBadge status={configDraft?.bark_enabled && barkConfigured ? "success" : "neutral"} size="sm">
                Bark {configDraft?.bark_enabled ? (barkConfigured ? "已配置" : "待填 Key") : "已关闭"}
              </AnimatedBadge>
              <AnimatedBadge status={configDraft?.webhook_enabled && webhookConfigured ? "info" : "neutral"} size="sm">
                Webhook {configDraft?.webhook_enabled ? (webhookConfigured ? "已启用" : "待填 URL") : "未启用"}
              </AnimatedBadge>
            </div>
            <div className="pt-0.5">
              <Button
                type="button"
                size="sm"
                variant="secondary"
                onClick={() => setSubTab("notify")}
                className="h-7 px-2.5 text-xs"
              >
                配置 / 测试推送
              </Button>
            </div>
          </CardContent>
        </Card>
      </div>

      <Tabs value={subTab} onValueChange={(v) => setSubTab(v as SubTab)} variant="pill">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <TabsList>
            <TabsTrigger value="alerts">预警记录</TabsTrigger>
            <TabsTrigger value="zones">检测规则与守护区</TabsTrigger>
            <TabsTrigger value="notify">Bark 与 Webhook 推送</TabsTrigger>
          </TabsList>
          <Button
            type="button"
            size="sm"
            variant="ghost"
            onClick={() => loadOverview(true)}
            className="h-8 px-2.5 text-xs"
          >
            <RefreshCw className="size-3.5" />
            刷新列表
          </Button>
        </div>

        {/* Tab 1: Alert List */}
        <TabsContent value="alerts" className="mt-4 space-y-3">
          <div className="flex flex-wrap items-center gap-1.5">
            {[
              { value: "", label: "全部类型" },
              { value: "fire", label: "明火" },
              { value: "smoke", label: "烟雾" },
              { value: "person_fall", label: "人员跌倒" },
              { value: "trophy_drop", label: "D2 奖杯架" },
              { value: "desk_drop", label: "物品跌落" },
            ].map((opt) => (
              <Button
                key={opt.value || "all"}
                type="button"
                size="sm"
                variant={typeFilter === opt.value ? "primary" : "secondary"}
                onClick={() => setTypeFilter(opt.value)}
                className="h-7 px-2.5 text-xs"
              >
                {opt.label}
              </Button>
            ))}

            <span className="mx-1 h-4 w-px bg-border" />

            {[
              { value: "", label: "全部状态" },
              { value: "open", label: "待处理" },
              { value: "acknowledged", label: "已确认" },
              { value: "false_positive", label: "误报" },
            ].map((opt) => (
              <Button
                key={opt.value || "all-s"}
                type="button"
                size="sm"
                variant={statusFilter === opt.value ? "primary" : "outline"}
                onClick={() => setStatusFilter(opt.value)}
                className="h-7 px-2.5 text-xs"
              >
                {opt.label}
              </Button>
            ))}

            {channelFilter && (
              <Button
                type="button"
                size="sm"
                variant="ghost"
                onClick={() => setChannelFilter("")}
                className="h-7 px-2 text-xs"
              >
                清除通道筛选 D{channelFilter}
              </Button>
            )}

            {openCount > 1 && (
              <div className="ml-auto flex items-center gap-1.5">
                <span className="text-xs text-muted-foreground tabular-nums">{openCount} 条待处理</span>
                <Button
                  type="button"
                  size="sm"
                  variant="outline"
                  onClick={() => handleResolveAll("acknowledged")}
                  className="h-7 px-2.5 text-xs"
                >
                  全部确认
                </Button>
                <Button
                  type="button"
                  size="sm"
                  variant="ghost"
                  onClick={() => handleResolveAll("false_positive")}
                  className="h-7 px-2.5 text-xs"
                >
                  全部误报
                </Button>
              </div>
            )}
          </div>

          {alerts.length === 0 ? (
            <Card variant="muted" size="compact">
              <CardContent className="flex flex-col items-center justify-center gap-2 py-12 text-center">
                <ShieldCheck className="size-8 text-success/80" />
                <p className="text-sm font-medium">当前筛选条件下暂无安全预警</p>
                <p className="max-w-md text-xs text-muted-foreground">
                  系统正在监控已启用通道的明火、烟雾、人员跌倒、D2 奖杯展示架与桌面物品跌落情况。提醒：视觉防火仅为早期辅助预警，不替代独立物理烟感。
                </p>
              </CardContent>
            </Card>
          ) : (
            <div className="grid grid-cols-1 gap-3 lg:grid-cols-2">
              {alerts.map((alert) => {
                const tMeta = ALERT_TYPE_META[alert.alert_type] ?? {
                  label: alert.alert_type,
                  badge: "warning" as AnimatedBadgeStatus,
                  icon: AlertTriangle,
                };
                const sMeta = STATUS_META[alert.status] ?? {
                  label: alert.status,
                  badge: "neutral" as AnimatedBadgeStatus,
                };
                const pMeta = PUSH_META[alert.push_status] ?? {
                  label: alert.push_status,
                  badge: "neutral" as AnimatedBadgeStatus,
                };
                const TypeIcon = tMeta.icon;
                return (
                  <Card key={alert.id} size="compact" variant="outlined" className="overflow-hidden gap-0">
                    <CardContent className="flex flex-col gap-3 sm:flex-row">
                      <button
                        type="button"
                        onClick={() => alert.snapshot_url && setPreviewAlert(alert)}
                        className="group relative aspect-video w-full shrink-0 overflow-hidden rounded-lg bg-muted sm:w-44"
                      >
                        {alert.snapshot_url ? (
                          <img
                            src={alert.snapshot_url}
                            alt={alert.title}
                            loading="lazy"
                            className="h-full w-full object-cover transition-transform group-hover:scale-105"
                          />
                        ) : (
                          <div className="flex h-full w-full items-center justify-center text-muted-foreground">
                            <ImageOff className="size-5" />
                          </div>
                        )}
                      </button>

                      <div className="flex min-w-0 flex-1 flex-col gap-1.5">
                        <div className="flex flex-wrap items-center gap-1.5">
                          <AnimatedBadge status={tMeta.badge} size="sm" icon={<TypeIcon className="size-3" />}>
                            {tMeta.label}
                          </AnimatedBadge>
                          <AnimatedBadge status={sMeta.badge} size="sm" showIcon={false}>
                            {sMeta.label}
                          </AnimatedBadge>
                          <AnimatedBadge status={pMeta.badge} size="sm" showIcon={false}>
                            {pMeta.label}
                          </AnimatedBadge>
                        </div>

                        <div className="flex items-baseline justify-between gap-2">
                          <p className="truncate text-sm font-semibold">{alert.title}</p>
                          <span className="shrink-0 text-[11px] text-muted-foreground tabular-nums">
                            {formatTimeShort(alert.event_time)}
                          </span>
                        </div>

                        <p className="text-xs text-muted-foreground">
                          <button
                            type="button"
                            onClick={() => setChannelFilter(String(alert.channel_id))}
                            className="font-medium text-foreground hover:underline"
                          >
                            {channelLabel(alert.channel_id, alert.channel_name)}
                          </button>
                          {alert.zone_name ? ` · ${alert.zone_name}` : ""}
                          {alert.confidence > 0 ? ` · 置信度 ${Math.round(alert.confidence * 100)}%` : ""}
                        </p>

                        {alert.summary && <p className="text-xs text-muted-foreground">{alert.summary}</p>}
                        {alert.push_detail && (
                          <p className="truncate text-[11px] text-muted-foreground" title={alert.push_detail}>
                            推送：{alert.push_detail}
                          </p>
                        )}

                        <div className="mt-auto flex flex-wrap items-center gap-1.5 pt-1">
                          <Button
                            type="button"
                            size="sm"
                            variant="secondary"
                            onClick={() => onJumpToVideo(alert.channel_id, alert.event_time)}
                            className="h-7 px-2 text-[11px]"
                          >
                            <History className="size-3" />
                            回放
                          </Button>
                          {alert.status !== "acknowledged" && (
                            <Button
                              type="button"
                              size="sm"
                              variant="outline"
                              onClick={() => handleAlertStatus(alert.id, "acknowledged")}
                              className="h-7 px-2 text-[11px]"
                            >
                              <CheckCircle2 className="size-3 text-success" />
                              确认
                            </Button>
                          )}
                          {alert.status !== "false_positive" && (
                            <Button
                              type="button"
                              size="sm"
                              variant="ghost"
                              onClick={() => handleAlertStatus(alert.id, "false_positive")}
                              className="h-7 px-2 text-[11px]"
                            >
                              <XCircle className="size-3" />
                              误报
                            </Button>
                          )}
                          <Button
                            type="button"
                            size="icon"
                            variant="ghost"
                            aria-label="删除预警"
                            onClick={() => handleDeleteAlert(alert.id)}
                            className="ml-auto size-7 text-muted-foreground hover:text-destructive"
                          >
                            <Trash2 className="size-3.5" />
                          </Button>
                        </div>
                      </div>
                    </CardContent>
                  </Card>
                );
              })}
            </div>
          )}
        </TabsContent>

        {/* Tab 2: Rules & ROI Editor */}
        <TabsContent value="zones" className="mt-4 space-y-4">
          {configDraft && (
            <>
              <Card size="compact" variant="outlined">
                <CardHeader>
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div>
                      <CardTitle className="text-sm">检测总开关与通道</CardTitle>
                      <CardDescription className="text-xs">
                        拉取子码流（768×432）低开销常驻分析；关闭或取消某通道后立即释放解码线程。
                      </CardDescription>
                    </div>
                    <label className="flex items-center gap-2 text-xs font-medium">
                      <Switch
                        checked={configDraft.enabled}
                        onCheckedChange={(v) => updateDraft({ enabled: v })}
                        ariaLabel="启用视觉安全预警"
                      />
                      <span>{configDraft.enabled ? "已开启" : "已暂停"}</span>
                    </label>
                  </div>
                </CardHeader>
                <CardContent className="space-y-4">
                  <div className="flex flex-wrap gap-1.5">
                    {channels.map((ch) => {
                      const active = configDraft.channels.includes(ch.channel_id);
                      const st = workerStatus?.channels[String(ch.channel_id)]?.state;
                      return (
                        <Button
                          key={ch.channel_id}
                          type="button"
                          size="sm"
                          variant={active ? "primary" : "secondary"}
                          onClick={() => toggleMonitorChannel(ch.channel_id)}
                          className="h-7 px-2.5 text-xs"
                        >
                          <span
                            className={cn(
                              "size-1.5 rounded-full",
                              st === "running"
                                ? "bg-emerald-400"
                                : active
                                  ? "bg-amber-300"
                                  : "bg-muted-foreground/50",
                            )}
                          />
                          {channelLabel(ch.channel_id, ch.name)}
                        </Button>
                      );
                    })}
                  </div>

                  <InlineSlider
                    label="同一通道同类告警的最短间隔"
                    min={10}
                    max={300}
                    step={10}
                    value={configDraft.cooldown_sec}
                    onValueChange={(v) => updateDraft({ cooldown_sec: Math.round(v) })}
                    format={(v) => `${Math.round(v)} 秒`}
                    showTicks={false}
                    className="bg-muted"
                  />

                  <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
                    {/* Fire/Smoke */}
                    <div className="space-y-2.5 rounded-xl bg-muted p-3">
                      <div className="flex items-center justify-between">
                        <span className="flex items-center gap-1.5 text-xs font-semibold">
                          <Flame className="size-3.5 text-destructive" />
                          明火 / 烟雾预警
                        </span>
                        <Switch
                          checked={configDraft.fire_enabled}
                          onCheckedChange={(v) => updateDraft({ fire_enabled: v })}
                          ariaLabel="启用明火与烟雾预警"
                          className="origin-right scale-75"
                        />
                      </div>
                      <InlineSlider
                        label="明火置信度"
                        min={0.2}
                        max={0.6}
                        step={0.01}
                        value={configDraft.fire_conf}
                        onValueChange={(v) => updateDraft({ fire_conf: Math.round(v * 100) / 100 })}
                        format={(v) => v.toFixed(2)}
                        showTicks={false}
                        className="bg-background"
                      />
                      <InlineSlider
                        label="烟雾置信度"
                        min={0.3}
                        max={0.7}
                        step={0.01}
                        value={configDraft.smoke_conf}
                        onValueChange={(v) => updateDraft({ smoke_conf: Math.round(v * 100) / 100 })}
                        format={(v) => v.toFixed(2)}
                        showTicks={false}
                        className="bg-background"
                      />
                      <InlineSlider
                        label="确认次数"
                        min={2}
                        max={6}
                        step={1}
                        value={configDraft.fire_confirm_frames}
                        onValueChange={(v) => updateDraft({ fire_confirm_frames: Math.round(v) })}
                        format={(v) => `${Math.round(v)} 次`}
                        showTicks={false}
                        className="bg-background"
                      />
                      <p className="text-[11px] text-muted-foreground">
                        只有画面持续变化的目标才会告警，静止的反光和橙色物品已自动排除。建议保持默认值，调高会漏报真实火情；固定误报请画防火屏蔽区。
                      </p>
                    </div>

                    {/* Person Fall */}
                    <div className="space-y-2.5 rounded-xl bg-muted p-3">
                      <div className="flex items-center justify-between">
                        <span className="flex items-center gap-1.5 text-xs font-semibold">
                          <PersonStanding className="size-3.5 text-destructive" />
                          人员跌倒预警（Pose）
                        </span>
                        <Switch
                          checked={configDraft.fall_enabled}
                          onCheckedChange={(v) => updateDraft({ fall_enabled: v })}
                          ariaLabel="启用人员跌倒预警"
                          className="origin-right scale-75"
                        />
                      </div>
                      <InlineSlider
                        label="姿态置信度"
                        min={0.25}
                        max={0.85}
                        step={0.01}
                        value={configDraft.fall_conf}
                        onValueChange={(v) => updateDraft({ fall_conf: Math.round(v * 100) / 100 })}
                        format={(v) => v.toFixed(2)}
                        showTicks={false}
                        className="bg-background"
                      />
                      <InlineSlider
                        label="持续倒地确认"
                        min={1.0}
                        max={10.0}
                        step={0.5}
                        value={configDraft.fall_confirm_sec}
                        onValueChange={(v) => updateDraft({ fall_confirm_sec: Math.round(v * 10) / 10 })}
                        format={(v) => `${v.toFixed(1)} 秒`}
                        showTicks={false}
                        className="bg-background"
                      />
                      <p className="text-[11px] text-muted-foreground">
                        倒地的人姿态分通常偏低，置信度调得过高会漏报。
                      </p>
                    </div>

                    {/* Trophy */}
                    <div className="space-y-2.5 rounded-xl bg-muted p-3">
                      <div className="flex items-center justify-between">
                        <span className="flex items-center gap-1.5 text-xs font-semibold">
                          <Trophy className="size-3.5 text-amber-500" />
                          D2 奖杯/展架专项预警
                        </span>
                        <Switch
                          checked={configDraft.trophy_enabled}
                          onCheckedChange={(v) => updateDraft({ trophy_enabled: v })}
                          ariaLabel="启用奖杯展架预警"
                          className="origin-right scale-75"
                        />
                      </div>
                      <InlineSlider
                        label="变动灵敏度"
                        min={0.15}
                        max={0.95}
                        step={0.05}
                        value={configDraft.trophy_sensitivity}
                        onValueChange={(v) => updateDraft({ trophy_sensitivity: Math.round(v * 100) / 100 })}
                        format={(v) => v.toFixed(2)}
                        showTicks={false}
                        className="bg-background"
                      />
                      <p className="text-[11px] text-muted-foreground">
                        物品缺失或倾倒持续 6 秒后告警；开关灯、反光变化和有人经过不会触发。
                      </p>
                    </div>

                    {/* Desk Drop */}
                    <div className="space-y-2.5 rounded-xl bg-muted p-3">
                      <div className="flex items-center justify-between">
                        <span className="flex items-center gap-1.5 text-xs font-semibold">
                          <PackageOpen className="size-3.5 text-sky-500" />
                          桌面物品跌落预警
                        </span>
                        <Switch
                          checked={configDraft.desk_drop_enabled}
                          onCheckedChange={(v) => updateDraft({ desk_drop_enabled: v })}
                          ariaLabel="启用桌面物品跌落预警"
                          className="origin-right scale-75"
                        />
                      </div>
                      <InlineSlider
                        label="下落灵敏度"
                        min={0.15}
                        max={0.95}
                        step={0.05}
                        value={configDraft.desk_drop_sensitivity}
                        onValueChange={(v) => updateDraft({ desk_drop_sensitivity: Math.round(v * 100) / 100 })}
                        format={(v) => v.toFixed(2)}
                        showTicks={false}
                        className="bg-background"
                      />
                      <p className="text-[11px] text-muted-foreground">
                        物体加速下落并停在落点才告警。画面中很小或与地面颜色接近的物品可能漏检。
                      </p>
                    </div>
                  </div>
                </CardContent>
              </Card>

              <Card size="compact" variant="outlined">
                <CardHeader>
                  <CardTitle className="text-sm">守护区与防火屏蔽区编辑</CardTitle>
                  <CardDescription className="text-xs">
                    已根据 D1–D8 实拍画面预置 D2 奖杯架、鱼池/球灯防火屏蔽、D4 消防栓屏蔽、D5 橘色袋与电饭煲屏蔽及各桌面守护区，可按需微调。
                  </CardDescription>
                </CardHeader>
                <CardContent className="space-y-4">
                  <SafetyRoiEditor
                    channels={channels}
                    zonesByChannel={configDraft.channel_zones}
                    onChange={(next) => updateDraft({ channel_zones: next })}
                    onToast={onToast}
                  />
                  <div className="flex justify-end">
                    <StatefulButton
                      size="sm"
                      state={saveState}
                      loadingText="保存中..."
                      successText="已保存"
                      errorText="失败"
                      icon={<Save className="size-3.5" />}
                      onClick={() => handleSaveConfig("zones")}
                    >
                      保存规则与守护区
                    </StatefulButton>
                  </div>
                </CardContent>
              </Card>
            </>
          )}
        </TabsContent>

        {/* Tab 3: Bark & Webhook */}
        <TabsContent value="notify" className="mt-4 space-y-4">
          {configDraft && (
            <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
              <Card size="compact" variant="outlined">
                <CardHeader>
                  <div className="flex items-center justify-between gap-2">
                    <div>
                      <CardTitle className="text-sm">Bark 推送（iOS）</CardTitle>
                      <CardDescription className="text-xs">
                        使用 Bark API V2（POST /push），支持粘贴完整 URL 自动提取 Device Key。
                      </CardDescription>
                    </div>
                    <Switch
                      checked={configDraft.bark_enabled}
                      onCheckedChange={(v) => updateDraft({ bark_enabled: v })}
                      ariaLabel="启用 Bark 推送"
                    />
                  </div>
                </CardHeader>
                <CardContent className="space-y-3">
                  <Input
                    label="Bark 服务地址"
                    placeholder={envDefaults?.bark_server_url || "https://api.day.app"}
                    value={configDraft.bark_server_url}
                    onChange={(v) => updateDraft({ bark_server_url: v })}
                  />
                  <Input
                    label="Device Key（多个可用逗号分隔）"
                    placeholder={
                      envDefaults?.bark_device_key_set
                        ? "已从环境变量加载（填写此处将覆盖）"
                        : "例如 your-bark-device-key"
                    }
                    value={configDraft.bark_device_key}
                    onChange={(v) => updateDraft({ bark_device_key: v })}
                  />
                  <div className="grid grid-cols-2 gap-3">
                    <Input
                      label="通知分组 (group)"
                      placeholder={envDefaults?.bark_group || "智慧办公室预警"}
                      value={configDraft.bark_group}
                      onChange={(v) => updateDraft({ bark_group: v })}
                    />
                    <Input
                      label="TTL（秒）"
                      type="number"
                      placeholder={String(envDefaults?.bark_ttl || 600)}
                      value={String(configDraft.bark_ttl ?? 600)}
                      onChange={(v) => {
                        const n = Number(v);
                        if (Number.isFinite(n)) updateDraft({ bark_ttl: Math.max(60, Math.min(86400, Math.round(n))) });
                      }}
                    />
                  </div>
                  <label className="flex items-center gap-2 text-xs text-muted-foreground">
                    <Switch
                      checked={configDraft.bark_critical_for_fire_fall}
                      onCheckedChange={(v) => updateDraft({ bark_critical_for_fire_fall: v })}
                      ariaLabel="明火烟雾与跌倒使用重要警告"
                      className="origin-left scale-75"
                    />
                    <span>明火/烟雾/跌倒使用 iOS 重要警告（critical，可突破静音）</span>
                  </label>
                  <Input
                    label="公网访问根地址（可选）"
                    placeholder={envDefaults?.public_base_url || "例如 https://office.rhdata.cn"}
                    value={configDraft.public_base_url}
                    onChange={(v) => updateDraft({ public_base_url: v })}
                  />
                  <p className="text-[11px] text-muted-foreground">
                    填写公网地址后，Bark 通知将自动附带点击跳转链接和 HMAC 签名的告警抓图预览。
                  </p>
                </CardContent>
              </Card>

              <Card size="compact" variant="outlined">
                <CardHeader>
                  <div className="flex items-center justify-between gap-2">
                    <div>
                      <CardTitle className="text-sm">通用 JSON Webhook（可选）</CardTitle>
                      <CardDescription className="text-xs">
                        用于同时转发给飞书/自建自动化（Windmill、n8n、Home Assistant 等）。
                      </CardDescription>
                    </div>
                    <Switch
                      checked={configDraft.webhook_enabled}
                      onCheckedChange={(v) => updateDraft({ webhook_enabled: v })}
                      ariaLabel="启用通用 Webhook"
                    />
                  </div>
                </CardHeader>
                <CardContent className="space-y-3">
                  <Input
                    label="Webhook URL"
                    placeholder={
                      envDefaults?.webhook_url_set
                        ? "已从环境变量加载（填写此处将覆盖）"
                        : "https://example.com/webhook"
                    }
                    value={configDraft.webhook_url}
                    onChange={(v) => updateDraft({ webhook_url: v })}
                  />
                  <Input
                    label="签名密钥 Secret（可选，写入 X-Signature-256）"
                    type="password"
                    placeholder="留空则不签名"
                    value={configDraft.webhook_secret}
                    onChange={(v) => updateDraft({ webhook_secret: v })}
                  />

                  <div className="flex flex-wrap items-center gap-2 pt-2">
                    <StatefulButton
                      size="sm"
                      variant="secondary"
                      state={testState}
                      loadingText="发送中..."
                      successText="已送达"
                      errorText="失败"
                      icon={<Send className="size-3.5" />}
                      onClick={handleTestNotify}
                    >
                      发送测试推送
                    </StatefulButton>
                    <StatefulButton
                      size="sm"
                      state={saveState}
                      loadingText="保存中..."
                      successText="已保存"
                      errorText="失败"
                      icon={<Save className="size-3.5" />}
                      onClick={() => handleSaveConfig("notify")}
                    >
                      保存通知配置
                    </StatefulButton>
                  </div>

                  {testResult && (
                    <div className="space-y-1 rounded-xl bg-muted p-3 text-xs">
                      <p className="font-medium">测试结果：{testResult.ok ? "连通正常" : "推送未成功"}</p>
                      <p className="text-muted-foreground">Bark：{testResult.bark.detail}</p>
                      <p className="text-muted-foreground">Webhook：{testResult.webhook.detail}</p>
                    </div>
                  )}
                </CardContent>
              </Card>
            </div>
          )}
        </TabsContent>
      </Tabs>

      {/* Snapshot Enlarge Modal */}
      <CenterMorphModal open={previewAlert !== null} onOpenChange={(o) => !o && setPreviewAlert(null)}>
        <CenterMorphModalContent
          ariaLabel="告警抓图预览"
          className="max-w-3xl p-4"
          dismissLabel="关闭抓图预览"
        >
          {previewAlert && (
            <div className="space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2 pr-8">
                <div>
                  <h3 className="text-sm font-semibold">{previewAlert.title}</h3>
                  <p className="text-xs text-muted-foreground">
                    {channelLabel(previewAlert.channel_id, previewAlert.channel_name)} ·{" "}
                    {previewAlert.zone_name || "全画面"} · {formatTimeShort(previewAlert.event_time)}
                  </p>
                </div>
                <Button
                  type="button"
                  size="sm"
                  variant="secondary"
                  onClick={() => {
                    const ch = previewAlert.channel_id;
                    const tm = previewAlert.event_time;
                    setPreviewAlert(null);
                    onJumpToVideo(ch, tm);
                  }}
                >
                  <History className="size-3.5" />
                  跳转回放录像
                </Button>
              </div>
              {previewAlert.snapshot_url && (
                <img
                  src={previewAlert.snapshot_url}
                  alt={previewAlert.title}
                  className="max-h-[70vh] w-full rounded-xl bg-muted object-contain"
                />
              )}
              <div className="flex flex-wrap items-center justify-between gap-2">
                <p className="text-xs text-muted-foreground">{previewAlert.summary}</p>
                {previewAlert.status === "open" && (
                  <div className="flex gap-1.5">
                    <Button
                      type="button"
                      size="sm"
                      variant="outline"
                      onClick={() => {
                        handleAlertStatus(previewAlert.id, "acknowledged");
                        setPreviewAlert(null);
                      }}
                    >
                      <CheckCircle2 className="size-3.5 text-success" />
                      确认
                    </Button>
                    <Button
                      type="button"
                      size="sm"
                      variant="ghost"
                      onClick={() => {
                        handleAlertStatus(previewAlert.id, "false_positive");
                        setPreviewAlert(null);
                      }}
                    >
                      <XCircle className="size-3.5" />
                      误报
                    </Button>
                  </div>
                )}
              </div>
            </div>
          )}
        </CenterMorphModalContent>
      </CenterMorphModal>
    </div>
  );
}
