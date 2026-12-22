import {
  Activity,
  AudioLines,
  Bot,
  Camera,
  ChevronsUpDown,
  History,
  LogOut,
  Menu,
  MessageSquareText,
  Moon,
  RefreshCw,
  ShieldAlert,
  Sun,
  Undo2,
  UserCheck,
} from "lucide-react";
import { lazy, Suspense, useCallback, useEffect, useRef, useState, type ReactNode } from "react";
import { AnimatedBadge } from "@/components/motion/animated-badge";
import {
  AnimatedToastStack,
  useAnimatedToastStack,
} from "@/components/motion/animated-toast-stack";
import { AnimatedSidebarTrigger, useAnimatedSidebar } from "@/components/motion/animated-sidebar";
import { Button } from "@/components/motion/button/base";
import { StatefulButton, type ButtonState } from "@/components/motion/button/stateful";
import { Input } from "@/components/motion/input";
import { Loader } from "@/components/motion/loader";
import {
  MorphPopover,
  MorphPopoverContent,
  MorphPopoverTrigger,
} from "@/components/motion/popover-morph";
import {
  WorkspaceSidebar,
  type WorkspaceSidebarGroup,
  type WorkspaceSidebarProps,
} from "@/components/workspace/workspace-sidebar";
import { WorkspaceSidebarShell } from "@/components/workspace/workspace-sidebar-shell";
import {
  api,
  formatTimeShort,
  parseIsoToDateAndSec,
  UnauthorizedError,
  type BackfillJob,
  type ChannelItem,
  type DashboardData,
  type OccupancyEvent,
  type OccupancySample,
  type PlaybackJumpTarget,
  type RecordingItem,
  type SummaryItem,
  type SystemHealth,
  type TranscriptItem,
} from "@/lib/api";
import { cn } from "@/lib/utils";

type SectionId = "overview" | "people" | "safety" | "playback" | "conversations" | "recordings" | "assistant";

// Each page ships as its own chunk; the shell and data layer stay in the entry.
const panelLoaders = {
  overview: () => import("@/components/office/overview-panel"),
  people: () => import("@/components/office/people-panel"),
  safety: () => import("@/components/office/safety-panel"),
  playback: () => import("@/components/office/playback-panel"),
  conversations: () => import("@/components/office/conversations-panel"),
  recordings: () => import("@/components/office/recordings-panel"),
  assistant: () => import("@/components/office/assistant-panel"),
} satisfies Record<SectionId, () => Promise<unknown>>;
const OverviewPanel = lazy(() => panelLoaders.overview().then((m) => ({ default: m.OverviewPanel })));
const PeoplePanel = lazy(() => panelLoaders.people().then((m) => ({ default: m.PeoplePanel })));
const SafetyPanel = lazy(() => panelLoaders.safety().then((m) => ({ default: m.SafetyPanel })));
const PlaybackPanel = lazy(() => panelLoaders.playback().then((m) => ({ default: m.PlaybackPanel })));
const ConversationsPanel = lazy(() =>
  panelLoaders.conversations().then((m) => ({ default: m.ConversationsPanel })),
);
const RecordingsPanel = lazy(() => panelLoaders.recordings().then((m) => ({ default: m.RecordingsPanel })));
const AssistantPanel = lazy(() => panelLoaders.assistant().then((m) => ({ default: m.AssistantPanel })));
const LoginScreen = lazy(() =>
  import("@/components/office/login-screen").then((m) => ({ default: m.LoginScreen })),
);

/** Warm the remaining page chunks once the first page is on screen, so switching never waits. */
function prefetchPanels() {
  const run = () => {
    for (const load of Object.values(panelLoaders)) load().catch(() => {});
  };
  if ("requestIdleCallback" in window) window.requestIdleCallback(run, { timeout: 4000 });
  else setTimeout(run, 1500);
}

function CenteredLoader({ fullScreen = false }: { fullScreen?: boolean }) {
  return (
    <div className={cn("flex items-center justify-center", fullScreen ? "min-h-screen bg-bg" : "h-full")}>
      <Loader variant="spinner" size={36} />
    </div>
  );
}

/** Sections that display door/person derived data and need refetches on those events. */
function isPeopleSection(id: SectionId): boolean {
  return id === "overview" || id === "people";
}
/** door_event / person_update bursts are coalesced into one refetch per window. */
const PEOPLE_REFRESH_DELAY_MS = 10_000;

function channelTotals(channels: ChannelItem[]) {
  let current_total = 0;
  let counted_channels = 0;
  let audio_active_channels = 0;
  for (const ch of channels) {
    if (ch.count_enabled) {
      counted_channels += 1;
      current_total += ch.count;
    }
    if (ch.audio_enabled) audio_active_channels += 1;
  }
  return { current_total, counted_channels, audio_active_channels };
}

// Mirrors the backend dashboard formulas (max / mean rounded to 0.1).
function historyStats(history: OccupancySample[], fallback: number) {
  if (!history.length) return { peak_count: fallback, avg_count: fallback };
  let peak = history[0].total_count;
  let sum = 0;
  for (const s of history) {
    if (s.total_count > peak) peak = s.total_count;
    sum += s.total_count;
  }
  return { peak_count: peak, avg_count: Math.round((sum / history.length) * 10) / 10 };
}

function applyOccupancyEvent(prev: DashboardData, ev: OccupancyEvent): DashboardData {
  const updates = new Map((ev.channels ?? []).map((u) => [u.channel_id, u]));
  const channels = updates.size
    ? prev.channels.map((ch) => {
        const u = updates.get(ch.channel_id);
        if (!u) return ch;
        return {
          ...ch,
          count: u.count,
          raw_count: u.raw_count,
          boxes: u.boxes,
          ignored_boxes: u.ignored_boxes,
          inference_ms: u.inference_ms,
          vision_error: u.vision_error,
          sampled_at: u.sampled_at,
          has_snapshot: ch.has_snapshot || !u.vision_error,
        };
      })
    : prev.channels;

  let history = prev.occupancy_history;
  const sample = ev.sample;
  if (sample && sample.date_str === prev.date) {
    const last = history[history.length - 1];
    if (last?.id === sample.id) {
      history = [...history.slice(0, -1), sample];
    } else {
      const idx = history.findIndex((s) => s.id === sample.id);
      if (idx >= 0) {
        history = history.slice();
        history[idx] = sample;
      } else {
        history = [...history, sample];
      }
    }
  }

  return {
    ...prev,
    channels,
    current_total: ev.total_count,
    last_poll_at: ev.sampled_at || prev.last_poll_at,
    occupancy_history: history,
    ...historyStats(history, ev.total_count),
  };
}

const SECTIONS: Record<SectionId, { label: string; description: string; icon: ReactNode }> = {
  overview: {
    label: "实时人数与画面",
    description: "8 路摄像机定时抓图统计在场人数，查看检测框、今日趋势与各通道画面",
    icon: <Camera />,
  },
  people: {
    label: "人员与出入",
    description: "D6 大门人脸与当日衣着 Re-ID 判定进出，核对在场名单与人员档案",
    icon: <UserCheck />,
  },
  safety: {
    label: "安全预警",
    description: "8 路子码流实时检测明火、烟雾、人员跌倒、D2 奖杯架与物品跌落，支持 Bark / Webhook 推送",
    icon: <ShieldAlert />,
  },
  playback: {
    label: "视频回放",
    description: "直连 NVR 硬盘录像，按时间轴回看任意时刻并导出片段",
    icon: <History />,
  },
  conversations: {
    label: "今日聊了什么",
    description: "AI 总结当日对话要点，逐句查看转写并试听原声",
    icon: <MessageSquareText />,
  },
  recordings: {
    label: "录音库与回溯",
    description: "连续录音分段存档，回溯 NVR 历史音轨并重新识别",
    icon: <AudioLines />,
  },
  assistant: {
    label: "AI 对话问答",
    description: "基于当日转写记录向本地大模型提问",
    icon: <Bot />,
  },
};

const THEME_STORAGE_KEY = "office-monitor-theme";

function inferenceLabel(provider?: string): string {
  if (provider === "cuda") return "GPU 推理";
  if (provider === "mixed") return "GPU + CPU 推理";
  if (provider === "cpu") return "CPU 推理";
  return "推理设备检测中";
}

function StatusDot({ ok, className }: { ok: boolean; className?: string }) {
  return (
    <span
      aria-hidden="true"
      className={cn("size-2 shrink-0 rounded-full", ok ? "bg-success" : "bg-warning", className)}
    />
  );
}

interface SidebarFooterProps {
  system?: SystemHealth;
  sseOnline: boolean;
  username: string;
  isDark: boolean;
  onToggleTheme: () => void;
  onLogout: () => void;
}

/** Rendered inside the sidebar tree so it can read the rail's collapsed state. */
function SidebarFooter({ system, sseOnline, username, isDark, onToggleTheme, onLogout }: SidebarFooterProps) {
  const { open, isMobile } = useAnimatedSidebar();
  const compact = !open && !isMobile;
  const [statusOpen, setStatusOpen] = useState(false);
  const [accountOpen, setAccountOpen] = useState(false);

  const services = [
    {
      key: "nvr",
      label: "海康 NVR",
      ok: Boolean(system?.nvr.reachable),
      detail: system?.nvr.reachable ? system.nvr.model || "在线" : system?.nvr.error || "离线",
    },
    {
      key: "asr",
      label: "FunASR 语音识别",
      ok: Boolean(system?.asr?.reachable),
      detail: system?.asr?.reachable ? system.asr.model || "在线" : system?.asr?.error || "离线",
    },
    {
      key: "llm",
      label: "vLLM 大模型",
      ok: Boolean(system?.llm.reachable),
      detail: system?.llm.reachable ? system.llm.model || "在线" : system?.llm.error || "离线",
    },
    {
      key: "sse",
      label: "实时推送",
      ok: sseOnline,
      detail: sseOnline ? "已连接" : "重连中",
    },
  ];
  const failing = system ? services.filter((s) => !s.ok).length : 0;
  const statusText = !system ? "正在检查服务…" : failing ? `${failing} 项服务异常` : "服务全部在线";
  const initial = (username || "管").slice(0, 1).toUpperCase();

  const rowClass =
    "flex h-9 w-full items-center gap-2 overflow-hidden rounded-lg px-2 text-left text-xs outline-none transition-colors hover:bg-foreground/5 focus-visible:ring-2 focus-visible:ring-ring";

  return (
    <div className="flex w-full flex-col gap-1">
      <MorphPopover open={statusOpen} onOpenChange={setStatusOpen} className="w-full">
        <MorphPopoverTrigger>
          <button type="button" aria-label={`系统状态：${statusText}`} className={rowClass}>
            <span className="grid size-5 shrink-0 place-items-center">
              <StatusDot ok={Boolean(system) && failing === 0} />
            </span>
            {!compact && (
              <>
                <span className="min-w-0 flex-1 truncate text-muted-foreground">{statusText}</span>
                <ChevronsUpDown className="size-3.5 shrink-0 text-muted-foreground" />
              </>
            )}
          </button>
        </MorphPopoverTrigger>
        <MorphPopoverContent side="top" align="start" sideOffset={10} className="w-72 p-1.5">
          <p className="px-2.5 pb-1 pt-2 text-[11px] font-medium text-muted-foreground">系统状态</p>
          <ul className="flex flex-col">
            {services.map((s) => (
              <li key={s.key} className="flex items-center gap-2.5 rounded-lg px-2.5 py-2">
                <StatusDot ok={s.ok} />
                <span className="shrink-0 text-xs font-medium">{s.label}</span>
                <span className="ml-auto min-w-0 truncate text-[11px] text-muted-foreground" title={s.detail}>
                  {s.detail}
                </span>
              </li>
            ))}
          </ul>
          <div className="my-1 h-px bg-border" />
          <p className="px-2.5 py-2 text-[11px] text-muted-foreground">
            {inferenceLabel(system?.inference_provider)}
            {system?.ffmpeg_nvdec ? " · NVDEC 硬解" : ""}
            {system?.ffmpeg_nvenc ? " · NVENC 硬编" : ""}
          </p>
        </MorphPopoverContent>
      </MorphPopover>

      <MorphPopover open={accountOpen} onOpenChange={setAccountOpen} className="w-full">
        <MorphPopoverTrigger>
          <button type="button" aria-label="账户菜单" className={rowClass}>
            <span className="grid size-6 shrink-0 place-items-center rounded-full bg-primary text-[11px] font-semibold text-primary-foreground">
              {initial}
            </span>
            {!compact && (
              <>
                <span className="min-w-0 flex-1">
                  <span className="block truncate text-xs font-medium text-foreground">{username || "管理员"}</span>
                </span>
                <ChevronsUpDown className="size-3.5 shrink-0 text-muted-foreground" />
              </>
            )}
          </button>
        </MorphPopoverTrigger>
        <MorphPopoverContent side="top" align="start" sideOffset={10} role="menu" className="w-52 p-1.5">
          <button
            type="button"
            role="menuitem"
            onClick={() => {
              onToggleTheme();
              setAccountOpen(false);
            }}
            className="flex w-full items-center gap-2.5 rounded-lg px-2.5 py-2 text-left text-xs outline-none transition-colors hover:bg-muted/60 focus-visible:bg-muted/60"
          >
            {isDark ? <Sun className="size-3.5 text-muted-foreground" /> : <Moon className="size-3.5 text-muted-foreground" />}
            {isDark ? "切换到浅色主题" : "切换到深色主题"}
          </button>
          <button
            type="button"
            role="menuitem"
            onClick={() => {
              setAccountOpen(false);
              onLogout();
            }}
            className="flex w-full items-center gap-2.5 rounded-lg px-2.5 py-2 text-left text-xs text-destructive outline-none transition-colors hover:bg-muted/60 focus-visible:bg-muted/60"
          >
            <LogOut className="size-3.5" />
            退出登录
          </button>
        </MorphPopoverContent>
      </MorphPopover>
    </div>
  );
}

function OfficeSidebar(props: Omit<WorkspaceSidebarProps, "footer"> & SidebarFooterProps) {
  const { system, sseOnline, username, isDark, onToggleTheme, onLogout, ...sidebar } = props;
  return (
    <WorkspaceSidebar
      {...sidebar}
      footer={
        <SidebarFooter
          system={system}
          sseOnline={sseOnline}
          username={username}
          isDark={isDark}
          onToggleTheme={onToggleTheme}
          onLogout={onLogout}
        />
      }
    />
  );
}

export default function App() {
  const [authState, setAuthState] = useState<"checking" | "unauth" | "authed">("checking");
  const [activeSection, setActiveSection] = useState<SectionId>(() => {
    try {
      const sec = new URLSearchParams(window.location.search).get("section");
      if (sec === "safety" || sec === "people" || sec === "playback" || sec === "conversations" || sec === "recordings" || sec === "assistant") {
        return sec;
      }
    } catch {
      // ignore
    }
    return "overview";
  });
  // Push notifications link to ?section=safety&alert=<id>
  const [linkedAlertId, setLinkedAlertId] = useState<number | null>(() => {
    const id = Number(new URLSearchParams(window.location.search).get("alert"));
    return Number.isInteger(id) && id > 0 ? id : null;
  });
  const [selectedDate, setSelectedDate] = useState("");
  const [dashboard, setDashboard] = useState<DashboardData | null>(null);
  const [sseOnline, setSseOnline] = useState(false);
  const [refreshBtnState, setRefreshBtnState] = useState<ButtonState>("idle");
  const [isDark, setIsDark] = useState(() => document.documentElement.classList.contains("dark"));
  const [username, setUsername] = useState("");
  const [playbackJump, setPlaybackJump] = useState<PlaybackJumpTarget | null>(null);
  const [peopleRefreshSignal, setPeopleRefreshSignal] = useState(0);
  const [safetyRefreshSignal, setSafetyRefreshSignal] = useState(0);

  const { toasts, showToast, dismissToast } = useAnimatedToastStack({
    defaultDuration: 3200,
    limit: 4,
  });

  const notify = useCallback(
    (title: string, status: "info" | "success" | "error" = "info") => {
      showToast({ title, status });
    },
    [showToast],
  );

  const fetchDashboard = useCallback(async (dateOverride?: string) => {
    try {
      const target = dateOverride !== undefined ? dateOverride : selectedDate || undefined;
      const data = await api.dashboard(target);
      setDashboard(data);
      if (!selectedDate) {
        setSelectedDate(data.date);
      }
    } catch (err) {
      if (err instanceof UnauthorizedError) {
        setAuthState("unauth");
        return;
      }
      throw err;
    }
  }, [selectedDate]);

  // The SSE subscription lives for the whole session; handlers read the latest
  // view state through refs instead of reconnecting on every change.
  const fetchDashboardRef = useRef(fetchDashboard);
  fetchDashboardRef.current = fetchDashboard;
  const activeSectionRef = useRef(activeSection);
  activeSectionRef.current = activeSection;
  const viewingTodayRef = useRef(true);
  viewingTodayRef.current = !selectedDate || selectedDate === dashboard?.today;
  const peopleStaleRef = useRef(false);
  const peopleTimerRef = useRef<number | null>(null);

  const flushPeopleRefresh = useCallback(() => {
    peopleStaleRef.current = false;
    setPeopleRefreshSignal((n) => n + 1);
    if (viewingTodayRef.current) {
      fetchDashboardRef.current().catch(() => {});
    }
  }, []);

  const selectSection = useCallback(
    (id: SectionId) => {
      setActiveSection(id);
      if (isPeopleSection(id) && peopleStaleRef.current) {
        flushPeopleRefresh();
      }
    },
    [flushPeopleRefresh],
  );

  useEffect(() => {
    api
      .me()
      .then(async (res) => {
        if (res.authenticated) {
          setUsername(res.username ?? "");
          setAuthState("authed");
          await fetchDashboard("");
        } else {
          setAuthState("unauth");
        }
      })
      .catch(() => setAuthState("unauth"));
    // Run once on initial mount
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    if (authState !== "authed") return;
    const es = new EventSource("/api/events");

    es.onopen = () => setSseOnline(true);
    es.onerror = () => setSseOnline(false);

    es.addEventListener("occupancy", (ev) => {
      try {
        const payload = JSON.parse(ev.data) as OccupancyEvent;
        setDashboard((prev) => {
          if (!prev || payload.date_str !== prev.date) return prev;
          return applyOccupancyEvent(prev, payload);
        });
      } catch {
        // ignore malformed payload
      }
    });

    es.addEventListener("transcript", (ev) => {
      try {
        const row = JSON.parse(ev.data) as TranscriptItem;
        setDashboard((prev) => {
          if (!prev || row.date_str !== prev.date) return prev;
          if (prev.transcripts.some((t) => t.id === row.id)) return prev;
          return {
            ...prev,
            transcript_count: prev.transcript_count + 1,
            transcripts: [row, ...prev.transcripts].slice(0, 300),
          };
        });
      } catch {
        // ignore malformed payload
      }
    });

    es.addEventListener("recording", (ev) => {
      try {
        const rec = JSON.parse(ev.data) as RecordingItem;
        setDashboard((prev) => {
          if (!prev || rec.date_str !== prev.date) return prev;
          if (prev.recordings.some((r) => r.id === rec.id)) return prev;
          return {
            ...prev,
            recording_count: prev.recording_count + 1,
            recordings: [rec, ...prev.recordings].slice(0, 200),
          };
        });
      } catch {
        // ignore malformed payload
      }
    });

    es.addEventListener("backfill", (ev) => {
      try {
        const job = JSON.parse(ev.data) as BackfillJob;
        setDashboard((prev) => {
          if (!prev) return prev;
          const others = prev.backfill_jobs.filter((j) => j.id !== job.id);
          return { ...prev, backfill_jobs: [job, ...others].slice(0, 10) };
        });
      } catch {
        // ignore
      }
    });

    es.addEventListener("summary", (ev) => {
      try {
        const s = JSON.parse(ev.data) as SummaryItem;
        setDashboard((prev) => {
          if (!prev || s.date_str !== prev.date || s.scope !== "all") return prev;
          return { ...prev, latest_summary: s };
        });
      } catch {
        // ignore
      }
    });

    const onPeopleChange = () => {
      if (!isPeopleSection(activeSectionRef.current)) {
        peopleStaleRef.current = true;
        return;
      }
      if (peopleTimerRef.current !== null) return;
      peopleTimerRef.current = window.setTimeout(() => {
        peopleTimerRef.current = null;
        if (isPeopleSection(activeSectionRef.current)) {
          flushPeopleRefresh();
        } else {
          peopleStaleRef.current = true;
        }
      }, PEOPLE_REFRESH_DELAY_MS);
    };
    es.addEventListener("door_event", onPeopleChange);
    es.addEventListener("person_update", onPeopleChange);

    es.addEventListener("safety_alert", (ev) => {
      try {
        const alert = JSON.parse(ev.data) as { id?: number; title?: string; channel_id?: number; date_str?: string };
        notify(`安全预警：D${alert.channel_id ?? "?"} ${alert.title ?? ""}`.trim(), "error");
        setSafetyRefreshSignal((n) => n + 1);
        setDashboard((prev) => {
          if (!prev || (alert.date_str && alert.date_str !== prev.date)) return prev;
          return {
            ...prev,
            safety_today_alerts: (prev.safety_today_alerts ?? 0) + 1,
            safety_open_alerts: (prev.safety_open_alerts ?? 0) + 1,
          };
        });
      } catch {
        // ignore
      }
    });
    es.addEventListener("safety_alert_update", () => {
      setSafetyRefreshSignal((n) => n + 1);
    });

    return () => {
      es.close();
      setSseOnline(false);
      if (peopleTimerRef.current !== null) {
        window.clearTimeout(peopleTimerRef.current);
        peopleTimerRef.current = null;
      }
    };
  }, [authState, flushPeopleRefresh]);

  const dashboardReady = dashboard !== null;
  useEffect(() => {
    if (dashboardReady) prefetchPanels();
  }, [dashboardReady]);

  const handleChannelUpdated = useCallback((updated: ChannelItem) => {
    setDashboard((prev) => {
      if (!prev) return prev;
      const channels = prev.channels.map((ch) =>
        ch.channel_id === updated.channel_id ? { ...ch, ...updated } : ch,
      );
      return { ...prev, channels, ...channelTotals(channels) };
    });
  }, []);

  const handleRefreshOccupancy = async () => {
    setRefreshBtnState("loading");
    try {
      await api.refreshOccupancy();
      await fetchDashboard();
      setRefreshBtnState("success");
      notify("已完成 8 路最新人数统计", "success");
    } catch (err) {
      setRefreshBtnState("error");
      notify(err instanceof Error ? err.message : "刷新失败", "error");
    } finally {
      setTimeout(() => setRefreshBtnState("idle"), 1500);
    }
  };

  const handleToggleTheme = () => {
    const nextDark = !isDark;
    setIsDark(nextDark);
    document.documentElement.classList.toggle("dark", nextDark);
    try {
      localStorage.setItem(THEME_STORAGE_KEY, nextDark ? "dark" : "light");
    } catch {
      // storage unavailable (private mode): theme still applies for this session
    }
  };

  const handleLogout = async () => {
    await api.logout();
    setDashboard(null);
    setAuthState("unauth");
  };

  const handleLinkedAlertOpened = useCallback(() => {
    setLinkedAlertId(null);
    window.history.replaceState(null, "", window.location.pathname);
  }, []);

  const handleJumpToVideo = useCallback(
    (channelId: number, isoTime?: string) => {
      const parsed = parseIsoToDateAndSec(isoTime);
      const fallbackDate = selectedDate || dashboard?.date || dashboard?.today || "";
      if (parsed) {
        setPlaybackJump({
          channelId,
          date: parsed.date,
          sec: Math.max(0, parsed.sec - 5),
          nonce: Date.now(),
        });
      } else {
        setPlaybackJump({
          channelId,
          date: fallbackDate,
          sec: -1,
          nonce: Date.now(),
        });
      }
      setActiveSection("playback");
    },
    [selectedDate, dashboard?.date, dashboard?.today],
  );

  if (authState === "checking") {
    return <CenteredLoader fullScreen />;
  }

  if (authState === "unauth") {
    return (
      <Suspense fallback={<CenteredLoader fullScreen />}>
        <LoginScreen
          onSuccess={async () => {
            setAuthState("authed");
            api.me().then((res) => setUsername(res.username ?? "")).catch(() => {});
            await fetchDashboard("");
          }}
        />
      </Suspense>
    );
  }

  const section = SECTIONS[activeSection];
  const navItem = (id: SectionId, badge?: ReactNode) => ({
    id,
    label: SECTIONS[id].label,
    icon: SECTIONS[id].icon,
    badge,
  });
  const sidebarGroups: WorkspaceSidebarGroup[] = [
    {
      id: "monitor",
      title: "实时监控",
      items: [
        navItem("overview", dashboard ? `${dashboard.current_total}人` : undefined),
        navItem(
          "people",
          dashboard?.real_in_office_count !== undefined ? `${dashboard.real_in_office_count}在岗` : undefined,
        ),
        navItem(
          "safety",
          (dashboard?.safety_open_alerts ?? 0) > 0
            ? `${dashboard?.safety_open_alerts}待处理`
            : (dashboard?.safety_today_alerts ?? 0) > 0
              ? `${dashboard?.safety_today_alerts}条`
              : undefined,
        ),
        navItem("playback"),
      ],
    },
    {
      id: "audio",
      title: "对话与录音",
      items: [
        navItem("conversations", dashboard ? dashboard.transcript_count : undefined),
        navItem("recordings", dashboard ? dashboard.recording_count : undefined),
        navItem("assistant"),
      ],
    },
  ];

  const viewingToday = !dashboard || dashboard.date === dashboard.today;
  const changeDate = (nextDate: string) => {
    setSelectedDate(nextDate);
    fetchDashboard(nextDate).catch((err) =>
      notify(err instanceof Error ? err.message : "加载失败", "error"),
    );
  };
  const showRefresh = activeSection === "overview" || activeSection === "people";

  const headerNode = (
    <div className="flex flex-wrap items-center justify-between gap-x-4 gap-y-3 border-b border-border px-4 py-3 md:px-6">
      <div className="flex min-w-0 items-center gap-3">
        <span
          aria-hidden="true"
          className="hidden size-9 shrink-0 place-items-center rounded-xl bg-muted text-muted-foreground sm:grid [&_svg]:size-[18px]"
        >
          {section.icon}
        </span>
        <div className="min-w-0">
          <h1 className="flex items-center gap-2 text-base font-semibold tracking-tight">
            <span className="truncate">{section.label}</span>
            {!viewingToday && (
              <AnimatedBadge status="warning" size="sm">
                历史日期
              </AnimatedBadge>
            )}
          </h1>
          <p className="truncate text-xs text-muted-foreground" title={section.description}>
            {section.description}
          </p>
        </div>
      </div>

      <div className="flex flex-wrap items-center gap-2">
        {!viewingToday && dashboard && (
          <Button type="button" variant="ghost" size="sm" onClick={() => changeDate(dashboard.today)}>
            <Undo2 className="size-3.5" />
            回到今天
          </Button>
        )}
        <Input
          aria-label="查看日期"
          type="date"
          value={selectedDate || dashboard?.date || ""}
          onChange={changeDate}
          className="w-44"
          classNames={{ field: "h-8 rounded-full px-3 text-xs tabular-nums" }}
        />
        {showRefresh && (
          <StatefulButton
            size="sm"
            state={refreshBtnState}
            loadingText="统计中..."
            successText="已更新"
            errorText="失败"
            icon={<RefreshCw className="size-3.5" />}
            onClick={handleRefreshOccupancy}
          >
            立即统计人数
          </StatefulButton>
        )}
        <Button
          type="button"
          variant="ghost"
          size="icon"
          aria-label={isDark ? "切换到浅色主题" : "切换到深色主题"}
          onClick={handleToggleTheme}
          className="hidden sm:inline-flex"
        >
          {isDark ? <Sun className="size-4" /> : <Moon className="size-4" />}
        </Button>
      </div>
    </div>
  );

  const footerNode = (
    <div className="flex h-8 items-center justify-between gap-3 border-t border-border px-4 text-[11px] text-muted-foreground md:px-6">
      <span className="min-w-0 truncate tabular-nums">
        最后采样 {formatTimeShort(dashboard?.last_poll_at)} · {inferenceLabel(dashboard?.system.inference_provider)}
        {dashboard ? ` · 已计入 ${dashboard.counted_channels} 路通道` : ""}
      </span>
      <span className="flex shrink-0 items-center gap-1.5">
        <StatusDot ok={sseOnline} />
        {sseOnline ? "实时推送已连接" : "实时推送重连中"}
      </span>
    </div>
  );

  return (
    <div className="h-dvh w-screen overflow-hidden bg-bg text-fg">
      <WorkspaceSidebarShell
        defaultOpen
        sidebar={
          <OfficeSidebar
            title="智慧办公室 AI"
            logo={
              <span className="grid size-7 place-items-center rounded-lg bg-primary text-primary-foreground">
                <Activity className="size-4" />
              </span>
            }
            groups={sidebarGroups}
            activeId={activeSection}
            onSelect={(id) => selectSection(id as SectionId)}
            system={dashboard?.system}
            sseOnline={sseOnline}
            username={username}
            isDark={isDark}
            onToggleTheme={handleToggleTheme}
            onLogout={handleLogout}
          />
        }
        mobileHeader={
          <>
            <AnimatedSidebarTrigger aria-label="打开导航" className="size-8">
              <Menu className="size-4" />
            </AnimatedSidebarTrigger>
            <span className="min-w-0 flex-1 truncate text-sm font-semibold">智慧办公室 AI</span>
            <AnimatedBadge status={sseOnline ? "success" : "warning"} size="sm">
              {dashboard ? `${dashboard.current_total} 人` : "..."}
            </AnimatedBadge>
          </>
        }
        header={headerNode}
        footer={footerNode}
      >
        <Suspense fallback={<CenteredLoader />}>
          {!dashboard ? (
            <CenteredLoader />
          ) : activeSection === "overview" ? (
            <OverviewPanel
              dashboard={dashboard}
              onChannelUpdated={handleChannelUpdated}
              onJumpToPlayback={handleJumpToVideo}
              onToast={notify}
            />
          ) : activeSection === "people" ? (
            <PeoplePanel
              date={dashboard.date}
              channels={dashboard.channels}
              refreshSignal={peopleRefreshSignal}
              onJumpToVideo={handleJumpToVideo}
              onToast={notify}
            />
          ) : activeSection === "safety" ? (
            <SafetyPanel
              date={dashboard.date}
              channels={dashboard.channels}
              refreshSignal={safetyRefreshSignal}
              linkedAlertId={linkedAlertId}
              onLinkedAlertOpened={handleLinkedAlertOpened}
              onJumpToVideo={handleJumpToVideo}
              onToast={notify}
              onStatsChange={({ todayTotal, todayOpen }) =>
                setDashboard((prev) =>
                  prev
                    ? { ...prev, safety_today_alerts: todayTotal, safety_open_alerts: todayOpen }
                    : prev,
                )
              }
            />
          ) : activeSection === "playback" ? (
            <PlaybackPanel
              date={dashboard.date}
              channels={dashboard.channels}
              jumpTarget={playbackJump}
              onToast={notify}
            />
          ) : activeSection === "conversations" ? (
            <ConversationsPanel
              date={dashboard.date}
              channels={dashboard.channels}
              summary={dashboard.latest_summary}
              transcripts={dashboard.transcripts}
              transcriptCount={dashboard.transcript_count}
              onSummaryUpdated={(s) =>
                setDashboard((prev) => (prev ? { ...prev, latest_summary: s } : prev))
              }
              onReload={() => fetchDashboard()}
              onJumpToVideo={(channelId, iso) => handleJumpToVideo(channelId, iso)}
              onToast={notify}
            />
          ) : activeSection === "recordings" ? (
            <RecordingsPanel
              date={dashboard.date}
              channels={dashboard.channels}
              recordings={dashboard.recordings}
              jobs={dashboard.backfill_jobs}
              onReload={() => fetchDashboard()}
              onJumpToVideo={(channelId, iso) => handleJumpToVideo(channelId, iso)}
              onToast={notify}
            />
          ) : (
            <AssistantPanel
              date={dashboard.date}
              channels={dashboard.channels}
              transcriptCount={dashboard.transcript_count}
            />
          )}
        </Suspense>
      </WorkspaceSidebarShell>

      <AnimatedToastStack toasts={toasts} onDismiss={dismissToast} position="bottom-right" />
    </div>
  );
}
