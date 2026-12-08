import {
  Activity,
  AudioLines,
  Bot,
  Camera,
  History,
  LogOut,
  MessageSquareText,
  Moon,
  RefreshCw,
  Sun,
  UserCheck,
} from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { AnimatedBadge } from "@/components/motion/animated-badge";
import {
  AnimatedToastStack,
  useAnimatedToastStack,
} from "@/components/motion/animated-toast-stack";
import { AnimatedSidebarTrigger } from "@/components/motion/animated-sidebar";
import { Button } from "@/components/motion/button/base";
import { StatefulButton, type ButtonState } from "@/components/motion/button/stateful";
import { Input } from "@/components/motion/input";
import { Loader } from "@/components/motion/loader";
import { AssistantPanel } from "@/components/office/assistant-panel";
import { ConversationsPanel } from "@/components/office/conversations-panel";
import { LoginScreen } from "@/components/office/login-screen";
import { OverviewPanel } from "@/components/office/overview-panel";
import { PeoplePanel } from "@/components/office/people-panel";
import { PlaybackPanel } from "@/components/office/playback-panel";
import { RecordingsPanel } from "@/components/office/recordings-panel";
import { WorkspaceShell } from "@/components/workspace/workspace-shell";
import {
  WorkspaceSidebar,
  type WorkspaceSidebarGroup,
} from "@/components/workspace/workspace-sidebar";
import {
  WorkspaceTabBar,
  type WorkspaceTab,
} from "@/components/workspace/workspace-tab-bar";
import {
  api,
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
  type TranscriptItem,
} from "@/lib/api";

type SectionId = "overview" | "people" | "playback" | "conversations" | "recordings" | "assistant";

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

const TABS: WorkspaceTab[] = [
  {
    id: "overview",
    title: "实时人数与画面",
    icon: <Camera className="size-3.5" />,
    pinned: true,
    closable: false,
  },
  {
    id: "people",
    title: "人员与出入",
    icon: <UserCheck className="size-3.5" />,
    pinned: true,
    closable: false,
  },
  {
    id: "playback",
    title: "视频回放",
    icon: <History className="size-3.5" />,
    pinned: true,
    closable: false,
  },
  {
    id: "conversations",
    title: "今日聊了什么",
    icon: <MessageSquareText className="size-3.5" />,
    pinned: true,
    closable: false,
  },
  {
    id: "recordings",
    title: "录音库与回溯",
    icon: <AudioLines className="size-3.5" />,
    pinned: true,
    closable: false,
  },
  {
    id: "assistant",
    title: "AI 对话问答",
    icon: <Bot className="size-3.5" />,
    pinned: true,
    closable: false,
  },
];

export default function App() {
  const [authState, setAuthState] = useState<"checking" | "unauth" | "authed">("checking");
  const [activeSection, setActiveSection] = useState<SectionId>("overview");
  const [selectedDate, setSelectedDate] = useState("");
  const [dashboard, setDashboard] = useState<DashboardData | null>(null);
  const [sseOnline, setSseOnline] = useState(false);
  const [refreshBtnState, setRefreshBtnState] = useState<ButtonState>("idle");
  const [isDark, setIsDark] = useState(true);
  const [playbackJump, setPlaybackJump] = useState<PlaybackJumpTarget | null>(null);
  const [peopleRefreshSignal, setPeopleRefreshSignal] = useState(0);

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

    return () => {
      es.close();
      setSseOnline(false);
      if (peopleTimerRef.current !== null) {
        window.clearTimeout(peopleTimerRef.current);
        peopleTimerRef.current = null;
      }
    };
  }, [authState, flushPeopleRefresh]);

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
  };

  const handleLogout = async () => {
    await api.logout();
    setDashboard(null);
    setAuthState("unauth");
  };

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
    return (
      <div className="flex min-h-screen items-center justify-center bg-bg">
        <Loader variant="spinner" size={36} />
      </div>
    );
  }

  if (authState === "unauth") {
    return (
      <LoginScreen
        onSuccess={async () => {
          setAuthState("authed");
          await fetchDashboard("");
        }}
      />
    );
  }

  const sidebarGroups: WorkspaceSidebarGroup[] = [
    {
      id: "office",
      title: "智慧办公",
      items: [
        {
          id: "overview",
          label: "实时人数与画面",
          icon: <Camera />,
          badge: dashboard ? `${dashboard.current_total}人` : undefined,
        },
        {
          id: "people",
          label: "人员与出入",
          icon: <UserCheck />,
          badge: dashboard?.real_in_office_count !== undefined ? `${dashboard.real_in_office_count}在岗` : undefined,
        },
        {
          id: "playback",
          label: "视频回放",
          icon: <History />,
        },
        {
          id: "conversations",
          label: "今日聊了什么",
          icon: <MessageSquareText />,
          badge: dashboard ? dashboard.transcript_count : undefined,
        },
        {
          id: "recordings",
          label: "录音库与回溯",
          icon: <AudioLines />,
          badge: dashboard ? dashboard.recording_count : undefined,
        },
        {
          id: "assistant",
          label: "AI 对话问答",
          icon: <Bot />,
        },
      ],
    },
  ];

  const headerNode = (
    <div className="flex flex-wrap items-center justify-between gap-3 border-b border-border px-4 py-2.5">
      <div className="flex flex-wrap items-center gap-2">
        <AnimatedBadge
          status={dashboard?.system.nvr.reachable ? "success" : "danger"}
          size="sm"
        >
          {dashboard?.system.nvr.reachable
            ? `NVR 在线 (${dashboard.system.nvr.model || "Hikvision"})`
            : "NVR 离线"}
        </AnimatedBadge>
        <AnimatedBadge
          status={dashboard?.system.asr?.reachable ? "success" : "danger"}
          size="sm"
        >
          {dashboard?.system.asr?.reachable
            ? `FunASR-Nano 在线`
            : "FunASR 离线"}
        </AnimatedBadge>
        <AnimatedBadge
          status={dashboard?.system.llm.reachable ? "success" : "danger"}
          size="sm"
        >
          {dashboard?.system.llm.reachable
            ? `vLLM (${dashboard.system.llm.model})`
            : "vLLM 离线"}
        </AnimatedBadge>
        <AnimatedBadge status={sseOnline ? "info" : "warning"} size="sm">
          {sseOnline ? "实时推送" : "重连中"}
        </AnimatedBadge>
      </div>

      <div className="flex flex-wrap items-center gap-2">
        <Input
          aria-label="查看日期"
          type="date"
          value={selectedDate || dashboard?.date || ""}
          onChange={(nextDate) => {
            setSelectedDate(nextDate);
            fetchDashboard(nextDate).catch((err) =>
              notify(err instanceof Error ? err.message : "加载失败", "error"),
            );
          }}
          className="w-44"
          classNames={{ field: "h-8 rounded-full px-3 text-xs" }}
        />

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

        <Button
          type="button"
          variant="ghost"
          size="icon"
          aria-label="切换明暗主题"
          onClick={handleToggleTheme}
        >
          {isDark ? <Sun className="size-4" /> : <Moon className="size-4" />}
        </Button>

        <Button type="button" variant="ghost" size="sm" onClick={handleLogout}>
          <LogOut className="size-3.5" />
          退出
        </Button>
      </div>
    </div>
  );

  return (
    <div className="h-screen w-screen overflow-hidden bg-bg text-fg">
      <WorkspaceShell
        defaultOpen
        sidebar={
          <WorkspaceSidebar
            title="智慧办公室 AI"
            logo={<Activity className="size-5 text-primary" />}
            groups={sidebarGroups}
            activeId={activeSection}
            onSelect={(id) => selectSection(id as SectionId)}
            footer={
              <div className="px-2 py-1 text-[11px] text-muted-foreground">
                纯 CPU 视觉 · FunASR-Nano · vLLM
              </div>
            }
          />
        }
        mobileHeader={
          <div className="flex w-full items-center justify-between px-2">
            <div className="flex items-center gap-2">
              <AnimatedSidebarTrigger />
              <span className="text-sm font-semibold">智慧办公室 AI 中枢</span>
            </div>
            <AnimatedBadge status={sseOnline ? "success" : "warning"} size="sm">
              {dashboard ? `${dashboard.current_total} 人` : "..."}
            </AnimatedBadge>
          </div>
        }
        tabBar={
          <WorkspaceTabBar
            tabs={TABS}
            activeTabId={activeSection}
            onSelect={(id) => selectSection(id as SectionId)}
          />
        }
        header={headerNode}
      >
        {!dashboard ? (
          <div className="flex h-full items-center justify-center">
            <Loader variant="spinner" size={36} />
          </div>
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
      </WorkspaceShell>

      <AnimatedToastStack toasts={toasts} onDismiss={dismissToast} position="bottom-right" />
    </div>
  );
}
