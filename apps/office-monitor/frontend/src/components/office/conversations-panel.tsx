import {
  CircleCheck,
  Eraser,
  ListTodo,
  MessageSquareText,
  Search,
  Sparkles,
  Trash2,
  Video,
  Volume2,
} from "lucide-react";
import { useMemo, useState, type ReactNode } from "react";
import { ThinkingShimmer } from "@/components/agents/loading-states/thinking-shimmer";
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
import { Input } from "@/components/motion/input";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/motion/select";
import { Switch } from "@/components/motion/switch";
import { Tabs, TabsList, TabsTrigger } from "@/components/motion/tabs";
import { AudioClipPlayer } from "@/components/office/audio-clip-player";
import {
  api,
  channelLabel,
  formatTimeShort,
  type ChannelItem,
  type SummaryItem,
  type TranscriptItem,
} from "@/lib/api";
import { cn } from "@/lib/utils";

interface ConversationsPanelProps {
  date: string;
  channels: ChannelItem[];
  summary: SummaryItem | null;
  transcripts: TranscriptItem[];
  /** All transcripts of the day; `transcripts` holds only the latest ones. */
  transcriptCount: number;
  onSummaryUpdated: (summary: SummaryItem) => void;
  onReload?: () => Promise<void>;
  onJumpToVideo?: (channelId: number, isoTime: string) => void;
  onToast: (title: string, status?: "info" | "success" | "error") => void;
}

interface TranscriptSession {
  key: string;
  channel_id: number;
  channel_name: string;
  start_time: string;
  end_time: string;
  turns: TranscriptItem[];
  persons: NonNullable<TranscriptItem["present_persons"]>;
}

/** Below this agreement with the second recognizer the text is likely misheard. */
const DOUBTFUL_CONFIDENCE = 0.3;
const FULL_DAY_LIMIT = 10000;

function isDoubtful(item: TranscriptItem): boolean {
  return item.confidence !== null && item.confidence < DOUBTFUL_CONFIDENCE;
}

function DoubtfulBadge({ item }: { item: TranscriptItem }) {
  if (!isDoubtful(item)) return null;
  return (
    <AnimatedBadge
      status="neutral"
      size="sm"
      showIcon={false}
      title={`两个识别模型的结果只有 ${Math.round((item.confidence ?? 0) * 100)}% 一致，请以原声为准`}
      className="ml-1.5 align-middle"
    >
      存疑
    </AnimatedBadge>
  );
}

function parseEpochMs(iso?: string): number {
  if (!iso) return 0;
  const ms = Date.parse(iso);
  return Number.isFinite(ms) ? ms : 0;
}

function groupTranscriptSessions(items: TranscriptItem[]): TranscriptSession[] {
  if (!items.length) return [];
  const asc = [...items].sort((a, b) => a.start_time.localeCompare(b.start_time));
  const sessions: TranscriptSession[] = [];

  for (const item of asc) {
    const curStart = parseEpochMs(item.start_time);
    const prevSession = sessions[sessions.length - 1];
    const prevTurn = prevSession?.turns[prevSession.turns.length - 1];
    const prevEnd = prevTurn
      ? parseEpochMs(prevTurn.end_time) || parseEpochMs(prevTurn.start_time) + (prevTurn.duration_sec || 0) * 1000
      : 0;
    const gapSec = prevSession && curStart && prevEnd ? (curStart - prevEnd) / 1000 : Infinity;

    if (
      prevSession &&
      prevSession.channel_id === item.channel_id &&
      prevSession.turns.length < 12 &&
      gapSec <= 75
    ) {
      prevSession.turns.push(item);
      prevSession.end_time = item.end_time || item.start_time;
      for (const pp of item.present_persons || []) {
        if (!prevSession.persons.some((x) => x.person_id === pp.person_id)) {
          prevSession.persons.push(pp);
        }
      }
    } else {
      sessions.push({
        key: `${item.channel_id}-${item.id}`,
        channel_id: item.channel_id,
        channel_name: item.channel_name,
        start_time: item.start_time,
        end_time: item.end_time || item.start_time,
        turns: [item],
        persons: [...(item.present_persons || [])],
      });
    }
  }

  return sessions.reverse();
}

const VISIBLE_PERSONS = 3;

/** First few named people; the rest and unnamed visitors fold into a "+N" toggle. */
function PersonBadges({ persons }: { persons: TranscriptSession["persons"] }) {
  const [expanded, setExpanded] = useState(false);
  if (persons.length === 0) return null;
  const named = persons.filter((pp) => pp.is_known).slice(0, VISIBLE_PERSONS);
  const hidden = persons.filter((pp) => !named.includes(pp));
  const overflow = hidden.length > 0;
  const visible = expanded ? [...named, ...hidden] : named;
  const hiddenNames = hidden.map((pp) => pp.name).join("、");

  return (
    <>
      {visible.map((pp) => (
        <AnimatedBadge key={pp.person_id} status="warning" size="sm" showIcon={false} title={pp.name}>
          {pp.name}
        </AnimatedBadge>
      ))}
      {overflow && (
        <Button
          type="button"
          variant="outline"
          size="sm"
          aria-expanded={expanded}
          title={expanded ? "收起人物" : hiddenNames}
          aria-label={expanded ? "收起人物" : `展开其余 ${hidden.length} 位人物`}
          onClick={() => setExpanded((v) => !v)}
          className="h-6 px-2 text-[11px] tabular-nums"
        >
          {expanded ? "收起" : named.length ? `+${hidden.length}` : `${hidden.length} 位在场`}
        </Button>
      )}
    </>
  );
}

function EmptyState({
  icon,
  children,
  action,
}: {
  icon: ReactNode;
  children: ReactNode;
  action?: ReactNode;
}) {
  return (
    <div className="flex flex-col items-center justify-center gap-3 rounded-xl bg-muted/50 px-6 py-10 text-center">
      <span className="grid size-10 place-items-center rounded-full bg-background text-muted-foreground [&_svg]:size-5">
        {icon}
      </span>
      <p className="max-w-sm text-sm leading-relaxed text-muted-foreground">{children}</p>
      {action}
    </div>
  );
}

export function ConversationsPanel({
  date,
  channels,
  summary,
  transcripts,
  transcriptCount,
  onSummaryUpdated,
  onReload,
  onJumpToVideo,
  onToast,
}: ConversationsPanelProps) {
  const [scopeChannel, setScopeChannel] = useState("all");
  const [summaryBtnState, setSummaryBtnState] = useState<ButtonState>("idle");
  const [filterChannel, setFilterChannel] = useState("all");
  const [keyword, setKeyword] = useState("");
  const [filteredItems, setFilteredItems] = useState<TranscriptItem[] | null>(null);
  const [viewMode, setViewMode] = useState<"sessions" | "raw">("sessions");
  const [expandedAudioId, setExpandedAudioId] = useState<number | null>(null);
  const [cleaning, setCleaning] = useState(false);
  const [hideDoubtful, setHideDoubtful] = useState(false);

  const loadedTranscripts = filteredItems ?? transcripts;
  const doubtfulCount = useMemo(() => loadedTranscripts.filter(isDoubtful).length, [loadedTranscripts]);
  const displayedTranscripts = useMemo(
    () => (hideDoubtful ? loadedTranscripts.filter((t) => !isDoubtful(t)) : loadedTranscripts),
    [hideDoubtful, loadedTranscripts],
  );
  const sessions = useMemo(
    () => groupTranscriptSessions(displayedTranscripts),
    [displayedTranscripts],
  );

  const handleGenerateSummary = async () => {
    setSummaryBtnState("loading");
    try {
      const chId = scopeChannel === "all" ? null : Number(scopeChannel);
      const next = await api.generateSummary(date, chId);
      onSummaryUpdated(next);
      setSummaryBtnState("success");
      onToast("AI 今日总结已更新", "success");
      setTimeout(() => setSummaryBtnState("idle"), 1500);
    } catch (err) {
      setSummaryBtnState("error");
      onToast(err instanceof Error ? err.message : "总结生成失败", "error");
      setTimeout(() => setSummaryBtnState("idle"), 2000);
    }
  };

  const handleSearch = async (nextCh?: string, nextKw?: string) => {
    const chVal = nextCh ?? filterChannel;
    const kwVal = (nextKw ?? keyword).trim();
    if (chVal === "all" && !kwVal) {
      setFilteredItems(null);
      return;
    }
    try {
      const res = await api.transcripts({
        date,
        channel_id: chVal === "all" ? undefined : chVal,
        q: kwVal || undefined,
        limit: FULL_DAY_LIMIT,
      });
      setFilteredItems(res.items);
    } catch (err) {
      onToast(err instanceof Error ? err.message : "筛选失败", "error");
    }
  };

  const handleLoadFullDay = async () => {
    try {
      const res = await api.transcripts({ date, limit: FULL_DAY_LIMIT });
      setFilteredItems(res.items);
    } catch (err) {
      onToast(err instanceof Error ? err.message : "加载失败", "error");
    }
  };

  const clearFilters = () => {
    setFilterChannel("all");
    setKeyword("");
    setFilteredItems(null);
  };

  const handleCleanupNoise = async () => {
    setCleaning(true);
    try {
      const res = await api.cleanupTranscripts(date);
      onToast(
        res.deleted_count > 0
          ? `已清理 ${res.deleted_count} 条噪声/回声（重复幻觉 ${res.hallucination_count} · 远麦回声 ${res.echo_count}）`
          : "当前转写已很干净，无需清理",
        "success",
      );
      if (filteredItems) {
        await handleSearch();
      }
      if (onReload) {
        await onReload();
      }
    } catch (err) {
      onToast(err instanceof Error ? err.message : "清理失败", "error");
    } finally {
      setCleaning(false);
    }
  };

  const handleDeleteTranscript = async (item: TranscriptItem) => {
    try {
      await api.deleteTranscript(item.id);
      if (filteredItems) {
        setFilteredItems((prev) => (prev ? prev.filter((x) => x.id !== item.id) : null));
      }
      onToast("已删除该条转写记录", "info");
      if (onReload) {
        await onReload();
      }
    } catch (err) {
      onToast(err instanceof Error ? err.message : "删除失败", "error");
    }
  };

  const topics = summary?.topics?.topics ?? [];
  const decisions = summary?.topics?.decisions ?? [];
  const actionItems = summary?.topics?.action_items ?? [];
  const overview = summary?.topics?.overview ?? "";

  const jumpButton = (channelId: number, isoTime: string) =>
    onJumpToVideo ? (
      <Button
        type="button"
        variant="ghost"
        size="sm"
        onClick={() => onJumpToVideo(channelId, isoTime)}
        className="h-7 px-2 text-xs text-primary hover:bg-primary/10 hover:text-primary"
      >
        <Video className="size-3.5" />
        回看监控
      </Button>
    ) : null;

  const deleteButton = (item: TranscriptItem) => (
    <Button
      type="button"
      variant="ghost"
      size="icon"
      onClick={() => handleDeleteTranscript(item)}
      title="删除此条转写"
      aria-label="删除此条转写"
      className="size-7 rounded-full hover:bg-destructive/10 hover:text-destructive"
    >
      <Trash2 className="size-3.5" />
    </Button>
  );

  return (
    <div className="grid grid-cols-1 items-start gap-5 p-4 md:p-6 xl:grid-cols-[minmax(0,1fr)_minmax(0,1.1fr)]">
      {/* Left: AI Summary */}
      <Card className="min-w-0">
        <CardHeader>
          <CardTitle as="h2">AI 今日总结</CardTitle>
          <CardDescription>
            {summary
              ? `生成于 ${formatTimeShort(summary.created_at)} · 基于 ${summary.transcript_count} 条转写 · 模型 ${summary.model_name}`
              : "基于 FunASR-Nano 转写，由本地 vLLM 提炼今天聊了些什么"}
          </CardDescription>
        </CardHeader>

        <CardContent className="space-y-4">
          <div className="flex flex-wrap items-center gap-2">
            <Select value={scopeChannel} onValueChange={setScopeChannel} className="min-w-0 flex-1 sm:max-w-56">
              <SelectTrigger className="h-9 text-xs">
                <SelectValue placeholder="全部开启通道" />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="all">全部开启通道</SelectItem>
                {channels.map((ch) => (
                  <SelectItem key={ch.channel_id} value={String(ch.channel_id)}>
                    {channelLabel(ch.channel_id, ch.name)}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
            <StatefulButton
              size="sm"
              state={summaryBtnState}
              loadingText="总结中..."
              successText="已更新"
              errorText="失败"
              icon={<Sparkles className="size-3.5" />}
              onClick={handleGenerateSummary}
              className="h-9 shrink-0"
            >
              重新生成总结
            </StatefulButton>
          </div>

          {summaryBtnState === "loading" && (
            <div className="rounded-xl bg-muted/50 px-4 py-3 text-sm">
              <ThinkingShimmer>正在调用本地 vLLM 提炼今日对话重点...</ThinkingShimmer>
            </div>
          )}

          {!summary ? (
            <EmptyState icon={<Sparkles />}>
              暂无今日总结。可先到「录音库与回溯」提取今日录像语音，再点击「重新生成总结」。
            </EmptyState>
          ) : !overview && topics.length === 0 ? (
            <div className="rounded-xl bg-muted/50 p-4 text-sm leading-relaxed whitespace-pre-wrap">
              {summary.summary_markdown}
            </div>
          ) : (
            <div className="space-y-3">
              {overview && (
                <p className="rounded-xl bg-muted/50 p-4 text-sm leading-relaxed text-foreground">
                  {overview}
                </p>
              )}

              {topics.map((topic, idx) => (
                <section
                  key={idx}
                  className="space-y-2 rounded-r-xl border-l-2 border-primary bg-primary/5 p-3.5"
                >
                  <div className="flex flex-wrap items-start justify-between gap-2">
                    <h3 className="min-w-0 text-sm font-semibold text-foreground">
                      {topic.title || `议题 ${idx + 1}`}
                    </h3>
                    <div className="flex flex-wrap gap-1.5">
                      {topic.time_range && (
                        <AnimatedBadge status="info" size="sm" showIcon={false} className="tabular-nums">
                          {topic.time_range}
                        </AnimatedBadge>
                      )}
                      {(topic.channels || []).map((chLabel) => (
                        <AnimatedBadge key={chLabel} status="neutral" size="sm" showIcon={false}>
                          {chLabel}
                        </AnimatedBadge>
                      ))}
                    </div>
                  </div>
                  {topic.summary && (
                    <p className="text-xs leading-relaxed text-muted-foreground">{topic.summary}</p>
                  )}
                  {(topic.key_points || []).length > 0 && (
                    <ul className="list-disc space-y-1 pl-4 text-xs leading-relaxed text-foreground/90">
                      {(topic.key_points || []).map((kp, kIdx) => (
                        <li key={kIdx}>{kp}</li>
                      ))}
                    </ul>
                  )}
                </section>
              ))}

              {decisions.length > 0 && (
                <section className="space-y-2 rounded-xl bg-muted/50 p-3.5">
                  <h3 className="flex items-center gap-1.5 text-xs font-semibold text-foreground">
                    <CircleCheck className="size-3.5 text-success" />
                    结论与共识
                  </h3>
                  <ul className="list-disc space-y-1 pl-4 text-xs leading-relaxed">
                    {decisions.map((d, i) => (
                      <li key={i}>{d}</li>
                    ))}
                  </ul>
                </section>
              )}

              {actionItems.length > 0 && (
                <section className="space-y-2 rounded-xl bg-muted/50 p-3.5">
                  <h3 className="flex items-center gap-1.5 text-xs font-semibold text-foreground">
                    <ListTodo className="size-3.5 text-warning" />
                    后续待办
                  </h3>
                  <ul className="list-disc space-y-1 pl-4 text-xs leading-relaxed">
                    {actionItems.map((a, i) => (
                      <li key={i}>{a}</li>
                    ))}
                  </ul>
                </section>
              )}
            </div>
          )}
        </CardContent>
      </Card>

      {/* Right: Transcripts + Inline Audio Clip Playback */}
      <Card className="min-w-0">
        <CardHeader>
          <CardTitle as="h2">对话原文与录音切片</CardTitle>
          <CardDescription>
            按通道自动聚合连续对话轮次并过滤远麦回声，点击单句时长可试听 WAV 原声
          </CardDescription>
        </CardHeader>

        <CardContent className="space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <Tabs
              value={viewMode}
              onValueChange={(v) => setViewMode(v as "sessions" | "raw")}
              variant="segment"
            >
              <TabsList>
                <TabsTrigger value="sessions" className="text-xs">
                  按会话聚合 <span className="tabular-nums">({sessions.length})</span>
                </TabsTrigger>
                <TabsTrigger value="raw" className="text-xs">
                  原始逐条 <span className="tabular-nums">({displayedTranscripts.length})</span>
                </TabsTrigger>
              </TabsList>
            </Tabs>
            <Button
              type="button"
              variant="secondary"
              size="sm"
              disabled={cleaning}
              onClick={handleCleanupNoise}
            >
              <Eraser className="size-3.5" />
              {cleaning ? "清理中..." : "清理噪声/重复"}
            </Button>
          </div>

          <div className="flex flex-col gap-2 sm:flex-row sm:items-center">
            <Select
              value={filterChannel}
              onValueChange={(v) => {
                setFilterChannel(v);
                handleSearch(v, keyword);
              }}
              className="w-full sm:w-44 sm:shrink-0"
            >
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

            <div className="flex min-w-0 flex-1 items-center gap-2">
              <Input
                aria-label="搜索对话关键词"
                placeholder="搜索对话关键词..."
                value={keyword}
                leftIcon={<Search />}
                onChange={(val) => {
                  setKeyword(val);
                  if (!val.trim()) handleSearch(filterChannel, "");
                }}
                onKeyDown={(e) => {
                  if (e.key === "Enter") {
                    e.preventDefault();
                    handleSearch();
                  }
                }}
                className="min-w-0 flex-1"
                classNames={{ field: "h-9", input: "text-sm" }}
              />
              <Button
                type="button"
                variant="secondary"
                size="sm"
                onClick={() => handleSearch()}
                className="h-9 shrink-0"
              >
                筛选
              </Button>
            </div>
          </div>

          {(doubtfulCount > 0 || (!filteredItems && transcriptCount > transcripts.length)) && (
            <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-muted-foreground">
              {!filteredItems && transcriptCount > transcripts.length ? (
                <span className="flex items-center gap-1 tabular-nums">
                  最近 {transcripts.length} 条，全天共 {transcriptCount} 条
                  <Button type="button" variant="ghost" size="sm" onClick={handleLoadFullDay} className="h-7 px-2 text-xs">
                    加载全天
                  </Button>
                </span>
              ) : (
                <span />
              )}
              {doubtfulCount > 0 && (
                <label className="flex items-center gap-1.5 tabular-nums">
                  <Switch
                    checked={hideDoubtful}
                    onCheckedChange={setHideDoubtful}
                    ariaLabel="隐藏存疑转写"
                    className="origin-right scale-75"
                  />
                  隐藏 {doubtfulCount} 条存疑
                </label>
              )}
            </div>
          )}

          <div className="max-h-[640px] space-y-2.5 overflow-y-auto pr-1">
            {displayedTranscripts.length === 0 ? (
              <EmptyState
                icon={<MessageSquareText />}
                action={
                  filteredItems ? (
                    <Button type="button" variant="secondary" size="sm" onClick={clearFilters}>
                      清除筛选条件
                    </Button>
                  ) : undefined
                }
              >
                {filteredItems
                  ? "没有符合当前通道或关键词的转写记录。"
                  : "今天还没有语音转写记录，开启通道拾音或回溯录像后会出现在这里。"}
              </EmptyState>
            ) : viewMode === "sessions" ? (
              sessions.map((sess) => (
                <article key={sess.key} className="space-y-3 rounded-xl bg-muted/50 p-3.5">
                  <header className="flex flex-wrap items-start justify-between gap-2">
                    <div className="flex min-w-0 flex-wrap items-center gap-1.5">
                      <AnimatedBadge status="info" size="sm" showIcon={false}>
                        {channelLabel(sess.channel_id, sess.channel_name)}
                      </AnimatedBadge>
                      <AnimatedBadge status="neutral" size="sm" showIcon={false} className="tabular-nums">
                        {sess.turns.length} 句
                      </AnimatedBadge>
                      <PersonBadges persons={sess.persons} />
                    </div>
                    <div className="flex shrink-0 items-center gap-1 text-xs text-muted-foreground">
                      <span className="tabular-nums">
                        {formatTimeShort(sess.start_time)}–{formatTimeShort(sess.end_time)}
                      </span>
                      {jumpButton(sess.channel_id, sess.start_time)}
                    </div>
                  </header>

                  <ol className="space-y-1 border-l-2 border-primary/30 pl-3">
                    {sess.turns.map((turn) => {
                      const hasClip = Boolean(turn.has_audio && turn.audio_url);
                      const audioOpen = expandedAudioId === turn.id && hasClip;
                      return (
                        <li
                          key={turn.id}
                          className="grid grid-cols-[auto_minmax(0,1fr)_auto] items-start gap-x-3 gap-y-2"
                        >
                          <time
                            dateTime={turn.start_time}
                            className="pt-0.5 font-mono text-[11px] leading-6 tabular-nums text-muted-foreground"
                          >
                            {formatTimeShort(turn.start_time)}
                          </time>
                          <p
                            className={cn(
                              "py-0.5 text-sm leading-6 break-words",
                              isDoubtful(turn) ? "text-muted-foreground" : "text-foreground",
                            )}
                          >
                            {turn.text}
                            <DoubtfulBadge item={turn} />
                          </p>
                          <div className="flex items-center gap-0.5">
                            {hasClip && (
                              <Button
                                type="button"
                                variant={audioOpen ? "secondary" : "ghost"}
                                size="sm"
                                aria-expanded={audioOpen}
                                onClick={() =>
                                  setExpandedAudioId((prev) => (prev === turn.id ? null : turn.id))
                                }
                                title="试听或下载原声切片"
                                aria-label={`试听原声 ${Number(turn.duration_sec || 0).toFixed(0)} 秒`}
                                className="h-7 px-2 text-xs tabular-nums"
                              >
                                <Volume2 className="size-3.5" />
                                {Number(turn.duration_sec || 0).toFixed(0)}s
                              </Button>
                            )}
                            {deleteButton(turn)}
                          </div>
                          {audioOpen && turn.audio_url && (
                            <AudioClipPlayer
                              src={turn.audio_url}
                              downloadHref={`${turn.audio_url}?download=1`}
                              label="原声"
                              durationHint={turn.duration_sec}
                              compact
                              className="col-span-3 pb-1 sm:col-span-2 sm:col-start-2"
                            />
                          )}
                        </li>
                      );
                    })}
                  </ol>
                </article>
              ))
            ) : (
              displayedTranscripts.map((item) => (
                <article key={item.id} className="space-y-2.5 rounded-xl bg-muted/50 p-3.5">
                  <header className="flex flex-wrap items-start justify-between gap-2">
                    <div className="flex min-w-0 flex-wrap items-center gap-1.5">
                      <AnimatedBadge status="info" size="sm" showIcon={false}>
                        {channelLabel(item.channel_id, item.channel_name)}
                      </AnimatedBadge>
                      <AnimatedBadge
                        status={item.source === "live" ? "success" : "neutral"}
                        size="sm"
                        showIcon={false}
                      >
                        {item.source === "backfill"
                          ? "录像回溯"
                          : item.source === "recording"
                            ? "录音重识别"
                            : "实时拾音"}
                      </AnimatedBadge>
                      <PersonBadges persons={item.present_persons || []} />
                    </div>
                    <div className="flex shrink-0 items-center gap-1 text-xs text-muted-foreground">
                      <span className="tabular-nums">
                        {formatTimeShort(item.start_time)} · {Number(item.duration_sec || 0).toFixed(1)}s
                      </span>
                      {jumpButton(item.channel_id, item.start_time)}
                      {deleteButton(item)}
                    </div>
                  </header>

                  <p
                    className={cn(
                      "text-sm leading-relaxed break-words",
                      isDoubtful(item) ? "text-muted-foreground" : "text-foreground",
                    )}
                  >
                    {item.text}
                    <DoubtfulBadge item={item} />
                  </p>

                  {item.has_audio && item.audio_url && (
                    <AudioClipPlayer
                      src={item.audio_url}
                      downloadHref={`${item.audio_url}?download=1`}
                      label="原声"
                      durationHint={item.duration_sec}
                      compact
                    />
                  )}
                </article>
              ))
            )}
          </div>
        </CardContent>
      </Card>
    </div>
  );
}
