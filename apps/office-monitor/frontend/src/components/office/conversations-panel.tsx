import { Eraser, Search, Sparkles, Trash2, Video, Volume2 } from "lucide-react";
import { useMemo, useState } from "react";
import { ThinkingShimmer } from "@/components/agents/loading-states/thinking-shimmer";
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
import { Input } from "@/components/motion/input";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/motion/select";
import { Tabs, TabsList, TabsTrigger } from "@/components/motion/tabs";
import { AudioClipPlayer } from "@/components/office/audio-clip-player";
import {
  api,
  formatTimeShort,
  type ChannelItem,
  type SummaryItem,
  type TranscriptItem,
} from "@/lib/api";

interface ConversationsPanelProps {
  date: string;
  channels: ChannelItem[];
  summary: SummaryItem | null;
  transcripts: TranscriptItem[];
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
  persons: Array<{ person_id: number; name: string; avatar_url: string }>;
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

export function ConversationsPanel({
  date,
  channels,
  summary,
  transcripts,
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

  const displayedTranscripts = filteredItems ?? transcripts;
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
      });
      setFilteredItems(res.items);
    } catch (err) {
      onToast(err instanceof Error ? err.message : "筛选失败", "error");
    }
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

  return (
    <div className="grid grid-cols-1 gap-6 p-4 md:p-6 xl:grid-cols-[minmax(0,1.05fr)_minmax(0,1fr)]">
      {/* Left: AI Summary */}
      <Card className="min-w-0">
        <CardHeader>
          <div>
            <CardTitle>AI 今日总结：今天聊了些什么</CardTitle>
            <CardDescription>
              {summary
                ? `生成于 ${formatTimeShort(summary.created_at)} · 基于 ${summary.transcript_count} 条转写 · 模型 ${summary.model_name}`
                : "点击「重新生成总结」基于 FunASR-Nano 转写生成结构化纪要"}
            </CardDescription>
          </div>
          <CardAction className="flex flex-wrap items-center gap-2">
            <Select value={scopeChannel} onValueChange={setScopeChannel}>
              <SelectTrigger className="h-8 w-36 rounded-full text-xs">
                <SelectValue placeholder="全部通道" />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="all">全部开启通道</SelectItem>
                {channels.map((ch) => (
                  <SelectItem key={ch.channel_id} value={String(ch.channel_id)}>
                    D{ch.channel_id} · {ch.name}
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
            >
              重新生成总结
            </StatefulButton>
          </CardAction>
        </CardHeader>

        <CardContent className="space-y-4">
          {summaryBtnState === "loading" && (
            <div className="rounded-xl border border-border bg-muted/40 p-4">
              <ThinkingShimmer>正在调用本地 vLLM 提炼今日对话重点...</ThinkingShimmer>
            </div>
          )}

          {!summary ? (
            <div className="rounded-xl border border-dashed border-border p-8 text-center text-sm text-muted-foreground">
              暂无今日总结，可先到「录音库与回溯」提取今日录像语音，或直接点击右上角重新生成。
            </div>
          ) : !overview && topics.length === 0 ? (
            <div className="rounded-xl border border-border bg-muted/30 p-4 text-sm whitespace-pre-wrap leading-relaxed">
              {summary.summary_markdown}
            </div>
          ) : (
            <div className="space-y-4">
              {overview && (
                <div className="rounded-xl border border-border bg-muted/35 p-4 text-sm leading-relaxed">
                  {overview}
                </div>
              )}

              {topics.map((topic, idx) => (
                <div
                  key={idx}
                  className="space-y-1.5 rounded-r-xl border-l-2 border-primary bg-primary/5 p-3.5"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="font-semibold text-foreground">
                      {topic.title || `议题 ${idx + 1}`}
                    </span>
                    <div className="flex flex-wrap gap-1.5">
                      {topic.time_range && (
                        <AnimatedBadge status="info" size="sm" showIcon={false}>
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
                    <ul className="list-disc space-y-1 pl-4 text-xs text-foreground/90">
                      {(topic.key_points || []).map((kp, kIdx) => (
                        <li key={kIdx}>{kp}</li>
                      ))}
                    </ul>
                  )}
                </div>
              ))}

              {decisions.length > 0 && (
                <div className="rounded-xl border border-emerald-500/25 bg-emerald-500/5 p-3.5">
                  <h4 className="mb-2 text-xs font-semibold text-emerald-500">结论与共识</h4>
                  <ul className="list-disc space-y-1 pl-4 text-xs">
                    {decisions.map((d, i) => (
                      <li key={i}>{d}</li>
                    ))}
                  </ul>
                </div>
              )}

              {actionItems.length > 0 && (
                <div className="rounded-xl border border-amber-500/25 bg-amber-500/5 p-3.5">
                  <h4 className="mb-2 text-xs font-semibold text-amber-500">后续待办</h4>
                  <ul className="list-disc space-y-1 pl-4 text-xs">
                    {actionItems.map((a, i) => (
                      <li key={i}>{a}</li>
                    ))}
                  </ul>
                </div>
              )}
            </div>
          )}
        </CardContent>
      </Card>

      {/* Right: Transcripts + Inline Audio Clip Playback */}
      <Card className="min-w-0">
        <CardHeader>
          <div>
            <CardTitle>对话原文与录音切片</CardTitle>
            <CardDescription>
              按通道自动聚合连续对话轮次并过滤远麦回声，点击单句可试听 WAV 原声
            </CardDescription>
          </div>
          <CardAction className="flex flex-wrap items-center gap-2">
            <Tabs value={viewMode} onValueChange={(v) => setViewMode(v as "sessions" | "raw")} variant="segment">
              <TabsList>
                <TabsTrigger value="sessions" className="text-xs">
                  按会话聚合 ({sessions.length})
                </TabsTrigger>
                <TabsTrigger value="raw" className="text-xs">
                  原始逐条 ({displayedTranscripts.length})
                </TabsTrigger>
              </TabsList>
            </Tabs>
            <Button
              type="button"
              variant="secondary"
              size="sm"
              disabled={cleaning}
              onClick={handleCleanupNoise}
              className="h-8 rounded-lg text-xs"
            >
              <Eraser className="size-3.5" />
              {cleaning ? "清理中..." : "清理噪声/重复"}
            </Button>
          </CardAction>
        </CardHeader>
        <CardContent className="space-y-4">
          <div className="flex flex-wrap items-center gap-2">
            <Select
              value={filterChannel}
              onValueChange={(v) => {
                setFilterChannel(v);
                handleSearch(v, keyword);
              }}
            >
              <SelectTrigger className="h-9 w-36 rounded-lg text-xs">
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

            <Input
              aria-label="搜索对话关键词"
              placeholder="搜索对话关键词..."
              value={keyword}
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
              className="min-w-[160px] flex-1"
              classNames={{ field: "h-9 rounded-lg text-xs" }}
            />

            <Button
              type="button"
              variant="secondary"
              size="sm"
              onClick={() => handleSearch()}
              className="h-9 rounded-lg"
            >
              <Search className="size-3.5" />
              筛选
            </Button>
          </div>

          <div className="max-h-[640px] space-y-3 overflow-y-auto pr-1">
            {displayedTranscripts.length === 0 ? (
              <div className="rounded-xl border border-dashed border-border p-8 text-center text-sm text-muted-foreground">
                暂无匹配的语音转写记录。
              </div>
            ) : viewMode === "sessions" ? (
              sessions.map((sess) => (
                <div
                  key={sess.key}
                  className="space-y-2.5 rounded-xl border border-border bg-muted/25 p-3.5"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                    <div className="flex flex-wrap items-center gap-1.5">
                      <AnimatedBadge status="info" size="sm" showIcon={false}>
                        D{sess.channel_id} · {sess.channel_name}
                      </AnimatedBadge>
                      <AnimatedBadge status="neutral" size="sm" showIcon={false}>
                        {sess.turns.length} 句
                      </AnimatedBadge>
                      {sess.persons.map((pp) => (
                        <AnimatedBadge key={pp.person_id} status="warning" size="sm" showIcon={false}>
                          {pp.name}
                        </AnimatedBadge>
                      ))}
                    </div>
                    <div className="flex items-center gap-2 text-muted-foreground">
                      <span>
                        {formatTimeShort(sess.start_time)}–{formatTimeShort(sess.end_time)}
                      </span>
                      {onJumpToVideo && (
                        <Button
                          type="button"
                          variant="ghost"
                          size="sm"
                          onClick={() => onJumpToVideo(sess.channel_id, sess.start_time)}
                          className="h-6 rounded-md px-1.5 text-[11px] text-primary hover:bg-primary/10"
                        >
                          <Video className="size-3" />
                          回看监控
                        </Button>
                      )}
                    </div>
                  </div>

                  <div className="space-y-2 border-l-2 border-primary/40 pl-3">
                    {sess.turns.map((turn) => (
                      <div key={turn.id} className="space-y-1.5">
                        <div className="flex items-start justify-between gap-2">
                          <p className="min-w-0 flex-1 text-sm leading-relaxed text-foreground">
                            <span className="mr-2 font-mono text-[11px] text-muted-foreground">
                              {formatTimeShort(turn.start_time)}
                            </span>
                            {turn.text}
                          </p>
                          <div className="flex shrink-0 items-center gap-1">
                            {turn.has_audio && turn.audio_url && (
                              <Button
                                type="button"
                                variant="ghost"
                                size="sm"
                                onClick={() =>
                                  setExpandedAudioId((prev) => (prev === turn.id ? null : turn.id))
                                }
                                title="试听或下载原声切片"
                                className="h-6 rounded-md px-1.5 text-[11px] text-muted-foreground hover:text-foreground"
                              >
                                <Volume2 className="size-3" />
                                {Number(turn.duration_sec || 0).toFixed(0)}s
                              </Button>
                            )}
                            <Button
                              type="button"
                              variant="ghost"
                              size="sm"
                              onClick={() => handleDeleteTranscript(turn)}
                              title="删除此条转写"
                              className="h-6 w-6 rounded-md p-0 text-muted-foreground hover:text-destructive"
                            >
                              <Trash2 className="size-3" />
                            </Button>
                          </div>
                        </div>
                        {expandedAudioId === turn.id && turn.has_audio && turn.audio_url && (
                          <AudioClipPlayer
                            src={turn.audio_url}
                            downloadHref={`${turn.audio_url}?download=1`}
                            label="原声"
                            durationHint={turn.duration_sec}
                            compact
                          />
                        )}
                      </div>
                    ))}
                  </div>
                </div>
              ))
            ) : (
              displayedTranscripts.map((item) => (
                <div
                  key={item.id}
                  className="space-y-2 rounded-xl border border-border bg-muted/25 p-3"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                    <div className="flex items-center gap-2">
                      <AnimatedBadge status="info" size="sm" showIcon={false}>
                        D{item.channel_id} · {item.channel_name}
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
                      {(item.present_persons || []).map((pp) => (
                        <AnimatedBadge key={pp.person_id} status="warning" size="sm" showIcon={false}>
                          {pp.name}
                        </AnimatedBadge>
                      ))}
                    </div>
                    <div className="flex items-center gap-1.5 text-muted-foreground">
                      <span>
                        {formatTimeShort(item.start_time)} · {Number(item.duration_sec || 0).toFixed(1)}s
                      </span>
                      {onJumpToVideo && (
                        <Button
                          type="button"
                          variant="ghost"
                          size="sm"
                          onClick={() => onJumpToVideo(item.channel_id, item.start_time)}
                          className="h-6 rounded-md px-1.5 text-[11px] text-primary hover:bg-primary/10"
                        >
                          <Video className="size-3" />
                          回看监控
                        </Button>
                      )}
                      <Button
                        type="button"
                        variant="ghost"
                        size="sm"
                        onClick={() => handleDeleteTranscript(item)}
                        title="删除此条转写"
                        className="h-6 w-6 rounded-md p-0 text-muted-foreground hover:text-destructive"
                      >
                        <Trash2 className="size-3" />
                      </Button>
                    </div>
                  </div>

                  <p className="text-sm leading-relaxed text-foreground">{item.text}</p>

                  {item.has_audio && item.audio_url && (
                    <AudioClipPlayer
                      src={item.audio_url}
                      downloadHref={`${item.audio_url}?download=1`}
                      label="原声"
                      durationHint={item.duration_sec}
                      compact
                    />
                  )}
                </div>
              ))
            )}
          </div>
        </CardContent>
      </Card>
    </div>
  );
}
