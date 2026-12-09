import { CornerDownLeft, Sparkles } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { ThinkingShimmer } from "@/components/agents/loading-states/thinking-shimmer";
import {
  MessageBubble,
  MessageBubbleContent,
} from "@/components/agents/message-bubble";
import { PromptInput } from "@/components/agents/prompt-input";
import { Button } from "@/components/motion/button/base";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/motion/select";
import { api, channelLabel, type ChannelItem } from "@/lib/api";

interface ChatTurn {
  id: string;
  role: "user" | "assistant";
  content: string;
}

interface AssistantPanelProps {
  date: string;
  channels: ChannelItem[];
  transcriptCount: number;
}

const PRESET_QUESTIONS = [
  "今天办公室重点讨论了哪些事情？",
  "今天有没有提到需要跟进的待办事项或时间节点？",
  "各区域通道分别聊了什么主题？",
];

export function AssistantPanel({
  date,
  channels,
  transcriptCount,
}: AssistantPanelProps) {
  const [scopeChannel, setScopeChannel] = useState("all");
  const [prompt, setPrompt] = useState("");
  const [loading, setLoading] = useState(false);
  const [turns, setTurns] = useState<ChatTurn[]>([]);
  const scrollRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    const el = scrollRef.current;
    if (el) el.scrollTo({ top: el.scrollHeight, behavior: "smooth" });
  }, [turns.length, loading]);

  const submitQuestion = async (text: string) => {
    const q = text.trim();
    if (!q || loading) return;
    const userTurn: ChatTurn = { id: `u-${Date.now()}`, role: "user", content: q };
    setTurns((prev) => [...prev, userTurn]);
    setPrompt("");
    setLoading(true);
    try {
      const res = await api.chat({
        date,
        question: q,
        channel_id: scopeChannel === "all" ? null : Number(scopeChannel),
      });
      setTurns((prev) => [
        ...prev,
        { id: `a-${Date.now()}`, role: "assistant", content: res.answer },
      ]);
    } catch (err) {
      setTurns((prev) => [
        ...prev,
        {
          id: `e-${Date.now()}`,
          role: "assistant",
          content: `回答失败：${err instanceof Error ? err.message : "未知错误"}`,
        },
      ]);
    } finally {
      setLoading(false);
    }
  };

  const empty = turns.length === 0 && !loading;

  return (
    <div className="mx-auto flex h-full min-h-[480px] w-full max-w-3xl flex-col gap-3 p-4 md:p-6">
      <div
        ref={scrollRef}
        role="log"
        aria-live="polite"
        aria-label="AI 问答记录"
        className="flex min-h-0 flex-1 flex-col overflow-y-auto overscroll-contain"
      >
        {empty ? (
          <div className="m-auto flex w-full max-w-xl flex-col items-center gap-5 py-8 text-center">
            <span className="grid size-12 place-items-center rounded-2xl bg-primary/10 text-primary">
              <Sparkles className="size-6" />
            </span>
            <div className="space-y-1.5">
              <h2 className="text-base font-semibold text-foreground">问问今天办公室聊了什么</h2>
              <p className="text-sm leading-relaxed text-muted-foreground">
                基于 <span className="tabular-nums">{date}</span> 的{" "}
                <span className="tabular-nums">{transcriptCount}</span> 条 FunASR-Nano
                转写记录检索回答，并标注通道与时间依据。
              </p>
            </div>
            <ul className="grid w-full gap-2" aria-label="快捷问题">
              {PRESET_QUESTIONS.map((q) => (
                <li key={q}>
                  <Button
                    type="button"
                    variant="secondary"
                    size="md"
                    onClick={() => submitQuestion(q)}
                    className="h-auto min-h-11 w-full justify-between gap-3 rounded-xl px-4 py-2.5 text-left text-sm font-normal"
                  >
                    <span className="min-w-0">{q}</span>
                    <CornerDownLeft className="size-4 shrink-0 text-muted-foreground" />
                  </Button>
                </li>
              ))}
            </ul>
          </div>
        ) : (
          <div className="flex flex-col gap-3 pb-2">
            {turns.map((t) => (
              <MessageBubble
                key={t.id}
                align={t.role === "user" ? "end" : "start"}
                variant={t.role === "user" ? "solid" : "soft"}
              >
                <MessageBubbleContent className="whitespace-pre-wrap break-words">
                  {t.content}
                </MessageBubbleContent>
              </MessageBubble>
            ))}
            {loading && (
              <MessageBubble align="start" variant="soft">
                <MessageBubbleContent>
                  <ThinkingShimmer>正在检索当日对话并生成回答...</ThinkingShimmer>
                </MessageBubbleContent>
              </MessageBubble>
            )}
          </div>
        )}
      </div>

      <div className="shrink-0 space-y-2">
        <PromptInput
          value={prompt}
          onValueChange={setPrompt}
          loading={loading}
          onSubmit={submitQuestion}
          placeholder="输入问题，例如：今天下午有没有讨论服务器部署或项目排期？"
          aria-label="向 AI 提问"
          leadingAction={
            <Select
              value={scopeChannel}
              onValueChange={setScopeChannel}
              disabled={loading}
              className="min-w-0"
            >
              <SelectTrigger className="h-8 w-auto max-w-48 rounded-xl border-0 bg-transparent px-2 py-0 text-xs text-muted-foreground hover:bg-muted">
                <SelectValue placeholder="全部通道" />
              </SelectTrigger>
              <SelectContent className="right-auto w-48">
                <SelectItem value="all">全部通道</SelectItem>
                {channels.map((ch) => (
                  <SelectItem key={ch.channel_id} value={String(ch.channel_id)}>
                    {channelLabel(ch.channel_id, ch.name)}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          }
          labels={{
            sendPrompt: "发送提问",
            stopGenerating: "正在生成",
          }}
        />
        <p className="px-2 text-center text-[11px] text-muted-foreground">
          回答由本地 vLLM 基于当日转写生成，仅供参考 · Enter 发送，Shift + Enter 换行
        </p>
      </div>
    </div>
  );
}
