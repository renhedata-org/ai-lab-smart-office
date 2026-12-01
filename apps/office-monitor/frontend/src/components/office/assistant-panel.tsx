import { useState } from "react";
import { ThinkingShimmer } from "@/components/agents/loading-states/thinking-shimmer";
import {
  MessageBubble,
  MessageBubbleContent,
} from "@/components/agents/message-bubble";
import { PromptInput } from "@/components/agents/prompt-input";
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
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/motion/select";
import { api, type ChannelItem } from "@/lib/api";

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

  return (
    <div className="mx-auto flex h-full max-w-4xl flex-col gap-4 p-4 md:p-6">
      <Card className="flex min-h-[540px] flex-1 flex-col">
        <CardHeader>
          <div>
            <CardTitle>问 AI 今天聊了什么</CardTitle>
            <CardDescription>
              基于 {date} 的 {transcriptCount} 条 FunASR-Nano 转写记录检索回答，标注通道与时间依据
            </CardDescription>
          </div>
          <CardAction>
            <Select value={scopeChannel} onValueChange={setScopeChannel}>
              <SelectTrigger className="h-8 w-36 rounded-full text-xs">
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
          </CardAction>
        </CardHeader>

        <CardContent className="flex flex-1 flex-col justify-between gap-4">
          <div className="flex flex-wrap gap-2">
            {PRESET_QUESTIONS.map((q) => (
              <Button
                key={q}
                type="button"
                variant="secondary"
                size="sm"
                disabled={loading}
                onClick={() => submitQuestion(q)}
              >
                {q}
              </Button>
            ))}
          </div>

          <div className="flex-1 space-y-3 overflow-y-auto rounded-xl border border-border bg-muted/20 p-4">
            {turns.length === 0 ? (
              <div className="flex h-48 items-center justify-center text-sm text-muted-foreground">
                在下方输入问题，或点击上方快捷问题向本地 vLLM 提问今天办公室的讨论内容。
              </div>
            ) : (
              turns.map((t) => (
                <MessageBubble
                  key={t.id}
                  align={t.role === "user" ? "end" : "start"}
                  variant={t.role === "user" ? "solid" : "soft"}
                >
                  <MessageBubbleContent className="whitespace-pre-wrap">
                    {t.content}
                  </MessageBubbleContent>
                </MessageBubble>
              ))
            )}
            {loading && (
              <MessageBubble align="start" variant="soft">
                <MessageBubbleContent>
                  <ThinkingShimmer>正在检索当日对话并生成回答...</ThinkingShimmer>
                </MessageBubbleContent>
              </MessageBubble>
            )}
          </div>

          <PromptInput
            value={prompt}
            onValueChange={setPrompt}
            loading={loading}
            onSubmit={submitQuestion}
            placeholder="输入问题，例如：今天下午有没有讨论服务器部署或项目排期？"
            labels={{
              sendPrompt: "发送提问",
              stopGenerating: "正在生成",
            }}
          />
        </CardContent>
      </Card>
    </div>
  );
}
