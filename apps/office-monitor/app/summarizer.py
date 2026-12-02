"""OpenAI-compatible LLM integration for daily office conversation summaries & Q&A."""

from __future__ import annotations

import json
import logging
import re
from typing import Any

import httpx

from .config import Settings

logger = logging.getLogger(__name__)

_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def _format_transcript_lines(transcripts: list[dict[str, Any]], max_chars: int = 24000) -> str:
    """Format chronological transcripts into compact '[HH:MM][通道][在场人员] 内容' lines."""
    lines: list[str] = []
    for item in transcripts:
        st = str(item.get("start_time", ""))
        hhmm = st[11:16] if len(st) >= 16 else st
        ch_name = item.get("channel_name") or f"通道 D{item.get('channel_id')}"
        text = str(item.get("text", "")).strip()
        if text:
            present = [p.get("name", "") for p in (item.get("present_persons") or []) if p.get("name")]
            who = f"[在场: {'、'.join(present)}]" if present else ""
            lines.append(f"[{hhmm}][{ch_name}]{who} {text}")
    joined = "\n".join(lines)
    if len(joined) > max_chars:
        # Keep earliest context + most recent discussions within context budget
        head_budget = int(max_chars * 0.25)
        tail_budget = max_chars - head_budget - 60
        joined = (
            joined[:head_budget]
            + "\n...（中间部分早期记录已省略，保留关键开头与最新对话）...\n"
            + joined[-tail_budget:]
        )
    return joined


def _extract_json_block(raw_text: str) -> dict[str, Any] | None:
    text = (raw_text or "").strip()
    if not text:
        return None
    text = _CODE_FENCE_RE.sub("", text).strip()
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        try:
            parsed = json.loads(text[start : end + 1])
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
    return None


def _build_markdown_from_topics(payload: dict[str, Any]) -> str:
    parts: list[str] = []
    overview = str(payload.get("overview", "")).strip()
    if overview:
        parts.append(f"### 今日核心概览\n{overview}")

    topics = payload.get("topics") or []
    if topics:
        parts.append("### 主要讨论议题")
        for idx, t in enumerate(topics, 1):
            title = t.get("title", f"议题 {idx}")
            tr = t.get("time_range", "")
            chs = "、".join(t.get("channels") or [])
            meta = " | ".join(x for x in (tr, chs) if x)
            header = f"{idx}. **{title}**" + (f"（{meta}）" if meta else "")
            parts.append(header)
            if t.get("summary"):
                parts.append(f"   {t['summary']}")
            for kp in t.get("key_points") or []:
                parts.append(f"   - {kp}")

    decisions = payload.get("decisions") or []
    if decisions:
        parts.append("### 已形成结论 / 共识")
        for d in decisions:
            parts.append(f"- {d}")

    actions = payload.get("action_items") or []
    if actions:
        parts.append("### 后续待办事项")
        for a in actions:
            parts.append(f"- {a}")

    return "\n\n".join(parts).strip()


class DailySummarizer:
    """Connects to local vLLM / OpenAI-compatible chat endpoint."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.base_url = settings.llm_base_url.rstrip("/")

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.settings.llm_api_key:
            headers["Authorization"] = f"Bearer {self.settings.llm_api_key}"
        return headers

    def check_health(self) -> dict[str, Any]:
        """Check whether the configured OpenAI-compatible LLM endpoint is reachable."""
        try:
            with httpx.Client(timeout=4.0) as client:
                resp = client.get(f"{self.base_url}/models", headers=self._headers())
                resp.raise_for_status()
                data = resp.json()
                models = [m.get("id") for m in data.get("data", []) if isinstance(m, dict)]
                return {
                    "reachable": True,
                    "model": self.settings.llm_model,
                    "available_models": models,
                    "error": "",
                }
        except Exception as exc:
            return {
                "reachable": False,
                "model": self.settings.llm_model,
                "available_models": [],
                "error": str(exc),
            }

    async def _chat(self, system_prompt: str, user_prompt: str, temperature: float = 0.2) -> str:
        payload = {
            "model": self.settings.llm_model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "max_tokens": max(self.settings.llm_max_tokens, 8192),
            "temperature": temperature,
            "reasoning_effort": "low",
        }
        async with httpx.AsyncClient(timeout=float(self.settings.llm_timeout_sec)) as client:
            resp = await client.post(
                f"{self.base_url}/chat/completions",
                headers=self._headers(),
                json=payload,
            )
            if resp.status_code in (400, 422):
                payload.pop("reasoning_effort", None)
                resp = await client.post(
                    f"{self.base_url}/chat/completions",
                    headers=self._headers(),
                    json=payload,
                )
            resp.raise_for_status()
            data = resp.json()
        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError("LLM returned no choices")
        msg = choices[0].get("message") or {}
        content = (msg.get("content") or "").strip()
        if not content:
            raise RuntimeError("LLM returned empty content (reasoning exceeded token budget)")
        return content

    async def generate_summary(
        self,
        date_str: str,
        transcripts: list[dict[str, Any]],
        scope: str = "all",
    ) -> tuple[str, dict[str, Any]]:
        """Summarize today's conversations into structured JSON + readable Markdown."""
        if not transcripts:
            empty_topics = {
                "overview": f"{date_str} 暂未采集到有效语音转写记录。请确认已开启对应区域的语音转写，或点击「回溯今日录像」补录。",
                "topics": [],
                "decisions": [],
                "action_items": [],
            }
            return _build_markdown_from_topics(empty_topics), empty_topics

        formatted = _format_transcript_lines(transcripts)
        system_prompt = (
            "你是办公室智能纪要助手。你需要根据安防摄像头远场拾音的语音转写记录，"
            "整理出清晰、客观、实用的中文工作日报总结。\n"
            "注意：\n"
            "1. 远场语音转写可能存在少量同音错别字或碎片短句，请结合上下文理解核心语义，但严禁编造记录中不存在的事实、数字或人名。\n"
            "2. 忽略无意义的口头禅、纯寒暄或明显误识别碎片。\n"
            "3. 严格返回合法 JSON 对象（不要额外解释），字段格式如下：\n"
            "{\n"
            '  "overview": "2-4句话概括今天整体沟通重点",\n'
            '  "topics": [\n'
            "    {\n"
            '      "time_range": "HH:MM-HH:MM",\n'
            '      "channels": ["通道名"],\n'
            '      "title": "议题标题",\n'
            '      "summary": "简明扼要的讨论内容",\n'
            '      "key_points": ["关键信息1", "关键信息2"]\n'
            "    }\n"
            "  ],\n"
            '  "decisions": ["明确结论或共识"],\n'
            '  "action_items": ["需要跟进的待办事项"]\n'
            "}"
        )
        user_prompt = (
            f"日期：{date_str}\n范围：{scope}\n共 {len(transcripts)} 条转写片段，请整理今日对话纪要：\n\n"
            f"{formatted}"
        )

        raw = await self._chat(system_prompt, user_prompt, temperature=0.15)
        parsed = _extract_json_block(raw)
        if parsed:
            topics_obj = {
                "overview": str(parsed.get("overview", "")).strip(),
                "topics": parsed.get("topics") if isinstance(parsed.get("topics"), list) else [],
                "decisions": parsed.get("decisions") if isinstance(parsed.get("decisions"), list) else [],
                "action_items": parsed.get("action_items") if isinstance(parsed.get("action_items"), list) else [],
            }
            markdown = _build_markdown_from_topics(topics_obj) or raw
            return markdown, topics_obj

        fallback_obj = {
            "overview": raw[:300],
            "topics": [],
            "decisions": [],
            "action_items": [],
        }
        return raw, fallback_obj

    async def answer_question(
        self,
        date_str: str,
        question: str,
        transcripts: list[dict[str, Any]],
    ) -> str:
        """Answer a user question grounded strictly in the day's transcripts."""
        if not transcripts:
            return f"{date_str} 暂时没有语音转写记录，无法回答该问题。请先开启实时语音监听或使用「回溯今日录像」补录。"

        formatted = _format_transcript_lines(transcripts)
        system_prompt = (
            "你是办公室会议与对话检索助手。请仅依据提供的语音转写记录回答用户提问，"
            "在回答中尽量标注对应的[时间]和[通道名]作为依据。"
            "如果记录中没有提及相关内容，请如实说明未在当日记录中发现相关讨论，不要猜测或编造。"
        )
        user_prompt = (
            f"日期：{date_str}\n"
            f"用户问题：{question.strip()}\n\n"
            f"当日对话转写记录（按时间顺序）：\n{formatted}"
        )
        return await self._chat(system_prompt, user_prompt, temperature=0.15)
