"""OpenAI-compatible LLM integration for daily office conversation summaries & Q&A."""

from __future__ import annotations

import asyncio
import json
import logging
import re
from datetime import datetime
from typing import Any

import httpx

from .config import Settings

logger = logging.getLogger(__name__)

_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


# Characters of transcript sent in one request
MAX_PROMPT_CHARS = 24000
# Below this agreement with the second recognizer a transcript is almost always invented text
DROP_CONFIDENCE = 0.10
DOUBTFUL_CONFIDENCE = 0.30
_MERGE_GAP_SEC = 60.0
_MERGE_MAX_CHARS = 400


def _transcript_lines(transcripts: list[dict[str, Any]]) -> list[str]:
    """Format chronological transcripts as '[HH:MM][通道][在场人员] 内容', joining consecutive turns of a channel.

    Lines the second recognizer contradicts are left out; doubtful ones are marked with （存疑）.
    """
    lines: list[str] = []
    prev_key: tuple[str, str] | None = None
    prev_end: datetime | None = None
    for item in transcripts:
        text = str(item.get("text", "")).strip()
        confidence = item.get("confidence")
        if not text or (confidence is not None and confidence < DROP_CONFIDENCE):
            continue
        if confidence is not None and confidence < DOUBTFUL_CONFIDENCE:
            text = f"（存疑）{text}"
        ch_name = item.get("channel_name") or f"通道 D{item.get('channel_id')}"
        present = [p["name"] for p in (item.get("present_persons") or []) if p["is_known"]]
        who = f"[在场: {'、'.join(present)}]" if present else ""
        start = datetime.fromisoformat(item["start_time"])
        key = (ch_name, who)
        if (
            key == prev_key
            and prev_end is not None
            and (start - prev_end).total_seconds() <= _MERGE_GAP_SEC
            and len(lines[-1]) + len(text) <= _MERGE_MAX_CHARS
        ):
            lines[-1] += f" {text}"
        else:
            lines.append(f"[{start:%H:%M}][{ch_name}]{who} {text}")
        prev_key, prev_end = key, datetime.fromisoformat(item["end_time"])
    return lines


def _split_chunks(lines: list[str], max_chars: int = MAX_PROMPT_CHARS) -> list[str]:
    """Pack lines into prompt-sized chunks from the start, so earlier chunks stay identical as the day grows."""
    chunks: list[list[str]] = []
    size = 0
    for line in lines:
        if not chunks or size + len(line) + 1 > max_chars:
            chunks.append([])
            size = 0
        chunks[-1].append(line)
        size += len(line) + 1
    return ["\n".join(c) for c in chunks]


def _bigrams(text: str) -> set[str]:
    chars = [c for c in text.lower() if c.isalnum()]
    return {a + b for a, b in zip(chars, chars[1:])}


def _select_relevant(lines: list[str], question: str, max_chars: int = MAX_PROMPT_CHARS) -> str:
    """Whole day when it fits, else the lines sharing most wording with the question, then the latest ones."""
    if sum(len(x) + 1 for x in lines) <= max_chars:
        return "\n".join(lines)
    wanted = _bigrams(question)
    ranked = sorted(range(len(lines)), key=lambda i: (len(wanted & _bigrams(lines[i])), i), reverse=True)
    picked: list[int] = []
    size = 0
    for i in ranked:
        size += len(lines[i]) + 1
        if size > max_chars:
            break
        picked.append(i)
    return "\n".join(lines[i] for i in sorted(picked))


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
        # Notes of already full chunks, so a refresh only sends what is new
        self._chunk_notes: dict[tuple[str, str], str] = {}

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
        chunks = _split_chunks(_transcript_lines(transcripts))
        if not chunks:
            empty_topics = {
                "overview": f"{date_str} 暂未采集到有效语音转写记录。请确认已开启对应区域的语音转写，或点击「回溯今日录像」补录。",
                "topics": [],
                "decisions": [],
                "action_items": [],
            }
            return _build_markdown_from_topics(empty_topics), empty_topics

        system_prompt = (
            "你是办公室智能纪要助手。你需要根据安防摄像头远场拾音的语音转写记录，"
            "整理出清晰、客观、实用的中文工作日报总结。\n"
            "注意：\n"
            "1. 远场语音转写可能存在少量同音错别字或碎片短句，请结合上下文理解核心语义，但严禁编造记录中不存在的事实、数字或人名。\n"
            "2. 忽略无意义的口头禅、纯寒暄或明显误识别碎片；标有（存疑）的内容可能是误识别，不能单独作为结论或待办的依据。\n"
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
        header = f"日期：{date_str}\n范围：{scope}\n"
        if len(chunks) == 1:
            user_prompt = f"{header}共 {len(transcripts)} 条转写片段，请整理今日对话纪要：\n\n{chunks[0]}"
        else:
            notes = await self._summarize_chunks(system_prompt, header, chunks)
            user_prompt = (
                f"{header}当天对话较多，已按时间先后分成 {len(notes)} 段分别整理。请合并为一份全天纪要："
                "合并重复议题，保留各时段的重要内容，不要新增分段纪要中没有的信息。\n\n"
                + "\n\n".join(f"第 {i} 段：\n{n}" for i, n in enumerate(notes, 1))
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

    async def _summarize_chunks(self, system_prompt: str, header: str, chunks: list[str]) -> list[str]:
        known = self._chunk_notes
        keys = [(header, chunk) for chunk in chunks]
        missing = [k for k in keys if k not in known]
        results = await asyncio.gather(
            *(
                self._chat(system_prompt, f"{header}以下是当天其中一段时间的转写，请整理这一段的纪要：\n\n{k[1]}", 0.15)
                for k in missing
            )
        )
        fresh = dict(zip(missing, results))
        notes = [fresh.get(k) or known[k] for k in keys]
        # Keep this run and the day's other scopes; the last chunk is still growing, so it is not kept.
        # Rebinding (not mutating) keeps the scheduler thread and web requests out of each other's way
        day = header.split("\n", 1)[0]
        others = {k: n for k, n in self._chunk_notes.items() if k[0] != header and k[0].startswith(day)}
        self._chunk_notes = others | dict(zip(keys[:-1], notes[:-1]))
        return notes

    async def answer_question(
        self,
        date_str: str,
        question: str,
        transcripts: list[dict[str, Any]],
    ) -> str:
        """Answer a user question grounded strictly in the day's transcripts."""
        if not transcripts:
            return f"{date_str} 暂时没有语音转写记录，无法回答该问题。请先开启实时语音监听或使用「回溯今日录像」补录。"

        formatted = _select_relevant(_transcript_lines(transcripts), question)
        system_prompt = (
            "你是办公室会议与对话检索助手。请仅依据提供的语音转写记录回答用户提问，"
            "在回答中尽量标注对应的[时间]和[通道名]作为依据。"
            "标有（存疑）的内容可能是误识别，引用时要说明。"
            "如果记录中没有提及相关内容，请如实说明未在当日记录中发现相关讨论，不要猜测或编造。"
        )
        user_prompt = (
            f"日期：{date_str}\n"
            f"用户问题：{question.strip()}\n\n"
            f"当日对话转写记录（按时间顺序）：\n{formatted}"
        )
        return await self._chat(system_prompt, user_prompt, temperature=0.15)
