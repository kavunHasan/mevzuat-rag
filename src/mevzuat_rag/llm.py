"""LLM providers behind one small interface.

Order (``MEVZUAT_LLM=auto``): Claude if ``ANTHROPIC_API_KEY`` is set and the
``anthropic`` package is installed -> a local Ollama model if one answers ->
the extractive baseline, which needs nothing and makes every test and the CI
eval run without a key. ``MEVZUAT_LLM=claude|ollama|extractive`` forces one.

A conversation is a provider-neutral transcript:

* ``{"role": "user", "content": str}``
* ``{"role": "assistant", "turn": Turn}``   (``Turn.raw`` keeps the provider's
  own content blocks, e.g. Claude's thinking blocks, which must be sent back
  unchanged)
* ``{"role": "tool", "results": [ToolResult, ...]}``
"""

from __future__ import annotations

import json
import os
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import requests

from . import config

TextCallback = Callable[[str], None] | None


@dataclass
class ToolCall:
    id: str
    name: str
    args: dict


@dataclass
class Turn:
    text: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    raw: Any = None
    stop_reason: str = "end_turn"


@dataclass
class ToolResult:
    call_id: str
    name: str
    content: str  # what the model sees
    data: Any = None  # structured copy, for the extractive baseline and traces
    is_error: bool = False


@dataclass
class ToolSpec:
    name: str
    description: str
    input_schema: dict


class ProviderError(RuntimeError):
    pass


# --------------------------------------------------------------------- Claude
class ClaudeProvider:
    name = "claude"

    def __init__(self, model: str = config.CLAUDE_MODEL, effort: str | None = None) -> None:
        self.model = model
        self.effort = effort or os.environ.get("MEVZUAT_EFFORT", "medium")
        self._client = None

    def available(self) -> bool:
        if not os.environ.get("ANTHROPIC_API_KEY"):
            return False
        try:
            import anthropic  # noqa: F401
        except ImportError:
            return False
        return True

    @property
    def client(self):
        if self._client is None:
            import anthropic

            self._client = anthropic.Anthropic()
        return self._client

    @staticmethod
    def _messages(transcript: list[dict]) -> list[dict]:
        out: list[dict] = []
        for m in transcript:
            if m["role"] == "user":
                out.append({"role": "user", "content": m["content"]})
            elif m["role"] == "assistant":
                out.append({"role": "assistant", "content": m["turn"].raw})
            elif m["role"] == "tool":
                out.append(
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": r.call_id,
                                "content": r.content,
                                "is_error": r.is_error,
                            }
                            for r in m["results"]
                        ],
                    }
                )
        return out

    def turn(self, system: str, transcript: list[dict], tools: list[ToolSpec], on_text: TextCallback = None) -> Turn:
        kwargs: dict = {
            "model": self.model,
            "max_tokens": 16000,
            "system": system,
            "messages": self._messages(transcript),
            "output_config": {"effort": self.effort},
            # Server-side fallback when a safety classifier declines the request.
            "betas": ["server-side-fallback-2026-07-01"],
            "fallbacks": "default",
        }
        if tools:
            kwargs["tools"] = [
                {
                    "name": t.name,
                    "description": t.description,
                    "input_schema": t.input_schema,
                    "strict": True,
                    "eager_input_streaming": True,
                }
                for t in tools
            ]
        with self.client.beta.messages.stream(**kwargs) as stream:
            for text in stream.text_stream:
                if on_text:
                    on_text(text)
            msg = stream.get_final_message()
        if msg.stop_reason == "refusal":
            raise ProviderError("Claude declined the request")
        if msg.stop_reason == "max_tokens":
            raise ProviderError("Claude hit max_tokens")
        calls = []
        for b in msg.content:
            if b.type == "tool_use":
                args = b.input if isinstance(b.input, dict) else {}
                calls.append(ToolCall(b.id, b.name, args))
        text = "".join(b.text for b in msg.content if b.type == "text").strip()
        return Turn(text=text, tool_calls=calls, raw=msg.content, stop_reason=msg.stop_reason or "end_turn")


# --------------------------------------------------------------------- Ollama
class OllamaProvider:
    name = "ollama"

    def __init__(self, model: str = config.OLLAMA_MODEL, host: str = config.OLLAMA_HOST) -> None:
        self.model = model
        self.host = host.rstrip("/")

    def available(self) -> bool:
        try:
            r = requests.get(f"{self.host}/api/tags", timeout=2)
            names = {m.get("name", "") for m in r.json().get("models", [])}
            return r.ok and any(n == self.model or n.startswith(self.model + ":") for n in names)
        except (requests.RequestException, ValueError):
            return False

    @staticmethod
    def _messages(system: str, transcript: list[dict]) -> list[dict]:
        out: list[dict] = [{"role": "system", "content": system}]
        for m in transcript:
            if m["role"] == "user":
                out.append({"role": "user", "content": m["content"]})
            elif m["role"] == "assistant":
                t: Turn = m["turn"]
                msg: dict = {"role": "assistant", "content": t.text}
                if t.tool_calls:
                    msg["tool_calls"] = [{"function": {"name": c.name, "arguments": c.args}} for c in t.tool_calls]
                out.append(msg)
            elif m["role"] == "tool":
                for r in m["results"]:
                    out.append({"role": "tool", "content": r.content, "tool_name": r.name})
        return out

    def turn(self, system: str, transcript: list[dict], tools: list[ToolSpec], on_text: TextCallback = None) -> Turn:
        body: dict = {
            "model": self.model,
            "stream": False,
            "options": {"temperature": 0.1, "num_ctx": 16384},
            "messages": self._messages(system, transcript),
        }
        if tools:
            body["tools"] = [
                {
                    "type": "function",
                    "function": {"name": t.name, "description": t.description, "parameters": t.input_schema},
                }
                for t in tools
            ]
        r = requests.post(f"{self.host}/api/chat", json=body, timeout=600)
        r.raise_for_status()
        msg = r.json()["message"]
        calls = []
        for k, c in enumerate(msg.get("tool_calls") or []):
            fn = c.get("function", {})
            args = fn.get("arguments") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {}
            calls.append(ToolCall(f"call_{uuid.uuid4().hex[:12]}_{k}", fn.get("name", ""), args))
        text = (msg.get("content") or "").strip()
        if on_text and text and not calls:
            on_text(text)
        return Turn(text=text, tool_calls=calls, raw=msg, stop_reason="tool_use" if calls else "end_turn")


def make_provider(choice: str | None = None):
    """The first available provider, or the extractive baseline (None)."""
    choice = (choice or config.LLM_CHOICE).lower()
    if choice in ("extractive", "mock", "none"):
        return None
    chain = {"claude": [ClaudeProvider()], "ollama": [OllamaProvider()]}.get(
        choice, [ClaudeProvider(), OllamaProvider()]
    )
    for p in chain:
        if p.available():
            return p
    if choice in ("claude", "ollama"):
        raise ProviderError(f"provider {choice!r} is not available")
    return None
