"""The language model behind the agent.

``ClaudeModel`` calls the Claude API. ``OllamaModel`` calls an open model served on your own
computer by Ollama, which needs no key and costs nothing. ``ScriptedModel`` replays fixed
replies, so the whole agent loop runs in tests and CI without a key or any cost.
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any, Protocol

DEFAULT_MODEL = "claude-opus-5-5"
# A small open model that runs on an ordinary laptop: about 2.5 GB to download, follows
# instructions and calls tools well for its size, and has no slow "thinking" phase.
DEFAULT_OLLAMA_MODEL = "qwen3:4b-instruct"
DEFAULT_OLLAMA_URL = "http://localhost:11434"
PROVIDERS = ("anthropic", "ollama")


@dataclass
class ModelReply:
    content: list[dict[str, Any]]  # the assistant blocks, appended to history unchanged
    stop_reason: str
    usage: dict[str, int] = field(default_factory=dict)
    refusal_category: str | None = None


class Model(Protocol):
    def reply(
        self, system: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> ModelReply: ...


def _block_to_dict(block: Any) -> dict[str, Any]:
    if isinstance(block, dict):
        return block
    if hasattr(block, "to_dict"):
        return dict(block.to_dict())
    return dict(block.model_dump(exclude_none=True))


class ClaudeModel:
    """Claude through the Anthropic SDK.

    - Adaptive thinking is always on for this model; ``effort`` sets how hard it thinks.
    - The system prompt and tool list never change during a session, so they are cached.
      Everything that changes per turn (time, memories, agenda) goes in the user message.
    - The conversation is cached too (``cache_conversation``): a top-level breakpoint
      follows the end of the history, so each tool step reads everything already sent
      instead of paying full price for it again. One-off requests, like the live
      benchmark's single questions, turn this off: their tail is never read back.
    - Server-side fallbacks are on: if a request is declined by a safety classifier, the
      API retries it on a fallback model inside the same call.
    - Web search runs on Anthropic's side, so results arrive already inside the reply.
    """

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        effort: str = "medium",
        web_search: bool = True,
        max_tokens: int = 16000,
        cache_conversation: bool = True,
        client: Any = None,
    ) -> None:
        if client is None:
            import anthropic

            client = anthropic.Anthropic()
        self.client = client
        self.model = model
        self.effort = effort
        self.web_search = web_search
        self.max_tokens = max_tokens
        self.cache_conversation = cache_conversation

    def reply(
        self, system: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> ModelReply:
        all_tools = list(tools)
        if self.web_search:
            all_tools.append({"type": "web_search_20260209", "name": "web_search", "max_uses": 5})
        extra: dict[str, Any] = {}
        if self.cache_conversation:
            extra["cache_control"] = {"type": "ephemeral"}
        response = self.client.beta.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            messages=messages,
            tools=all_tools,
            thinking={"type": "adaptive"},
            output_config={"effort": self.effort},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            **extra,
        )
        usage = response.usage
        category = None
        if response.stop_reason == "refusal" and getattr(response, "stop_details", None):
            category = response.stop_details.category
        return ModelReply(
            content=[_block_to_dict(b) for b in response.content],
            stop_reason=response.stop_reason or "end_turn",
            usage={
                "input_tokens": usage.input_tokens or 0,
                "output_tokens": usage.output_tokens or 0,
                "cache_read_input_tokens": getattr(usage, "cache_read_input_tokens", 0) or 0,
                "cache_creation_input_tokens": getattr(usage, "cache_creation_input_tokens", 0)
                or 0,
            },
            refusal_category=category,
        )


class ModelUnavailableError(RuntimeError):
    """The model can't be reached; the message says what to do about it."""


def ollama_url() -> str:
    """Where Ollama listens: ``APPY_OLLAMA_URL``, else Ollama's own ``OLLAMA_HOST``."""
    url = os.environ.get("APPY_OLLAMA_URL") or os.environ.get("OLLAMA_HOST") or ""
    url = url.strip().rstrip("/")
    if not url:
        return DEFAULT_OLLAMA_URL
    if "://" not in url:
        url = "http://" + url
    if url.count(":") == 1:  # OLLAMA_HOST may be a bare host
        url += ":11434"
    return url.replace("://0.0.0.0", "://127.0.0.1")


_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)


class OllamaModel:
    """An open model served by Ollama on this computer, through its native chat API.

    - Free and local: no key, and nothing leaves the machine.
    - Temperature 0, so a rerun gives the same answers.
    - ``num_ctx`` is set explicitly. Ollama's default window is small and it silently drops
      the start of a longer prompt, which would hide memories from the model.
    - Tools are translated to and from Ollama's function-calling format, so chat works too.
      Web search is Claude-only and isn't offered.
    """

    def __init__(
        self,
        model: str = DEFAULT_OLLAMA_MODEL,
        *,
        base_url: str | None = None,
        max_tokens: int = 2000,
        num_ctx: int = 8192,
        timeout: float = 900.0,
    ) -> None:
        self.model = model
        self.base_url = (base_url or ollama_url()).rstrip("/")
        self.max_tokens = max_tokens
        self.num_ctx = num_ctx
        self.timeout = timeout
        self._calls = 0

    def _post(self, path: str, payload: dict[str, Any] | None) -> dict[str, Any]:
        data = None if payload is None else json.dumps(payload).encode()
        request = urllib.request.Request(
            self.base_url + path,
            data=data,
            headers={"Content-Type": "application/json"},
            method="GET" if payload is None else "POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                return dict(json.loads(response.read().decode() or "{}"))
        except urllib.error.HTTPError as error:
            detail = error.read().decode(errors="replace")[:300]
            if error.code == 404 and "not found" in detail.lower():
                raise ModelUnavailableError(self._pull_hint()) from error
            raise ModelUnavailableError(f"Ollama answered {error.code}: {detail}") from error
        except (urllib.error.URLError, ConnectionError, TimeoutError) as error:
            raise ModelUnavailableError(
                f"Ollama isn't answering at {self.base_url}. Start the Ollama app "
                "(or run `ollama serve`), then try again."
            ) from error

    def _pull_hint(self) -> str:
        return f"Ollama doesn't have {self.model} yet. Run `ollama pull {self.model}` first."

    def check(self) -> None:
        """Fail early, with a fix, if Ollama isn't running or the model isn't pulled."""
        tags = self._post("/api/tags", None)
        names = {m.get("name", "") for m in tags.get("models", [])}
        names |= {n.removesuffix(":latest") for n in names}
        if self.model not in names:
            raise ModelUnavailableError(self._pull_hint())

    def reply(
        self, system: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> ModelReply:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, *to_ollama_messages(messages)],
            "stream": False,
            "options": {"temperature": 0, "num_ctx": self.num_ctx, "num_predict": self.max_tokens},
        }
        if tools:
            payload["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": t["name"],
                        "description": t.get("description", ""),
                        "parameters": t.get("input_schema", {"type": "object"}),
                    },
                }
                for t in tools
                if "name" in t and "input_schema" in t
            ]
        data = self._post("/api/chat", payload)
        message = data.get("message") or {}
        content: list[dict[str, Any]] = []
        said = _THINK.sub("", str(message.get("content") or "")).strip()
        if said:
            content.append({"type": "text", "text": said})
        for call in message.get("tool_calls") or []:
            function = call.get("function") or {}
            arguments = function.get("arguments") or {}
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except ValueError:
                    arguments = {}
            self._calls += 1
            content.append(
                {
                    "type": "tool_use",
                    "id": str(call.get("id") or f"call_{self._calls}"),
                    "name": str(function.get("name", "")),
                    "input": arguments if isinstance(arguments, dict) else {},
                }
            )
        if any(b["type"] == "tool_use" for b in content):
            stop = "tool_use"
        elif data.get("done_reason") == "length":
            stop = "max_tokens"
        else:
            stop = "end_turn"
        return ModelReply(
            content=content,
            stop_reason=stop,
            usage={
                "input_tokens": int(data.get("prompt_eval_count") or 0),
                "output_tokens": int(data.get("eval_count") or 0),
            },
        )


def _plain(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            str(b.get("text", "")) if isinstance(b, dict) else str(b)
            for b in content
            if not isinstance(b, dict) or b.get("type", "text") == "text"
        )
    return str(content)


def to_ollama_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Anthropic-style history to Ollama's: text stays text, tool_use becomes tool_calls,
    and each tool_result becomes a ``tool`` message named after the call it answers.
    Blocks only Claude makes (thinking, server tool results) are dropped."""
    names: dict[str, str] = {}
    out: list[dict[str, Any]] = []
    for message in messages:
        role, content = message["role"], message.get("content", "")
        if isinstance(content, str):
            out.append({"role": role, "content": content})
            continue
        texts: list[str] = []
        calls: list[dict[str, Any]] = []
        results: list[dict[str, Any]] = []
        for block in content:
            kind = block.get("type")
            if kind == "text":
                texts.append(str(block.get("text", "")))
            elif kind == "tool_use":
                names[str(block.get("id"))] = str(block.get("name", ""))
                calls.append(
                    {"function": {"name": block.get("name"), "arguments": block.get("input", {})}}
                )
            elif kind == "tool_result":
                results.append(
                    {
                        "role": "tool",
                        "tool_name": names.get(str(block.get("tool_use_id")), ""),
                        "content": _plain(block.get("content", "")),
                    }
                )
        out.extend(results)
        if texts or calls:
            entry: dict[str, Any] = {"role": role, "content": "\n\n".join(texts)}
            if calls:
                entry["tool_calls"] = calls
            out.append(entry)
    return out


def make_model(
    provider: str, model: str | None = None, *, effort: str = "medium", **options: Any
) -> Model:
    """The model for ``provider``; ``model`` defaults to that provider's default."""
    if provider == "ollama":
        return OllamaModel(model or DEFAULT_OLLAMA_MODEL, **options)
    if provider == "anthropic":
        return ClaudeModel(model=model or DEFAULT_MODEL, effort=effort, **options)
    raise ValueError(f"unknown provider {provider!r}; use one of {', '.join(PROVIDERS)}")


def model_label(provider: str, model: str) -> str:
    """How a model is named in caches and reports, so answers from two never mix."""
    return model if provider == "anthropic" else f"{provider}/{model}"


class ScriptedModel:
    """Replays replies in order and records every request it was sent."""

    def __init__(self, replies: Iterable[ModelReply]) -> None:
        self.replies = list(replies)
        self.requests: list[dict[str, Any]] = []

    def reply(
        self, system: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> ModelReply:
        # Deep enough copy that later appends to the history don't rewrite what was sent.
        self.requests.append(
            {"system": system, "messages": [dict(m) for m in messages], "tools": tools}
        )
        if not self.replies:
            raise RuntimeError("ScriptedModel ran out of replies")
        return self.replies.pop(0)


def text(value: str) -> ModelReply:
    """A scripted final answer."""
    return ModelReply(content=[{"type": "text", "text": value}], stop_reason="end_turn")


def tool_calls(*calls: tuple[str, str, dict[str, Any]], preamble: str = "") -> ModelReply:
    """A scripted reply that calls tools: (id, name, input) tuples."""
    content: list[dict[str, Any]] = []
    if preamble:
        content.append({"type": "text", "text": preamble})
    content += [{"type": "tool_use", "id": i, "name": n, "input": a} for i, n, a in calls]
    return ModelReply(content=content, stop_reason="tool_use")


def api_key_available() -> bool:
    return bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"))
