"""The local open-model option, against a fake Ollama server: no download, no network."""

from __future__ import annotations

import json
import threading
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from appy.agent import Agent
from appy.cli import main
from appy.db import connect
from appy.evaluation.live import AnswerCache, run_live
from appy.memory.embeddings import HashingEmbedder
from appy.model import (
    DEFAULT_OLLAMA_MODEL,
    ClaudeModel,
    ModelUnavailableError,
    OllamaModel,
    make_model,
    model_label,
    ollama_url,
    to_ollama_messages,
)

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "eval.toml"
Responder = Callable[[dict[str, Any]], dict[str, Any]]


class FakeOllama:
    """Speaks the two endpoints Appy uses: GET /api/tags and POST /api/chat."""

    def __init__(self, models: list[str], respond: Responder) -> None:
        self.models = models
        self.respond = respond
        self.requests: list[dict[str, Any]] = []
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None:
                pass

            def _send(self, status: int, body: dict[str, Any]) -> None:
                data = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self) -> None:
                if self.path == "/api/tags":
                    self._send(200, {"models": [{"name": n} for n in fake.models]})
                else:
                    self._send(404, {"error": "404 page not found"})

            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                fake.requests.append(body)
                if body["model"] not in fake.models:
                    self._send(404, {"error": f"model '{body['model']}' not found"})
                    return
                self._send(200, fake.respond(body))

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


def said(text: str, **extra: Any) -> dict[str, Any]:
    return {
        "message": {"role": "assistant", "content": text},
        "done_reason": "stop",
        "prompt_eval_count": 12,
        "eval_count": 5,
        **extra,
    }


@pytest.fixture
def serve() -> Iterator[Callable[..., FakeOllama]]:
    started: list[FakeOllama] = []

    def start(respond: Responder, models: list[str] | None = None) -> FakeOllama:
        fake = FakeOllama(models if models is not None else ["qwen3:4b-instruct"], respond)
        started.append(fake)
        return fake

    yield start
    for fake in started:
        fake.close()


def test_a_reply_is_text_with_a_fixed_window_and_no_randomness(serve):
    fake = serve(lambda body: said("You live in Austin."))
    model = OllamaModel(base_url=fake.url, max_tokens=300)
    reply = model.reply("Be brief.", [{"role": "user", "content": "Where do I live?"}], [])
    assert reply.content == [{"type": "text", "text": "You live in Austin."}]
    assert reply.stop_reason == "end_turn"
    assert reply.usage == {"input_tokens": 12, "output_tokens": 5}
    sent = fake.requests[0]
    assert sent["model"] == DEFAULT_OLLAMA_MODEL == "qwen3:4b-instruct"
    assert sent["messages"][0] == {"role": "system", "content": "Be brief."}
    assert sent["stream"] is False and "tools" not in sent
    # Ollama's own default window is small and silently cuts long prompts, so it's set.
    assert sent["options"] == {"temperature": 0, "num_ctx": 8192, "num_predict": 300}


def test_thinking_text_is_dropped_and_a_cut_answer_says_so(serve):
    fake = serve(lambda body: said("<think>hmm</think>Austin.", done_reason="length"))
    reply = OllamaModel(base_url=fake.url).reply("s", [{"role": "user", "content": "q"}], [])
    assert reply.content == [{"type": "text", "text": "Austin."}]
    assert reply.stop_reason == "max_tokens"


def test_tools_go_out_as_functions_and_calls_come_back_as_tool_use(serve):
    def respond(body: dict[str, Any]) -> dict[str, Any]:
        return said(
            "",
            message={
                "role": "assistant",
                "content": "",
                "tool_calls": [{"function": {"name": "remember", "arguments": {"key": "x"}}}],
            },
        )

    fake = serve(respond)
    tool = {"name": "remember", "description": "Save it.", "input_schema": {"type": "object"}}
    reply = OllamaModel(base_url=fake.url).reply(
        "s", [{"role": "user", "content": "q"}], [tool, {"type": "web_search_20260209"}]
    )
    assert fake.requests[0]["tools"] == [
        {
            "type": "function",
            "function": {
                "name": "remember",
                "description": "Save it.",
                "parameters": {"type": "object"},
            },
        }
    ]
    assert reply.stop_reason == "tool_use"
    assert reply.content == [
        {"type": "tool_use", "id": "call_1", "name": "remember", "input": {"key": "x"}}
    ]


def test_history_translates_tool_use_and_results_and_drops_claude_only_blocks():
    history = [
        {"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]},
        {
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "..."},
                {"type": "text", "text": "Saving."},
                {"type": "tool_use", "id": "t1", "name": "remember", "input": {"k": 1}},
            ],
        },
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "t1", "content": "saved"},
                {
                    "type": "tool_result",
                    "tool_use_id": "t1",
                    "content": [{"type": "text", "text": "again"}],
                },
            ],
        },
        {"role": "assistant", "content": "Done."},
    ]
    assert to_ollama_messages(history) == [
        {"role": "user", "content": "a\n\nb"},
        {
            "role": "assistant",
            "content": "Saving.",
            "tool_calls": [{"function": {"name": "remember", "arguments": {"k": 1}}}],
        },
        {"role": "tool", "tool_name": "remember", "content": "saved"},
        {"role": "tool", "tool_name": "remember", "content": "again"},
        {"role": "assistant", "content": "Done."},
    ]


def test_the_agent_runs_a_tool_through_the_local_model(serve, tmp_path, clock):
    def respond(body: dict[str, Any]) -> dict[str, Any]:
        if body["messages"][-1]["role"] == "tool":
            return said("Noted, I'll remember that.")
        arguments = {"text": "The user lives in Austin.", "kind": "fact", "key": "home_city"}
        call = {"function": {"name": "remember", "arguments": arguments}}
        return said("", message={"role": "assistant", "content": "", "tool_calls": [call]})

    fake = serve(respond)
    agent = Agent(connect(tmp_path / "a.db"), OllamaModel(base_url=fake.url), clock)
    turn = agent.send("I moved to Austin.")
    assert turn.text == "Noted, I'll remember that."
    assert [(r.name, r.is_error) for r in turn.tool_results] == [("remember", False)]
    assert fake.requests[1]["messages"][-1]["tool_name"] == "remember"


def test_check_names_the_fix_when_the_model_is_missing_or_ollama_is_down(serve):
    fake = serve(lambda body: said("x"), models=["llama3.2:3b", "mistral:latest"])
    OllamaModel("llama3.2:3b", base_url=fake.url).check()
    OllamaModel("mistral", base_url=fake.url).check()  # ":latest" is implied
    with pytest.raises(ModelUnavailableError, match=r"ollama pull qwen3:4b-instruct"):
        OllamaModel(base_url=fake.url).check()
    with pytest.raises(ModelUnavailableError, match=r"ollama pull qwen3:4b-instruct"):
        OllamaModel(base_url=fake.url).reply("s", [{"role": "user", "content": "q"}], [])
    down = OllamaModel(base_url=fake.url)
    fake.close()
    with pytest.raises(ModelUnavailableError, match="isn't answering"):
        down.check()


def test_the_address_comes_from_the_environment(monkeypatch):
    monkeypatch.delenv("APPY_OLLAMA_URL", raising=False)
    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    assert ollama_url() == "http://localhost:11434"
    monkeypatch.setenv("OLLAMA_HOST", "0.0.0.0")
    assert ollama_url() == "http://127.0.0.1:11434"
    monkeypatch.setenv("APPY_OLLAMA_URL", "http://box.lan:9999/")
    assert ollama_url() == "http://box.lan:9999"


def test_providers_pick_the_model_and_label_it_apart():
    assert isinstance(make_model("ollama"), OllamaModel)
    assert make_model("ollama", "llama3.2:3b").model == "llama3.2:3b"  # type: ignore[attr-defined]
    assert isinstance(make_model("anthropic", client=object()), ClaudeModel)
    with pytest.raises(ValueError, match="unknown provider"):
        make_model("openai")
    assert model_label("anthropic", "claude-opus-5-5") == "claude-opus-5-5"
    assert model_label("ollama", "qwen3:4b-instruct") == "ollama/qwen3:4b-instruct"


def test_live_check_runs_on_the_local_model_and_keeps_its_answers_apart(serve, tmp_path):
    fake = serve(lambda body: said("I don't know."))
    cache = tmp_path / "answers.jsonl"

    def run(model: Any, name: str) -> dict[str, Any]:
        return run_live(
            CONFIG,
            model,
            model_name=name,
            personas=1,
            arms=["recent", "full"],
            embedder=HashingEmbedder(),
            cache_path=cache,
            workers=1,
        )

    results = run(OllamaModel(base_url=fake.url), "ollama/qwen3:4b-instruct")
    assert len(fake.requests) == len(AnswerCache(cache)) == 64
    assert results["accuracy"]["full"]["all"]["correct"]["mean"] == 0.0
    # Another model never reuses those answers, even in the same file.
    other = serve(lambda body: said("I don't know."), models=["llama3.2:3b"])
    run(OllamaModel("llama3.2:3b", base_url=other.url), "ollama/llama3.2:3b")
    assert len(other.requests) == 64 and len(AnswerCache(cache)) == 128


def test_cli_dry_run_names_the_local_model_and_its_own_files(capsys):
    assert main(["eval-live", "--provider", "ollama", "--personas", "10"]) == 1
    out = capsys.readouterr().out
    assert "Up to 1,920 calls, free on this computer, to ollama/qwen3:4b-instruct" in out
    assert "answers-ollama-qwen3-4b-instruct.jsonl" in out
    assert "not with Claude" in out and "--yes" in out


def test_cli_stops_with_the_fix_when_ollama_is_not_running(capsys, monkeypatch):
    monkeypatch.setenv("APPY_OLLAMA_URL", "http://127.0.0.1:9")  # nothing listens there
    assert main(["eval-live", "--provider", "ollama", "--personas", "1", "--yes"]) == 1
    assert "isn't answering" in capsys.readouterr().err
    assert main(["chat", "--provider", "ollama"]) == 1
    assert "isn't answering" in capsys.readouterr().err
