"""The free Groq option, against a fake OpenAI-compatible server: no key, no network."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from appy.agent import Agent
from appy.cli import main
from appy.db import connect
from appy.evaluation.live import AnswerCache, LiveRunStoppedError, run_live
from appy.memory.embeddings import HashingEmbedder
from appy.model import (
    DEFAULT_GROQ_MODEL,
    DailyLimitError,
    GroqModel,
    ModelUnavailableError,
    _seconds,
    make_model,
    model_label,
    to_openai_messages,
)

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "eval.toml"
# (status, body, headers) for one request
Answer = tuple[int, dict[str, Any], dict[str, str]]


def ok(text: str = "", tool_calls: list[dict[str, Any]] | None = None, finish: str = "stop"):
    message: dict[str, Any] = {"role": "assistant", "content": text}
    if tool_calls:
        message["tool_calls"] = tool_calls
    body = {
        "choices": [{"message": message, "finish_reason": finish}],
        "usage": {"prompt_tokens": 40, "completion_tokens": 6},
    }
    return 200, body, {}


def limited(message: str, retry_after: str | None = None) -> Answer:
    headers = {"retry-after": retry_after} if retry_after else {}
    return 429, {"error": {"message": message, "code": "rate_limit_exceeded"}}, headers


class FakeGroq:
    def __init__(self, respond: Callable[[dict[str, Any]], Answer], models: list[str]) -> None:
        self.respond = respond
        self.models = models
        self.requests: list[dict[str, Any]] = []
        self.auth: list[str] = []
        self.agents: list[str] = []
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None:
                pass

            def _send(self, answer: Answer) -> None:
                status, body, headers = answer
                data = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                for name, value in headers.items():
                    self.send_header(name, value)
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self) -> None:
                fake.auth.append(self.headers.get("Authorization", ""))
                if self.headers.get("Authorization") != "Bearer gsk_test":
                    self._send((401, {"error": {"message": "Invalid API Key"}}, {}))
                    return
                self._send((200, {"data": [{"id": m} for m in fake.models]}, {}))

            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if "Python-urllib" in self.headers.get("User-Agent", ""):
                    # What Groq's front door does to Python's default client signature.
                    self._send((403, {"error": "error code: 1010"}, {}))
                    return
                fake.requests.append(body)
                fake.agents.append(self.headers.get("User-Agent", ""))
                fake.auth.append(self.headers.get("Authorization", ""))
                self._send(fake.respond(body))

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/openai/v1"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def model(self, name: str = DEFAULT_GROQ_MODEL, **options: Any) -> GroqModel:
        waits: list[float] = []
        options.setdefault("requests_per_minute", 0)
        options.setdefault("sleep", waits.append)
        model = GroqModel(name, api_key="gsk_test", base_url=self.url, **options)
        model.waits = waits  # type: ignore[attr-defined]
        return model


@pytest.fixture
def serve() -> Iterator[Callable[..., FakeGroq]]:
    started: list[FakeGroq] = []

    def start(respond: Callable[[dict[str, Any]], Answer], models: list[str] | None = None):
        fake = FakeGroq(respond, models if models is not None else [DEFAULT_GROQ_MODEL])
        started.append(fake)
        return fake

    yield start
    for fake in started:
        fake.server.shutdown()
        fake.server.server_close()


def test_a_reply_is_text_sent_with_the_key_and_no_randomness(serve):
    fake = serve(lambda body: ok("You live in Austin."))
    reply = fake.model(max_tokens=300).reply(
        "Be brief.", [{"role": "user", "content": "Where?"}], []
    )
    assert reply.content == [{"type": "text", "text": "You live in Austin."}]
    assert reply.stop_reason == "end_turn"
    assert reply.usage == {"input_tokens": 40, "output_tokens": 6}
    sent = fake.requests[0]
    assert sent["model"] == DEFAULT_GROQ_MODEL == "openai/gpt-oss-20b"
    assert sent["messages"][0] == {"role": "system", "content": "Be brief."}
    assert sent["temperature"] == 0 and sent["max_completion_tokens"] == 300
    assert "tools" not in sent
    assert fake.auth == ["Bearer gsk_test"]
    assert fake.agents[0].startswith("appy-personal-agent/")


def test_gpt_oss_thinks_briefly_and_a_cut_answer_says_so(serve):
    fake = serve(lambda body: ok("Austin.", finish="length"))
    reply = fake.model("openai/gpt-oss-20b").reply("s", [{"role": "user", "content": "q"}], [])
    assert fake.requests[0]["reasoning_effort"] == "low"
    assert reply.stop_reason == "max_tokens"
    fake.model("llama-3.1-8b-instant").reply("s", [{"role": "user", "content": "q"}], [])
    assert "reasoning_effort" not in fake.requests[1]  # a model that doesn't think


def test_tools_round_trip_through_the_agent(serve, tmp_path, clock):
    def respond(body: dict[str, Any]) -> Answer:
        if body["messages"][-1]["role"] == "tool":
            return ok("Noted.")
        arguments = {"text": "The user lives in Austin.", "kind": "fact", "key": "home_city"}
        call = {
            "id": "call_9",
            "type": "function",
            "function": {"name": "remember", "arguments": json.dumps(arguments)},
        }
        return ok("", tool_calls=[call], finish="tool_calls")

    fake = serve(respond)
    agent = Agent(connect(tmp_path / "a.db"), fake.model(), clock)
    turn = agent.send("I moved to Austin.")
    assert turn.text == "Noted."
    assert [(r.name, r.is_error) for r in turn.tool_results] == [("remember", False)]
    tools = {t["function"]["name"] for t in fake.requests[0]["tools"]}
    assert "remember" in tools and all("web_search" not in t for t in tools)
    second = fake.requests[1]["messages"]
    assert second[-2]["tool_calls"][0]["id"] == "call_9"
    assert second[-1]["role"] == "tool" and second[-1]["tool_call_id"] == "call_9"


def test_history_translation_keeps_call_ids_and_drops_claude_only_blocks():
    history = [
        {"role": "user", "content": "hi"},
        {
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "..."},
                {"type": "tool_use", "id": "t1", "name": "remember", "input": {"k": 1}},
            ],
        },
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "t1", "content": "saved"},
                {"type": "text", "text": "thanks"},
            ],
        },
    ]
    assert to_openai_messages(history) == [
        {"role": "user", "content": "hi"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "t1",
                    "type": "function",
                    "function": {"name": "remember", "arguments": '{"k": 1}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "t1", "content": "saved"},
        {"role": "user", "content": "thanks"},
    ]


def test_a_per_minute_limit_is_waited_out_and_retried(serve):
    answers = [limited("Rate limit reached ... tokens per minute (TPM). Please try again in 7.5s")]
    answers.append(limited("requests per minute (RPM)", retry_after="3"))
    fake = serve(lambda body: answers.pop(0) if answers else ok("Austin."))
    model = fake.model()
    assert model.reply("s", [{"role": "user", "content": "q"}], []).content[0]["text"] == "Austin."
    assert model.waits == [8.0, 3.5]  # type: ignore[attr-defined]
    assert len(fake.requests) == 3


@pytest.mark.parametrize(
    "answer",
    [
        limited("Rate limit reached for model on tokens per day (TPD): Limit 500000"),
        limited("Rate limit reached on requests per day (RPD): Limit 14400"),
        limited("Rate limit reached", retry_after="3600"),
    ],
)
def test_a_daily_limit_stops_at_once(serve, answer):
    fake = serve(lambda body: answer)
    model = fake.model()
    with pytest.raises(DailyLimitError, match=r"daily limit .* run again later"):
        model.reply("s", [{"role": "user", "content": "q"}], [])
    assert len(fake.requests) == 1 and model.waits == []  # type: ignore[attr-defined]


def test_calls_are_spaced_to_the_per_minute_limit(serve):
    fake = serve(lambda body: ok("x"))
    model = fake.model(requests_per_minute=6)  # one call every 10 seconds
    for _ in range(2):
        model.reply("s", [{"role": "user", "content": "q"}], [])
    assert len(model.waits) == 1 and 9 < model.waits[0] <= 10  # type: ignore[attr-defined]


def test_key_problems_and_unoffered_models_name_the_fix(serve, monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    fake = serve(
        lambda body: (404, {"error": {"message": "The model `x` does not exist"}}, {}),
        models=["openai/gpt-oss-20b"],
    )
    with pytest.raises(ModelUnavailableError, match="Set GROQ_API_KEY"):
        GroqModel(base_url=fake.url).check()
    assert fake.auth == []  # nothing was sent without a key
    with pytest.raises(ModelUnavailableError, match="rejected the key"):
        GroqModel(api_key="wrong", base_url=fake.url, requests_per_minute=0).check()
    with pytest.raises(ModelUnavailableError, match="--model openai/gpt-oss-20b"):
        fake.model("llama-3.1-8b-instant").check()
    fake.model("openai/gpt-oss-20b").check()
    with pytest.raises(ModelUnavailableError, match="--model openai/gpt-oss-20b"):
        fake.model("llama-3.1-8b-instant").reply("s", [{"role": "user", "content": "q"}], [])


def test_wait_times_in_groqs_formats():
    assert _seconds("7") == 7.0
    assert _seconds("1m23.5s") == 83.5
    assert _seconds("2h0m5s") == 7205.0
    assert _seconds("250ms") == 0.25
    assert _seconds("") is None and _seconds("soon") is None


def test_providers_label_groq_apart():
    assert isinstance(make_model("groq", api_key="k"), GroqModel)
    assert model_label("groq", "llama-3.1-8b-instant") == "groq/llama-3.1-8b-instant"


def _run(model: GroqModel, cache: Path, **options: Any) -> dict[str, Any]:
    return run_live(
        CONFIG,
        model,
        model_name="groq/llama-3.1-8b-instant",
        personas=1,
        arms=["recent", "full"],
        embedder=HashingEmbedder(),
        cache_path=cache,
        workers=1,
        **options,
    )


def test_a_daily_limit_mid_run_stops_cleanly_and_the_next_run_carries_on(serve, tmp_path):
    allowance = {"left": 20}

    def respond(body: dict[str, Any]) -> Answer:
        if allowance["left"] <= 0:
            return limited("Rate limit reached on requests per day (RPD): Limit 20")
        allowance["left"] -= 1
        return ok("I don't know.")

    fake = serve(respond)
    cache = tmp_path / "answers.jsonl"
    with pytest.raises(DailyLimitError):
        _run(fake.model(), cache)
    assert len(AnswerCache(cache)) == 20
    assert len(fake.requests) == 21  # no more calls after the limit was hit

    allowance["left"] = 1000  # the next day
    results = _run(fake.model(), cache)
    assert len(AnswerCache(cache)) == 64 and len(fake.requests) == 21 + 44
    assert results["accuracy"]["full"]["all"]["correct"]["mean"] == 0.0


def test_a_time_budget_stops_before_any_new_call(serve, tmp_path):
    fake = serve(lambda body: ok("x"))
    with pytest.raises(LiveRunStoppedError):
        _run(fake.model(), tmp_path / "a.jsonl", deadline=time.monotonic() - 1)
    assert fake.requests == []


def test_an_answer_cut_short_by_a_killed_run_is_asked_again(tmp_path):
    cache = tmp_path / "a.jsonl"
    cache.write_text('{"key": "k1", "answer": "x"}\n{"key": "k2", "ans')
    assert len(AnswerCache(cache)) == 1


def test_cli_dry_run_names_groq_and_its_own_files(capsys):
    assert main(["eval-live", "--provider", "groq", "--personas", "2"]) == 1
    out = capsys.readouterr().out
    assert "Up to 384 calls on Groq's free plan, to groq/openai/gpt-oss-20b" in out
    assert "answers-groq-openai-gpt-oss-20b.jsonl" in out
    assert "not with Claude" in out and "carries on where it stopped" in out


def test_cli_without_a_key_says_where_to_get_one(capsys, monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    assert main(["eval-live", "--provider", "groq", "--personas", "1", "--yes"]) == 1
    assert "GROQ_API_KEY" in capsys.readouterr().err


def test_a_turned_away_client_signature_is_explained(serve, monkeypatch):
    import appy.model

    fake = serve(lambda body: ok("x"))
    monkeypatch.setattr(appy.model, "USER_AGENT", "Python-urllib/3.11")
    with pytest.raises(ModelUnavailableError, match="error code 1010"):
        fake.model().reply("s", [{"role": "user", "content": "q"}], [])
