"""The test server (`appy web --hosted`): a made-up user per visitor, chat on their own key."""

from __future__ import annotations

import http.client
import json
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest

from appy.cli import main
from appy.clock import FixedClock
from appy.model import Model, ScriptedModel, text
from appy.web.hosted import Sandboxes
from appy.web.server import Config, serve_in_thread
from fakes import clear_connector_settings

NOW = datetime(2026, 10, 1, 9, 0)
KEY = "gsk_" + "a" * 40
PUBLIC = "appy-test.onrender.com"


@pytest.fixture(autouse=True)
def _no_connectors(monkeypatch):  # type: ignore[no-untyped-def]
    clear_connector_settings(monkeypatch)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)


class KeyedModels:
    """Records the key each chat turn was built with, and answers from a script."""

    def __init__(self) -> None:
        self.keys: list[str] = []
        self.script = ScriptedModel([])

    def __call__(self, key: str) -> Model:
        self.keys.append(key)
        return self.script


@pytest.fixture
def models() -> KeyedModels:
    return KeyedModels()


@pytest.fixture
def sandboxes(tmp_path: Path, models: KeyedModels) -> Sandboxes:
    return Sandboxes(tmp_path / "testers", key_model=models, limit=3, clock=FixedClock(NOW))


def browser_id(n: int) -> str:
    return f"{n:032d}"


# --- each tester's own copy -------------------------------------------------------------


def test_each_tester_gets_their_own_demo_user(sandboxes: Sandboxes) -> None:
    alice, bob = sandboxes.get(browser_id(1)), sandboxes.get(browser_id(2))
    assert alice is not bob and alice.db != bob.db
    assert alice.handle("GET", "/api/overview", {}, None)[0] == 200
    status, _ = alice.handle("POST", "/api/tasks", {}, {"title": "Alice's secret plan"})
    assert status == 200
    titles = json.dumps(bob.handle("GET", "/api/followups", {}, None)[1])
    assert "Alice's secret plan" not in titles
    assert "Alice's secret plan" in json.dumps(alice.handle("GET", "/api/followups", {}, None)[1])
    assert sandboxes.get(browser_id(1)) is alice


def test_nothing_is_connected_and_approvals_stay_in_the_testers_outbox(
    sandboxes: Sandboxes, tmp_path: Path
) -> None:
    api = sandboxes.get(browser_id(1))
    connections = api.handle("GET", "/api/settings", {}, None)[1]["connections"]
    assert all(c["status"] != "on" for c in connections)
    waiting = api.handle("GET", "/api/approvals", {}, None)[1]["pending"]
    email = next(a for a in waiting if a.get("email"))
    assert api.handle("POST", f"/api/approvals/{email['id']}/approve", {}, {})[0] == 200
    sent = list((tmp_path / "testers" / browser_id(1) / "outbox").glob("*.eml"))
    assert len(sent) == 1


def test_the_least_recent_tester_is_dropped_past_the_limit(
    sandboxes: Sandboxes, tmp_path: Path
) -> None:
    for n in (1, 2, 3):
        sandboxes.get(browser_id(n))
    sandboxes.get(browser_id(1))  # used again, so 2 is now the oldest
    sandboxes.get(browser_id(4))
    assert len(sandboxes) == 3
    assert not (tmp_path / "testers" / browser_id(2)).exists()
    assert (tmp_path / "testers" / browser_id(1)).exists()


def test_start_over_brings_back_the_demo_user(sandboxes: Sandboxes) -> None:
    api = sandboxes.get(browser_id(1))
    api.handle("POST", "/api/tasks", {}, {"title": "Something new"})
    fresh = sandboxes.reset(browser_id(1))
    assert "Something new" not in json.dumps(fresh.handle("GET", "/api/followups", {}, None)[1])
    with pytest.raises(ValueError):
        sandboxes.get("../etc")


# --- chat on the tester's own key -------------------------------------------------------


def test_chat_uses_the_key_for_that_turn_only(sandboxes: Sandboxes, models: KeyedModels) -> None:
    api = sandboxes.get(browser_id(1))
    settings = api.handle("GET", "/api/settings", {}, None)[1]
    assert settings["own_key"] and settings["chat_ready"]

    status, value = api.handle("POST", "/api/chat", {}, {"message": "hi"})
    assert status == 400 and "Groq key" in value["error"]
    status, value = api.handle("POST", "/api/chat", {}, {"message": "hi", "groq_key": "x y"})
    assert status == 400 and "doesn't look like" in value["error"]

    models.script.replies += [text("Hello!"), text("Again.")]
    body = {"message": "hi", "groq_key": KEY, "session": "s1"}
    status, value = api.handle("POST", "/api/chat", {}, body)
    assert status == 200 and value["text"] == "Hello!"
    agent = api._agents["s1"]
    assert agent.model is not models.script  # nothing holds the key between turns
    status, value = api.handle("POST", "/api/chat", {}, {**body, "message": "again"})
    assert status == 200 and value["text"] == "Again."
    assert models.keys == [KEY, KEY]

    status, value = api.handle("POST", "/api/chat", {}, {**body, "message": "more"})  # used up
    assert status == 502 and KEY not in value["error"]


# --- over HTTP --------------------------------------------------------------------------


@pytest.fixture
def server(sandboxes: Sandboxes) -> Iterator[Config]:
    config = Config(host="0.0.0.0", port=0, hosted=True, public_hosts=(PUBLIC,))
    running, _ = serve_in_thread(None, config, sandboxes=sandboxes)
    yield config
    running.shutdown()
    running.server_close()


def request(
    config: Config,
    method: str,
    path: str,
    body: Any = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    connection = http.client.HTTPConnection("127.0.0.1", config.port, timeout=10)
    sent = {"Host": PUBLIC, **(headers or {})}
    data = None
    if body is not None:
        data = json.dumps(body).encode()
        sent |= {"Content-Type": "application/json", "X-Appy-Token": config.token}
    connection.request(method, path, body=data, headers=sent)
    response = connection.getresponse()
    out = response.read()
    connection.close()
    return response.status, {k.lower(): v for k, v in response.getheaders()}, out


def visit(config: Config) -> dict[str, str]:
    """Open the page as a new browser; returns its cookie header."""
    status, headers, _ = request(config, "GET", "/")
    assert status == 200
    cookie = headers["set-cookie"]
    for flag in ("HttpOnly", "Secure", "SameSite=Lax", "Max-Age="):
        assert flag in cookie
    return {"Cookie": cookie.split(";")[0]}


def test_two_browsers_get_two_copies(server: Config, sandboxes: Sandboxes) -> None:
    first, second = visit(server), visit(server)
    assert first != second
    assert request(server, "GET", "/api/overview")[0] == 401  # no cookie yet
    status, _, _ = request(server, "POST", "/api/tasks", {"title": "Mine only"}, first)
    assert status == 200
    _, _, theirs = request(server, "GET", "/api/followups", headers=second)
    _, _, mine = request(server, "GET", "/api/followups", headers=first)
    assert b"Mine only" in mine and b"Mine only" not in theirs
    status, headers, _ = request(server, "GET", "/", headers=first)
    assert status == 200 and "set-cookie" not in headers  # a returning browser keeps its copy

    assert request(server, "POST", "/api/reset", {}, first)[0] == 200
    _, _, mine = request(server, "GET", "/api/followups", headers=first)
    assert b"Mine only" not in mine
    assert len(sandboxes) == 2


def test_only_the_public_name_is_answered(server: Config) -> None:
    assert request(server, "GET", "/", headers={"Host": "evil.example"})[0] == 421
    assert request(server, "GET", "/", headers={"Host": PUBLIC + ":443"})[0] == 200
    assert Config(hosted=True).allowed_host("anything.example")  # no name given: any


def test_an_invite_is_needed_when_set(sandboxes: Sandboxes) -> None:
    config = Config(host="0.0.0.0", port=0, hosted=True, access_key="letmein")
    running, _ = serve_in_thread(None, config, sandboxes=sandboxes)
    try:
        status, _, body = request(config, "GET", "/")
        assert status == 401 and b"invite link" in body
        status, headers, _ = request(config, "GET", "/?key=letmein")
        assert status == 303 and "Secure" in headers["set-cookie"]
        invited = {"Cookie": headers["set-cookie"].split(";")[0]}
        status, headers, _ = request(config, "GET", "/", headers=invited)
        assert status == 200 and "appy_tester=" in headers["set-cookie"]
    finally:
        running.shutdown()
        running.server_close()


# --- the command ------------------------------------------------------------------------


class _Stopped:
    def serve_forever(self) -> None:
        raise KeyboardInterrupt

    def server_close(self) -> None:
        pass


def test_hosted_command_reads_the_hosts_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    seen: list[tuple[Any, Config, Any]] = []

    def fake_server(api: Any, config: Config, **options: Any) -> _Stopped:
        seen.append((api, config, options.get("sandboxes")))
        return _Stopped()

    monkeypatch.setattr("appy.web.server.make_server", fake_server)
    monkeypatch.setenv("PORT", "10000")
    monkeypatch.setenv("RENDER_EXTERNAL_HOSTNAME", PUBLIC)
    monkeypatch.setenv("APPY_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("APPY_INVITE", "letmein")
    monkeypatch.setenv("GMAIL_TOKEN", "should-not-matter")
    assert main(["web", "--hosted"]) == 0
    api, config, sandboxes = seen[0]
    assert api is None and isinstance(sandboxes, Sandboxes)
    assert config.hosted and config.host == "0.0.0.0" and config.port == 10000
    assert config.public_hosts == (PUBLIC,) and config.access_key == "letmein"
    assert sandboxes.folder == tmp_path / "data"
    out = capsys.readouterr().out
    assert "own Groq key" in out and "invite link" in out
