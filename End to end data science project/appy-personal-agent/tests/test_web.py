"""The web app: its JSON API on the demo user, and the server's security checks."""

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
from appy.connectors import Services, load_services
from appy.db import connect
from appy.demo import seed_if_empty
from appy.model import ScriptedModel, text, tool_calls
from appy.web.api import Api
from appy.web.server import Config, serve_in_thread
from fakes import clear_connector_settings

NOW = datetime(2026, 10, 1, 9, 0)


@pytest.fixture(autouse=True)
def _no_connectors(monkeypatch):  # type: ignore[no-untyped-def]
    clear_connector_settings(monkeypatch)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)


@pytest.fixture
def outbox(tmp_path: Path) -> Path:
    return tmp_path / "outbox"


@pytest.fixture
def services(outbox: Path) -> Services:
    return load_services(outbox=str(outbox))


@pytest.fixture
def db(tmp_path: Path) -> Path:
    path = tmp_path / "appy.db"
    conn = connect(path)
    assert seed_if_empty(conn, FixedClock(NOW))
    conn.close()
    return path


@pytest.fixture
def api(db: Path, services: Services) -> Api:
    return Api(db, clock=FixedClock(NOW), services=services)


def get(api: Api, path: str, **query: str) -> Any:
    status, value = api.handle("GET", path, query, None)
    assert status == 200, value
    return value


def post(api: Api, path: str, body: dict[str, Any] | None = None) -> tuple[int, Any]:
    return api.handle("POST", path, {}, body or {})


# --- the API ----------------------------------------------------------------------------


def test_every_screen_has_data_for_the_demo_user(api: Api) -> None:
    overview = get(api, "/api/overview")
    assert overview["greeting"] == "Good morning"
    assert overview["approvals"] == 1
    assert overview["inbox"]["urgent"] >= 1
    assert overview["nudges"] and overview["events"]

    pending = get(api, "/api/approvals")["pending"]
    email = pending[0]["email"]
    assert email["to"] == "coach@example.com" and email["body"] and email["editable"]
    assert get(api, "/api/approvals")["sending"]["email"] == "outbox"

    inbox = get(api, "/api/inbox", days="30")
    first = inbox["messages"][0]
    assert first["label"] in {"urgent", "needs_you", "fyi", "ignore"} and first["reason"]
    assert get(api, f"/api/messages/{first['id']}")["body"]

    followups = get(api, "/api/followups")
    assert followups["tasks"] and followups["i_owe"] and followups["waiting_on"]
    calendar = get(api, "/api/calendar", days="3", minutes="60")
    assert len(calendar["days"]) == 3 and calendar["minutes"] == 60
    assert get(api, "/api/week")["focus"]
    expenses = get(api, "/api/expenses", month="2026-09")  # the receipts came last month
    assert expenses["summary"]["currencies"]["USD"]["total"]
    assert expenses["items"]
    assert get(api, "/api/trips")["trips"][0]["warnings"]
    assert get(api, "/api/chats")["messages"]
    assert get(api, "/api/search", q="plumber")["passages"][0]["title"] == "Apartment"
    settings = get(api, "/api/settings")
    assert {c["name"] for c in settings["connections"]} >= {"Mail", "Calendar", "Slack"}
    assert settings["chat_ready"] is False
    assert get(api, "/api/memories")["memories"]


def test_edit_then_approve_writes_the_edited_email_to_the_outbox(api: Api, outbox: Path) -> None:
    approval = get(api, "/api/approvals")["pending"][0]
    draft_id = approval["email"]["draft_id"]
    status, edited = post(
        api,
        f"/api/drafts/{draft_id}",
        {"subject": "First session", "body": "Hi Coach,\n\nMonday works.\n\nAlex"},
    )
    assert status == 200 and edited["changed"] is True
    shown = get(api, "/api/approvals")["pending"][0]["email"]
    assert shown["subject"] == "First session" and shown["edited"] is True

    status, done = post(api, f"/api/approvals/{approval['id']}/approve")
    assert status == 200, done
    written = list(outbox.glob("*.eml"))
    assert len(written) == 1 and "Monday works." in written[0].read_text()
    assert get(api, "/api/approvals")["pending"] == []
    assert get(api, "/api/approvals")["recent"][0]["id"] == approval["id"]
    status, again = post(api, f"/api/approvals/{approval['id']}/approve")
    assert status in (400, 404, 409) and "error" in again
    assert len(list(outbox.glob("*.eml"))) == 1  # nothing sent twice


def test_reject_sends_nothing(api: Api, outbox: Path) -> None:
    approval_id = get(api, "/api/approvals")["pending"][0]["id"]
    status, rejected = post(api, f"/api/approvals/{approval_id}/reject")
    assert status == 200 and rejected["status"] == "rejected"
    assert not outbox.exists() or not list(outbox.iterdir())


def test_todos_round_trip(api: Api) -> None:
    status, task = post(api, "/api/tasks", {"title": "Call the bank", "due": "tomorrow 10am"})
    assert status == 200
    tasks = {t["id"]: t for t in get(api, "/api/followups")["tasks"]}
    assert tasks[task["id"]]["due"].startswith("2026-10-02T10:00")
    assert post(api, f"/api/tasks/{task['id']}/done")[0] == 200
    assert post(api, f"/api/tasks/{task['id']}/done")[0] == 404

    status, reminder = post(api, "/api/reminders", {"text": "Water plants", "at": "friday 6pm"})
    assert status == 200 and reminder["at"] == "2026-10-02T18:00"
    assert post(api, "/api/reminders", {"text": "No time"})[0] == 400
    status, bad = post(api, "/api/reminders", {"text": "Nope", "at": "blorp"})
    assert status == 400 and "blorp" in bad["error"]
    assert post(api, "/api/tasks", {"title": "   "})[0] == 400

    promise = {"direction": "i_owe", "person": "Priya", "what": "Send the slides"}
    status, added = post(api, "/api/commitments", promise)
    assert status == 200 and added["id"]
    assert post(api, f"/api/commitments/{added['id']}/done")[0] == 200
    open_ids = {c["id"] for c in get(api, "/api/followups")["i_owe"]}
    assert added["id"] not in open_ids


def test_relabel_a_message_and_its_sender(api: Api) -> None:
    message = get(api, "/api/inbox", days="30")["messages"][0]
    status, result = post(
        api, f"/api/messages/{message['id']}/label", {"label": "fyi", "sender": True}
    )
    assert status == 200 and result["applied_to"]
    labels = {m["id"]: m["label"] for m in get(api, "/api/inbox", days="30")["messages"]}
    assert labels[message["id"]] == "fyi"
    assert post(api, f"/api/messages/{message['id']}/label", {"label": "spam"})[0] == 400


def test_settings_are_checked(api: Api) -> None:
    status, saved = post(api, "/api/settings", {"key": "vip_senders", "value": "@x.example"})
    assert status == 200 and saved["value"] == "@x.example"
    assert post(api, "/api/settings", {"key": "work_start_hour", "value": "nine"})[0] == 400
    assert post(api, "/api/settings", {"key": "work_end_hour", "value": "99"})[0] == 400
    assert post(api, "/api/settings", {"key": "work_end_hour", "value": "18"})[0] == 200


def test_unknown_pages_and_methods(api: Api) -> None:
    assert api.handle("GET", "/api/nothing", {}, None)[0] == 404
    assert api.handle("POST", "/api/overview", {}, {})[0] == 405
    assert api.handle("GET", "/api/approvals/1/approve", {}, None)[0] == 405
    assert api.handle("GET", "/api/expenses", {"month": "2026-13"}, None)[0] == 400
    assert api.handle("GET", "/api/calendar", {"days": "many"}, None)[0] == 400
    assert api.handle("GET", "/api/messages/nope", {}, None)[0] == 404
    assert post(api, "/api/approvals/999/approve")[0] in (400, 404)


def test_forget_a_memory(api: Api) -> None:
    memories = get(api, "/api/memories")["memories"]
    assert post(api, f"/api/memories/{memories[0]['id']}/forget")[0] == 200
    left = {m["id"] for m in get(api, "/api/memories")["memories"]}
    assert memories[0]["id"] not in left


def test_refresh_keeps_going_past_a_broken_connection(api: Api) -> None:
    class Broken:
        name = "gmail"

        def search(self, *args: Any, **kwargs: Any) -> Any:
            raise OSError("network down")

        list_ids = fetch = recent = search

    api.services.mail = Broken()  # type: ignore[assignment]
    status, result = post(api, "/api/refresh")
    assert status == 200
    assert any(p.startswith("mail:") for p in result["problems"])
    assert {"commitments", "receipts", "trips"} <= set(result["done"])


def test_chat_needs_a_model(api: Api) -> None:
    status, value = post(api, "/api/chat", {"message": "hi"})
    assert status == 503 and "ANTHROPIC_API_KEY" in value["error"]


def test_chat_runs_tools_and_survives_a_failed_call(db: Path, services: Services) -> None:
    model = ScriptedModel(
        [
            tool_calls(("t1", "note_write", {"title": "Gate code", "body": "4521"})),
            text("Saved it as a note."),
        ]
    )
    api = Api(db, clock=FixedClock(NOW), services=services, model_factory=lambda: model)
    status, reply = post(api, "/api/chat", {"message": "remember the gate code 4521"})
    assert status == 200, reply
    assert reply["text"] == "Saved it as a note."
    assert reply["tools"] == [{"name": "note_write", "error": False}]
    assert get(api, "/api/search", q="gate code")["passages"]

    status, failed = post(api, "/api/chat", {"message": "and again"})  # the script is used up
    assert status == 502 and "model call failed" in failed["error"]
    model.replies.append(text("Still here."))
    status, reply = post(api, "/api/chat", {"message": "hello?"})
    assert status == 200 and reply["text"] == "Still here."
    assert post(api, "/api/chat", {"message": ""})[0] == 400
    assert post(api, "/api/chat", {"message": "x" * 9000})[0] == 400


# --- the server -------------------------------------------------------------------------


@pytest.fixture
def server(api: Api) -> Iterator[Config]:
    config = Config(port=0)
    running, _ = serve_in_thread(api, config)
    yield config
    running.shutdown()
    running.server_close()


def request(
    config: Config,
    method: str,
    path: str,
    body: bytes | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    connection = http.client.HTTPConnection("127.0.0.1", config.port, timeout=10)
    sent = {"Host": f"127.0.0.1:{config.port}", **(headers or {})}
    connection.request(method, path, body=body, headers=sent)
    response = connection.getresponse()
    data = response.read()
    connection.close()
    return response.status, {k.lower(): v for k, v in response.getheaders()}, data


def write(config: Config, path: str, value: Any = None, **headers: str) -> tuple[int, Any]:
    sent = {"Content-Type": "application/json", "X-Appy-Token": config.token, **headers}
    status, _, data = request(config, "POST", path, json.dumps(value or {}).encode(), sent)
    return status, json.loads(data) if data else None


def test_page_carries_the_token_and_strict_headers(server: Config) -> None:
    status, headers, page = request(server, "GET", "/")
    assert status == 200 and server.token.encode() in page
    assert b"__APPY_TOKEN__" not in page
    csp = headers["content-security-policy"]
    assert "script-src 'self'" in csp and "frame-ancestors 'none'" in csp
    assert "unsafe-inline" not in csp
    assert headers["x-frame-options"] == "DENY"
    assert headers["cache-control"] == "no-store"
    for name, kind in [("/app.js", "javascript"), ("/app.css", "text/css"), ("/icon.svg", "svg")]:
        status, headers, _ = request(server, "GET", name)
        assert status == 200 and kind in headers["content-type"], name
    assert request(server, "GET", "/../src/appy/db.py")[0] == 404
    assert request(server, "GET", "/static/app.js")[0] == 404


def test_reads_work_and_writes_need_the_token(server: Config) -> None:
    status, _, data = request(server, "GET", "/api/overview")
    assert status == 200 and json.loads(data)["approvals"] == 1
    no_token = {"Content-Type": "application/json"}
    assert request(server, "POST", "/api/refresh", b"{}", no_token)[0] == 403
    stale = {"Content-Type": "application/json", "X-Appy-Token": "stale"}
    assert request(server, "POST", "/api/refresh", b"{}", stale)[0] == 403
    assert write(server, "/api/refresh", Origin="http://evil.example")[0] == 403
    origin = f"http://127.0.0.1:{server.port}"
    assert write(server, "/api/refresh", Origin=origin)[0] == 200
    form = {"Content-Type": "text/plain", "X-Appy-Token": server.token}
    assert request(server, "POST", "/api/refresh", b"{}", form)[0] == 415
    token = {"Content-Type": "application/json", "X-Appy-Token": server.token}
    assert request(server, "POST", "/api/refresh", b"{nope", token)[0] == 400
    assert request(server, "POST", "/api/refresh", b"[1]", token)[0] == 400
    assert request(server, "POST", "/api/refresh", b"x" * 70_000, token)[0] == 413
    assert request(server, "POST", "/", b"{}", token)[0] == 405
    assert request(server, "PUT", "/api/overview")[0] == 405
    status, body = write(server, "/api/tasks", {"title": "From the page"})
    assert status == 200 and body["id"]


def test_a_refused_write_closes_the_connection(server: Config) -> None:
    connection = http.client.HTTPConnection("127.0.0.1", server.port, timeout=10)
    host = {"Host": f"127.0.0.1:{server.port}", "Content-Type": "application/json"}
    connection.request("POST", "/api/tasks", body=b'{"title": "x"}', headers=host)
    response = connection.getresponse()
    response.read()
    assert response.status == 403 and response.getheader("Connection") == "close"
    connection.close()
    ok = {**host, "X-Appy-Token": server.token}
    connection = http.client.HTTPConnection("127.0.0.1", server.port, timeout=10)
    for title in ("one", "two"):  # a good write keeps the connection open for the next
        connection.request("POST", "/api/tasks", body=json.dumps({"title": title}), headers=ok)
        response = connection.getresponse()
        response.read()
        assert response.status == 200
    connection.close()


def test_other_host_names_are_refused(server: Config) -> None:
    rebinding = {"Host": f"evil.example:{server.port}"}
    assert request(server, "GET", "/api/overview", headers=rebinding)[0] == 421
    other_port = {"Host": "127.0.0.1:1"}
    assert request(server, "GET", "/", headers=other_port)[0] == 421
    assert request(server, "GET", "/", headers={"Host": f"localhost:{server.port}"})[0] == 200


def test_access_key_for_the_network(api: Api) -> None:
    config = Config(port=0, access_key="sesame")
    running, _ = serve_in_thread(api, config)
    try:
        assert request(config, "GET", "/")[0] == 401
        assert request(config, "GET", "/api/overview")[0] == 401
        assert request(config, "GET", "/?key=wrong")[0] == 401
        status, headers, _ = request(config, "GET", "/?key=sesame")
        assert status == 303 and headers["location"] == "/"
        cookie = headers["set-cookie"]
        assert "HttpOnly" in cookie and "SameSite=Strict" in cookie
        jar = {"Cookie": cookie.split(";")[0]}
        assert request(config, "GET", "/api/overview", headers=jar)[0] == 200
        assert request(config, "GET", "/", headers={"X-Appy-Key": "sesame"})[0] == 200
    finally:
        running.shutdown()
        running.server_close()


def test_host_rules() -> None:
    local = Config(host="127.0.0.1", port=8765)
    assert local.local_only
    assert local.allowed_host("127.0.0.1:8765")
    assert local.allowed_host("localhost:8765")
    assert local.allowed_host("[::1]:8765")
    assert not local.allowed_host("127.0.0.1:8766")
    assert not local.allowed_host("appy.example:8765")
    assert not local.allowed_host("127.0.0.1")
    assert not local.allowed_host(None)
    network = Config(host="0.0.0.0", port=8765)
    assert not network.local_only
    assert network.allowed_host("192.168.1.20:8765")
    assert not network.allowed_host("192.168.1.20:9999")


# --- the command ------------------------------------------------------------------------


class _Stopped:
    """Stands in for the server: serving stops at once, as Ctrl+C would."""

    def serve_forever(self) -> None:
        raise KeyboardInterrupt

    def server_close(self) -> None:
        pass


def test_web_command_keeps_the_demo_apart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    seen: list[Config] = []

    def fake_server(api: Api, config: Config, **_: Any) -> _Stopped:
        seen.append(config)
        return _Stopped()

    monkeypatch.setattr("appy.web.server.make_server", fake_server)
    monkeypatch.setattr("appy.cli.DEFAULT_DB", tmp_path / "home" / "appy.db")
    monkeypatch.setattr("appy.cli.default_db", lambda: tmp_path / "home" / "appy.db")
    real = tmp_path / "home" / "appy.db"
    assert main(["--db", str(real), "web", "--demo"]) == 0
    out = capsys.readouterr().out
    assert "http://127.0.0.1:8765/" in out and "demo.db" in out
    assert "Chat is off" in out
    assert (tmp_path / "home" / "demo.db").exists() and not real.exists()
    assert seen[0].access_key is None

    assert main(["--db", str(tmp_path / "mine.db"), "web", "--host", "0.0.0.0"]) == 0
    out = capsys.readouterr().out
    assert seen[1].access_key and f"?key={seen[1].access_key}" in out
    assert "Keep the key private" in out
