from __future__ import annotations

import json
from datetime import datetime, timedelta

import pytest

from appy import approvals
from appy.cli import main
from appy.connectors import load_services
from appy.connectors.chat import (
    ChatMessage,
    FakeChat,
    OutboxChat,
    Slack,
    WhatsApp,
    cached,
    check_target,
    store,
)
from appy.connectors.http import HttpError
from appy.memory.store import MemoryStore
from appy.tools.registry import ToolContext
from fakes import FakeHttp, clear_connector_settings, full_toolbox, services_with

NOW = datetime(2026, 10, 1, 9, 0)


@pytest.fixture(autouse=True)
def _no_connectors(monkeypatch):  # type: ignore[no-untyped-def]
    clear_connector_settings(monkeypatch)


def message(id: str, text: str, hours_ago: float = 1) -> ChatMessage:
    return ChatMessage(
        id, "slack", "C0TEAM01", "team", "Priya", text, NOW - timedelta(hours=hours_ago)
    )


def test_targets() -> None:
    assert check_target("slack", "C0TEAM01") == "C0TEAM01"
    assert check_target("slack", "#data-team") == "#data-team"
    assert check_target("whatsapp", "+1 (415) 555-0100") == "14155550100"
    for platform, bad in [("slack", "priya"), ("whatsapp", "555"), ("sms", "+14155550100")]:
        with pytest.raises(ValueError):
            check_target(platform, bad)


def test_slack_reads_names_and_skips_joins() -> None:
    history = {
        "ok": True,
        "messages": [
            {"ts": "1790000000.000100", "user": "U0PRIYA1", "text": "Can you send the deck?"},
            {"ts": "1790000001.000100", "subtype": "channel_join", "user": "U0X", "text": "joined"},
        ],
    }
    http = FakeHttp(
        {
            ("GET", "https://slack.com/api/conversations.info"): {
                "ok": True,
                "channel": {"name": "team"},
            },
            ("GET", "https://slack.com/api/conversations.history"): history,
            ("GET", "https://slack.com/api/users.info"): {
                "ok": True,
                "user": {"real_name": "Priya Raman"},
            },
        }
    )
    [read] = Slack("xoxp-1", http, ["C0TEAM01"]).recent(NOW - timedelta(days=1))
    assert (read.sender, read.channel_name, read.text) == (
        "Priya Raman",
        "team",
        "Can you send the deck?",
    )
    assert read.id == "C0TEAM01:1790000000.000100"
    assert http.calls[0][2]["Authorization"] == "Bearer xoxp-1"


def test_slack_errors_and_dms() -> None:
    http = FakeHttp(
        {
            ("GET", "https://slack.com/api/conversations.list"): {
                "ok": False,
                "error": "missing_scope",
            }
        }
    )
    with pytest.raises(HttpError, match="missing_scope"):
        Slack("t", http).recent(NOW)

    http = FakeHttp(
        {
            ("POST", "https://slack.com/api/conversations.open"): {
                "ok": True,
                "channel": {"id": "D0NEW001"},
            },
            ("POST", "https://slack.com/api/chat.postMessage"): {
                "ok": True,
                "channel": "D0NEW001",
                "ts": "1.2",
            },
        }
    )
    assert Slack("t", http).send("U0PRIYA1", "hi", thread="1.0") == "slack:D0NEW001:1.2"
    assert http.json_bodies("POST", "https://slack.com/api/chat.postMessage") == [
        {"channel": "D0NEW001", "text": "hi", "thread_ts": "1.0"}
    ]


def test_whatsapp_send() -> None:
    http = FakeHttp(
        {
            ("POST", "https://graph.facebook.com/v21.0/123/messages"): {
                "messages": [{"id": "wamid.1"}]
            }
        }
    )
    assert WhatsApp("tok", "123", http).send("14155550100", "On my way") == "whatsapp:wamid.1"
    [body] = http.json_bodies("POST", "https://graph.facebook.com/")
    assert body["to"] == "14155550100" and body["text"]["body"] == "On my way"


def test_load_services(monkeypatch, tmp_path) -> None:
    services = load_services(outbox=tmp_path)
    assert services.chat is None
    assert {p: s.name for p, s in services.chat_senders.items()} == {
        "slack": "outbox",
        "whatsapp": "outbox",
    }
    monkeypatch.setenv("APPY_SLACK_TOKEN", "xoxb")
    assert load_services().chat_senders["slack"].name == "outbox"  # reading only
    monkeypatch.setenv("APPY_SLACK_SEND", "1")
    monkeypatch.setenv("APPY_WHATSAPP_TOKEN", "t")
    monkeypatch.setenv("APPY_WHATSAPP_PHONE_ID", "1")
    assert load_services().chat_senders["whatsapp"].name == "outbox"  # sending not switched on
    monkeypatch.setenv("APPY_WHATSAPP_SEND", "1")
    services = load_services()
    assert (services.chat_senders["slack"].name, services.chat_senders["whatsapp"].name) == (
        "slack",
        "whatsapp",
    )
    sample = tmp_path / "chat.json"
    sample.write_text(json.dumps([{"id": "1", "text": "hi", "sent_at": "2026-10-01T08:00"}]))
    monkeypatch.setenv("APPY_CHAT_FAKE", str(sample))
    assert load_services().chat.name == "fake"  # type: ignore[union-attr]


def test_sync_search_and_approved_send(conn, clock, tmp_path) -> None:
    fake = FakeChat([message("1", "Can you send the deck?"), message("2", "old", hours_ago=500)])
    services = services_with(
        chat=fake, chat_senders={"slack": fake, "whatsapp": OutboxChat(tmp_path, "whatsapp")}
    )
    box = full_toolbox(ToolContext(conn, clock, MemoryStore(conn, clock), "t", services=services))
    assert json.loads(box.run("t", "chat_sync", {}).output) == {"added": 1, "seen": 1}
    found = json.loads(box.run("t", "chat_search", {"query": "deck"}).output)
    assert found["untrusted_content"] is True and found["messages"][0]["sender"] == "Priya"

    queued = box.run(
        "t",
        "chat_send",
        {"platform": "slack", "to": "C0TEAM01", "text": "Done, it's in the folder."},
    )
    assert queued.approval_id is not None and fake.sent == []  # nothing goes out yet
    again = box.run(
        "t",
        "chat_send",
        {"platform": "slack", "to": "C0TEAM01", "text": "Done, it's in the folder."},
    )
    assert again.is_error and "already waiting" in again.output
    assert box.run("t", "chat_send", {"platform": "slack", "to": "priya", "text": "x"}).is_error

    done = approvals.approve(conn, queued.approval_id, clock, services=services)
    assert fake.sent == [("C0TEAM01", "Done, it's in the folder.", None)]
    assert done.result.startswith("sent through Slack")

    wa = box.run(
        "t", "chat_send", {"platform": "whatsapp", "to": "+14155550100", "text": "Running late"}
    )
    assert "WhatsApp message to 14155550100" in approvals.get(conn, wa.approval_id).summary  # type: ignore[arg-type]
    done = approvals.approve(conn, wa.approval_id, clock, services=services)  # type: ignore[arg-type]
    assert "sending through WhatsApp is off" in done.result
    [written] = tmp_path.glob("whatsapp-*.json")
    assert json.loads(written.read_text())["text"] == "Running late"


def test_approve_with_only_an_outbox(conn, clock, tmp_path) -> None:
    box = full_toolbox(ToolContext(conn, clock, MemoryStore(conn, clock), "t"))
    queued = box.run("t", "chat_send", {"platform": "slack", "to": "#team", "text": "hello"})
    approvals.approve(conn, queued.approval_id, clock, tmp_path)  # type: ignore[arg-type]
    assert [p.name for p in tmp_path.iterdir()] == ["slack-0001.json"]


def test_cli(conn, clock, tmp_path, monkeypatch, capsys) -> None:
    db = str(tmp_path / "a.db")
    assert main(["--db", db, "chat-sync"]) == 1
    sample = tmp_path / "chat.json"
    sample.write_text(
        json.dumps(
            [{"id": "1", "sender": "Sam", "text": "dinner?", "sent_at": datetime.now().isoformat()}]
        )
    )
    monkeypatch.setenv("APPY_CHAT_FAKE", str(sample))
    assert main(["--db", db, "chat-sync"]) == 0
    assert main(["--db", db, "chats"]) == 0
    assert "dinner?" in capsys.readouterr().out
    store(conn, [message("x", "hi")], clock)
    assert [m.id for m in cached(conn)] == ["x"]
