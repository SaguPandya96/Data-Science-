from __future__ import annotations

import json
from datetime import datetime, timedelta

import pytest

from appy import followups, prefs
from appy.briefing import build_brief
from appy.cli import main
from appy.connectors.mail import MailMessage, store
from appy.db import connect
from appy.memory.store import MemoryStore
from appy.tools.registry import ToolContext
from fakes import full_toolbox

ME = "me@example.com"
NOW = datetime(2026, 10, 1, 9, 0)


def message(
    id: str,
    body: str,
    *,
    sender: str = "Priya <priya@example.com>",
    to: tuple[str, ...] = (ME,),
    hours_ago: float = 1,
    thread: str | None = None,
    sent: bool = False,
    headers: dict[str, str] | None = None,
) -> MailMessage:
    return MailMessage(
        id=id,
        thread_id=thread or f"t-{id}",
        sender=sender,
        to=to,
        subject="subject",
        received_at=NOW - timedelta(hours=hours_ago),
        body=body,
        labels=("SENT",) if sent else (),
        headers=headers or {},
    )


@pytest.fixture
def tools(conn, clock):  # type: ignore[no-untyped-def]
    return full_toolbox(ToolContext(conn, clock, MemoryStore(conn, clock), "t"))


def run(tools, name: str, **args):  # type: ignore[no-untyped-def]
    result = tools.run("t", name, args)
    assert not result.is_error, result.output
    return json.loads(result.output)


def test_an_ask_to_me_becomes_something_i_owe(conn, clock) -> None:
    store(conn, [message("a", "Hi,\n\nCould you send the deck by 3pm today?\n\nThanks")], clock)
    assert followups.scan_mail(conn, [ME], NOW) == 1
    [owed] = followups.open_commitments(conn)
    assert (owed.direction, owed.person) == ("i_owe", "Priya")
    assert owed.what == "Could you send the deck by 3pm today?"
    assert owed.due == datetime(2026, 10, 1, 15, 0)
    assert followups.scan_mail(conn, [ME], NOW) == 0  # scanning twice adds nothing


def test_the_deadline_can_be_elsewhere_in_the_message(conn, clock) -> None:
    body = "Can you review the draft? I need it by Friday."
    store(conn, [message("a", body)], clock)
    followups.scan_mail(conn, [ME], NOW)
    assert followups.open_commitments(conn)[0].due == datetime(2026, 10, 2, 17, 0)


def test_cc_newsletters_and_quoted_text_are_not_asks(conn, clock) -> None:
    store(
        conn,
        [
            message("cc", "Could you send it?", to=("team@example.com",)),
            message(
                "news",
                "Could you share this with a friend?",
                headers={"list-unsubscribe": "<https://x.example/u>"},
            ),
            message("quoted", "Sounds good.\n\nOn Mon, Sam wrote:\n> could you call me?"),
        ],
        clock,
    )
    assert followups.scan_mail(conn, [ME], NOW) == 0


def test_my_own_promises_and_questions(conn, clock) -> None:
    sent = message(
        "s",
        "I'll send the contract tomorrow. Could you confirm the start date?",
        sender=f"Me <{ME}>",
        to=("Dana Okafor <dana@example.com>",),
        sent=True,
    )
    store(conn, [sent], clock)
    followups.scan_mail(conn, [ME], NOW)
    found = {c.direction: c for c in followups.open_commitments(conn)}
    assert found["i_owe"].person == "Dana Okafor"
    assert found["i_owe"].due == datetime(2026, 10, 2, 17, 0)
    assert found["owed_to_me"].what == "Could you confirm the start date?"


def test_a_reply_in_the_thread_closes_it(conn, clock) -> None:
    store(conn, [message("a", "Could you send the deck?", thread="t1", hours_ago=5)], clock)
    followups.scan_mail(conn, [ME], NOW)
    reply = message(
        "b", "Here it is.", sender=ME, to=("priya@example.com",), thread="t1", sent=True
    )
    store(conn, [reply], clock)
    followups.scan_mail(conn, [ME], NOW)
    assert followups.open_commitments(conn) == []


def test_nudges_cover_every_kind(conn) -> None:
    followups.add(conn, "i_owe", "Priya", "deck", NOW, due=NOW - timedelta(hours=1))
    followups.add(conn, "i_owe", "Jordan", "SQL", NOW, due=NOW + timedelta(hours=5))
    followups.add(conn, "i_owe", "Lee", "far off", NOW, due=NOW + timedelta(days=9))
    followups.add(conn, "owed_to_me", "Dana", "plumber date", NOW - timedelta(days=4))
    followups.add(conn, "owed_to_me", "Ravi", "asked an hour ago", NOW - timedelta(hours=1))
    followups.add_reminder(conn, "call mom", NOW - timedelta(minutes=5), NOW)
    followups.add_reminder(conn, "later", NOW + timedelta(days=1), NOW)
    kinds = [(n.kind, n.text) for n in followups.nudges(conn, NOW)]
    assert kinds == [
        ("overdue", "Overdue for Priya: deck"),
        ("reminder", "call mom"),
        ("due_soon", "Due soon for Jordan: SQL"),
        ("follow_up", "No answer from Dana yet: plumber date"),
    ]


def test_resolve_and_reminders(conn) -> None:
    cid = followups.add(conn, "i_owe", "Priya", "deck", NOW)
    assert cid is not None
    followups.resolve(conn, cid, NOW, "dropped")
    with pytest.raises(KeyError):
        followups.resolve(conn, cid, NOW)
    with pytest.raises(ValueError):
        followups.add(conn, "sideways", "x", "y", NOW)
    rid = followups.add_reminder(conn, "x", NOW, NOW)
    followups.finish_reminder(conn, rid, NOW)
    assert followups.pending_reminders(conn) == []


def test_tools(tools, conn) -> None:
    added = run(tools, "commitment_add", direction="i_owe", person="Sam", what="book", due="friday")
    assert added["due"] == "2026-10-02T17:00"
    listed = run(tools, "commitment_list")
    assert listed["untrusted_content"] is True
    assert listed["commitments"][0]["person"] == "Sam"
    assert run(tools, "commitment_done", id=added["id"]) == {"status": "done"}
    assert run(tools, "reminder_add", text="call", at="2026-10-01T10:00")["id"] == 1
    assert tools.run("t", "reminder_add", {"text": "x", "at": "2026-09-01T10:00"}).is_error
    assert tools.run("t", "reminder_add", {"text": "x", "at": "someday"}).is_error
    assert tools.run("t", "commitment_done", {"id": 99}).is_error
    assert run(tools, "nudges")["nudges"] == []


def test_scan_tool_uses_my_email(tools, conn, clock) -> None:
    store(conn, [message("a", "Could you call me?", to=("other@example.com",))], clock)
    assert run(tools, "commitments_scan_mail")["added"] == 1  # no my_email: every message counts
    conn.execute("DELETE FROM commitments")
    prefs.set_value(conn, "my_email", ME)
    assert run(tools, "commitments_scan_mail")["added"] == 0


def test_brief_and_cli(tmp_path, conn, clock, capsys) -> None:
    followups.add(conn, "i_owe", "Priya", "deck", NOW, due=NOW - timedelta(hours=1))
    brief = build_brief(ToolContext(conn, clock, MemoryStore(conn, clock)))
    assert "People and promises:" in brief.render()
    assert "Overdue for Priya: deck" in brief.render()

    db = str(tmp_path / "a.db")
    connect(db).close()
    assert main(["--db", db, "remind", "stretch", "2030-01-01T09:00"]) == 0
    assert main(["--db", db, "commitments"]) == 0
    assert "Nothing open" in capsys.readouterr().out
    assert main(["--db", db, "scan-mail"]) == 0
    assert main(["--db", db, "nudges"]) == 0
    assert "Nothing needs a nudge" in capsys.readouterr().out
    assert main(["--db", db, "done", "5"]) == 2
