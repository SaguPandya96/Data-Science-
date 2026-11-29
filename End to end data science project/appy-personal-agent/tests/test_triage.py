from __future__ import annotations

import json
from datetime import datetime, timedelta

import pytest

from appy import prefs, triage
from appy.cli import main
from appy.clock import FixedClock
from appy.connectors.mail import MailMessage, store
from appy.db import connect
from appy.memory.store import MemoryStore
from appy.tools.registry import ToolContext
from fakes import full_toolbox

ME = "me@example.com"
NOW = datetime(2026, 10, 1, 9, 0)


def mail(id: str, body: str, **kw) -> MailMessage:  # type: ignore[no-untyped-def]
    fields = {
        "id": id,
        "thread_id": kw.pop("thread", f"t-{id}"),
        "sender": kw.pop("sender", "Priya <priya@work.example>"),
        "to": kw.pop("to", (ME,)),
        "subject": kw.pop("subject", id),
        "received_at": NOW - timedelta(hours=kw.pop("hours_ago", 1)),
        "body": body,
    }
    return MailMessage(**fields, **kw)


def label(message: MailMessage, **kw) -> tuple[str, str]:  # type: ignore[no-untyped-def]
    return triage.classify(message, me={ME}, now=NOW, **kw)


def test_rules() -> None:
    assert label(mail("a", "Could you send the deck by 3pm today?"))[0] == "urgent"
    assert label(mail("b", "Can you send it ASAP?"))[0] == "urgent"
    assert label(mail("c", "Could you review this when you get a chance?"))[0] == "needs_you"
    assert label(mail("d", "Thanks, all done here."))[0] == "fyi"
    assert label(mail("e", "Can you look?", to=("team@work.example",)))[0] == "fyi"
    assert label(mail("f", "Could you look?"), answered=True) == (
        "fyi",
        "you already replied in this thread",
    )
    assert label(mail("g", "Can you send it by Monday?", hours_ago=24 * 5))[1].startswith("was due")


def test_what_gets_ignored() -> None:
    assert label(mail("n", "Can you?", headers={"list-unsubscribe": "<x>"}))[0] == "ignore"
    assert label(mail("p", "Can you?", labels=("CATEGORY_PROMOTIONS",)))[0] == "ignore"
    assert label(mail("r", "Can you?", sender="noreply@shop.example"))[0] == "ignore"
    assert label(mail("s", "Can you?", sender=ME))[0] == "ignore"


def test_vips_come_first() -> None:
    boss = mail("v", "Could you take a look?", sender="Lee <lee@boss.example>")
    assert label(boss)[0] == "needs_you"
    assert label(boss, vips=["@boss.example"])[0] == "urgent"
    assert label(boss, vips=["lee@boss.example"])[0] == "urgent"
    assert label(boss, vips=["boss.example"])[0] == "needs_you"  # a domain needs its @


def test_triage_orders_answers_and_overrides(conn, clock) -> None:
    store(
        conn,
        [
            mail("fyi", "Thanks!", hours_ago=1),
            mail("ask", "Could you review the doc?", thread="t1", hours_ago=3),
            mail("hot", "Can you send it today?", hours_ago=2),
            mail("old", "Could you call?", hours_ago=24 * 10),
        ],
        clock,
    )
    items = triage.triage(conn, NOW, me=[ME])
    assert [(t.message.id, t.label) for t in items] == [
        ("hot", "urgent"),
        ("ask", "needs_you"),
        ("fyi", "fyi"),
    ]
    reply = mail(
        "re", "Done.", sender=ME, to=("priya@work.example",), thread="t1", labels=("SENT",)
    )
    store(conn, [reply], clock)
    assert {t.message.id: t.label for t in triage.triage(conn, NOW, me=[ME])}["ask"] == "fyi"

    triage.set_label(conn, "fyi", "ignore", NOW)
    assert triage.set_label(conn, "hot", "fyi", NOW, for_sender=True) == (
        "all mail from priya@work.example"
    )
    got = {t.message.id: (t.label, t.reason) for t in triage.triage(conn, NOW, me=[ME])}
    assert got["fyi"] == ("ignore", "you labeled it")
    assert got["hot"] == ("fyi", "your rule for this sender")
    with pytest.raises(KeyError):
        triage.set_label(conn, "missing", "fyi", NOW)
    with pytest.raises(ValueError):
        triage.set_label(conn, "hot", "later", NOW)


def test_tools_and_brief(conn, clock) -> None:
    store(
        conn,
        [mail("hot", "Can you send it today?"), mail("x", "Hi", sender="Sam <s@x.example>")],
        clock,
    )
    prefs.set_value(conn, "my_email", ME)
    box = full_toolbox(ToolContext(conn, clock, MemoryStore(conn, clock), "t"))
    out = json.loads(box.run("t", "inbox_triage", {}).output)
    assert out["untrusted_content"] is True
    assert out["counts"] == {"urgent": 1, "needs_you": 0, "fyi": 1, "ignore": 0}
    only = json.loads(box.run("t", "inbox_triage", {"label": "fyi"}).output)
    assert [m["id"] for m in only["messages"]] == ["x"]
    assert box.run("t", "inbox_triage", {"label": "soon"}).is_error
    assert not box.run("t", "triage_set", {"message_id": "x", "label": "ignore"}).is_error
    assert box.run("t", "triage_set", {"message_id": "nope", "label": "ignore"}).is_error

    from appy.briefing import build_brief

    assert "Inbox: 1 urgent, 0 waiting on your reply" in build_brief(box.context).render()


def test_cli(tmp_path, capsys) -> None:
    db = str(tmp_path / "a.db")
    conn = connect(db)
    store(conn, [mail("n", "Hi", headers={"list-unsubscribe": "<x>"})], FixedClock(NOW))
    conn.close()
    assert main(["--db", db, "triage"]) == 0
    assert "No synced mail" in capsys.readouterr().out  # the message is older than a week
    assert main(["--db", db, "triage", "--days", "3000"]) == 0
    assert "1 ignored" in capsys.readouterr().out
    assert main(["--db", db, "triage", "--set", "n", "fyi"]) == 0
    assert main(["--db", db, "triage", "--days", "3000"]) == 0
    assert "FYI" in capsys.readouterr().out
