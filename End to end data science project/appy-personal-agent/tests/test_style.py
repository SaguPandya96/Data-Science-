from __future__ import annotations

import json
from datetime import datetime

import pytest

from appy import style
from appy.agent import Agent
from appy.cli import main
from appy.db import connect
from appy.memory.store import MemoryStore
from appy.model import ScriptedModel
from appy.tools.registry import ToolContext
from fakes import full_toolbox

NOW = datetime(2026, 10, 1, 9, 0)
APPY_DRAFT = (
    "Dear {name},\n\nI hope this email finds you well! I am writing to let you know that "
    "I will send the {thing} by Friday. Please do not hesitate to reach out if you have "
    "any questions.\n\nKind regards,\nAlex"
)
MY_EDIT = "Hi {name},\n\nI'll send the {thing} by Friday.\n\nThanks,\nAlex"


def draft(conn, body: str, to: str = "a@example.com") -> int:  # type: ignore[no-untyped-def]
    with conn:
        cursor = conn.execute(
            "INSERT INTO drafts (to_addr, subject, body, created_at) VALUES (?, 'Hi', ?, ?)",
            (to, body, NOW.isoformat()),
        )
    return int(cursor.lastrowid)


def edit_twice(conn) -> None:  # type: ignore[no-untyped-def]
    for name, thing in [("Priya", "deck"), ("Jordan", "SQL"), ("Sam", "photos")]:
        draft_id = draft(conn, APPY_DRAFT.format(name=name, thing=thing))
        assert style.record_edit(conn, draft_id, MY_EDIT.format(name=name, thing=thing), NOW)


def test_record_edit_rules(conn) -> None:
    draft_id = draft(conn, "Hello there")
    assert style.record_edit(conn, draft_id, "Hello there", NOW) is False
    assert style.record_edit(conn, draft_id, "Hi", NOW, subject="New") is True
    assert style.record_edit(conn, draft_id, "Hi!", NOW) is True
    row = conn.execute("SELECT body, subject FROM drafts WHERE id = ?", (draft_id,)).fetchone()
    assert (row["body"], row["subject"]) == ("Hi!", "New")
    originals = {r[0] for r in conn.execute("SELECT original_body FROM draft_edits")}
    assert originals == {"Hello there"}  # always Appy's wording, not the user's own last edit
    with pytest.raises(ValueError):
        style.record_edit(conn, draft_id, "   ", NOW)
    with pytest.raises(KeyError):
        style.record_edit(conn, 99, "x", NOW)
    conn.execute("UPDATE drafts SET status = 'sent' WHERE id = ?", (draft_id,))
    with pytest.raises(ValueError, match="already sent"):
        style.record_edit(conn, draft_id, "late", NOW)


def test_profile_learns_habits(conn) -> None:
    assert style.profile(conn).notes() == []
    edit_twice(conn)
    learned = style.profile(conn)
    assert learned.edits == 3
    assert learned.greeting == "Hi {name},"
    assert learned.signoff == "Thanks, Alex"
    assert learned.length_ratio is not None and learned.length_ratio < 0.5
    assert learned.contractions is True
    assert learned.exclamations is False
    assert "i hope this email finds you well" in learned.cut_phrases
    notes = learned.notes()
    assert 'open with "Hi {name},"' in notes
    assert any(n.startswith("keep it short") for n in notes)
    line = style.context_line(conn)
    assert line is not None and line.startswith("Writing style for drafts")


def test_one_example_is_not_a_habit(conn) -> None:
    draft_id = draft(conn, APPY_DRAFT.format(name="Lee", thing="notes"))
    style.record_edit(conn, draft_id, MY_EDIT.format(name="Lee", thing="notes"), NOW)
    learned = style.profile(conn)
    assert (learned.greeting, learned.signoff, learned.cut_phrases) == (None, None, [])


def test_sent_mail_counts_too(conn) -> None:
    for name in ("Ana", "Ben"):
        conn.execute(
            "UPDATE drafts SET status = 'sent' WHERE id = ?",
            (draft(conn, f"Hey {name}!\n\nSee you.\n\nCheers"),),
        )
    learned = style.profile(conn)
    assert (learned.greeting, learned.signoff) == ("Hey {name}!", "Cheers")


def test_tools_and_agent_context(conn, clock) -> None:
    box = full_toolbox(ToolContext(conn, clock, MemoryStore(conn, clock), "t"))
    draft_id = draft(conn, "Dear Sam, I am writing to say hello.")
    out = box.run("t", "email_draft_edit", {"draft_id": draft_id, "body": "Hey Sam, hello!"})
    assert json.loads(out.output) == {"draft_id": draft_id, "changed": True}
    assert box.run("t", "email_draft_edit", {"draft_id": 99, "body": "x"}).is_error
    assert json.loads(box.run("t", "writing_style", {}).output)["edits"] == 1

    edit_twice(conn)
    agent = Agent(conn, ScriptedModel([]), clock)
    block, _ = agent.context_block("hello")
    assert "Writing style for drafts" in block


def test_cli(tmp_path, capsys) -> None:
    db = str(tmp_path / "a.db")
    conn = connect(db)
    draft_id = draft(conn, "Dear Lee, hello")
    conn.close()
    body = tmp_path / "body.txt"
    body.write_text("Hi Lee, hello", encoding="utf-8")
    assert main(["--db", db, "edit-draft", str(draft_id), "--body-file", str(body)]) == 0
    assert "updated" in capsys.readouterr().out
    assert main(["--db", db, "style"]) == 0
    assert "Nothing learned yet (1 edited drafts)" in capsys.readouterr().out
    assert main(["--db", db, "edit-draft", "42", "--body-file", str(body)]) == 2
