from __future__ import annotations

import json
from datetime import datetime, timedelta

from appy import followups
from appy.cli import main
from appy.memory.store import MemoryStore
from appy.tools.registry import ToolContext
from appy.weekly import build_review
from fakes import full_toolbox

NOW = datetime(2026, 10, 1, 9, 0)


def iso(delta: timedelta) -> str:
    return (NOW + delta).isoformat(timespec="minutes")


def test_review_covers_the_week(conn, clock) -> None:
    day = timedelta(days=1)
    with conn:
        conn.execute(
            "INSERT INTO tasks (title, status, created_at, completed_at) VALUES"
            " ('Ship report', 'done', ?, ?), ('Old win', 'done', ?, ?)",
            (iso(-3 * day), iso(-2 * day), iso(-30 * day), iso(-20 * day)),
        )
        conn.execute(
            "INSERT INTO tasks (title, due, created_at) VALUES ('File taxes', ?, ?),"
            " ('Call bank', ?, ?)",
            (iso(-day), iso(-9 * day), iso(2 * day), iso(-day)),
        )
        conn.execute(
            "INSERT INTO goals (title, created_at) VALUES ('Run a half', ?), ('Learn Go', ?)",
            (iso(-20 * day), iso(-1 * day)),
        )
        conn.execute(
            "INSERT INTO milestones (goal_id, title, due, done) VALUES (1, '5K', ?, 1),"
            " (1, '10K', ?, 0)",
            (iso(-2 * day)[:10], iso(3 * day)[:10]),
        )
        conn.execute(
            "INSERT INTO checkins (goal_id, note, created_at) VALUES (2, 'started', ?)",
            (iso(-day),),
        )
        conn.execute(
            "INSERT INTO approvals (action, summary, payload, status, created_at, decided_at)"
            " VALUES ('email_send', 'Send email to sam', '{}', 'executed', ?, ?)",
            (iso(-2 * day), iso(-2 * day)),
        )
        for hour in (9, 11, 13, 15):
            conn.execute(
                "INSERT INTO events (title, start, end) VALUES ('Workshop', ?, ?)",
                (
                    (NOW + 2 * day).replace(hour=hour).isoformat(),
                    (NOW + 2 * day).replace(hour=hour + 2).isoformat(),
                ),
            )
    kept = followups.add(conn, "i_owe", "Priya", "deck", NOW - 3 * day)
    assert kept is not None
    followups.resolve(conn, kept, NOW - day)
    followups.add(conn, "i_owe", "Jordan", "SQL", NOW - 3 * day, due=NOW - day)
    followups.add(conn, "i_owe", "Lee", "notes", NOW, due=NOW + 4 * day)
    followups.add(conn, "owed_to_me", "Dana", "plumber date", NOW - 4 * day)

    review = build_review(conn, NOW)
    assert review.tasks_done == ["Ship report"]
    assert review.promises_kept == ["Priya: deck"]
    assert review.sent == ["Send email to sam"]
    assert review.milestones_done == ["5K"]
    assert review.checkins == 1
    assert review.slipped == ["File taxes (was due 2026-09-30)", "Jordan: SQL (was due Wed Sep 30)"]
    assert review.waiting_on == ["Dana: plumber date"]
    assert [(g["title"], g["milestones_done"], g["milestones"]) for g in review.goals] == [
        ("Run a half", 1, 2),
        ("Learn Go", 0, 0),
    ]
    assert review.busy_days == ["Sat Oct 03"]
    assert review.due_next_week == [
        "Run a half: 10K (2026-10-04)",
        "Call bank (2026-10-03)",
        "Lee: notes (Mon)",
    ]
    assert review.focus == [
        "File taxes (was due 2026-09-30)",
        "Jordan: SQL (was due Wed Sep 30)",
        "Run a half: 10K (2026-10-04)",
    ]
    text = review.render()
    assert "Done: 1 tasks, 1 promises kept, 1 messages and invites sent" in text
    assert "Heavy days: Sat Oct 03" in text
    assert "Run a half: 1/2 milestones, quiet for 20 days" in text


def test_an_empty_week_suggests_a_quiet_goal(conn, clock) -> None:
    with conn:
        conn.execute(
            "INSERT INTO goals (title, created_at) VALUES ('Read more', ?)",
            (iso(-timedelta(days=12)),),
        )
    review = build_review(conn, NOW)
    assert review.focus == ["Check in on Read more"]
    assert "Next week: 0 events" in review.render()


def test_tool_and_cli(conn, clock, tmp_path, capsys) -> None:
    box = full_toolbox(ToolContext(conn, clock, MemoryStore(conn, clock), "t"))
    out = json.loads(box.run("t", "weekly_review", {}).output)
    assert out["untrusted_content"] is True
    assert out["review"]["start"] == "2026-09-24"
    assert main(["--db", str(tmp_path / "a.db"), "week"]) == 0
    assert "Week of" in capsys.readouterr().out
