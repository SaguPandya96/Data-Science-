"""The weekly review: what got done, what slipped, how each goal is going, and next week.

Like the daily brief it reads only the database, so it is free and can run from cron on a
Friday afternoon or Sunday evening (``appy week``). It ends with up to three suggested
priorities for next week, picked by plain rules: what is overdue, then what falls due,
then the goal that has gone quiet longest.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any

from appy import followups

WEEK = timedelta(days=7)
BUSY_DAY_HOURS = 5.0


@dataclass
class WeeklyReview:
    start: datetime
    end: datetime
    tasks_done: list[str] = field(default_factory=list)
    promises_kept: list[str] = field(default_factory=list)
    sent: list[str] = field(default_factory=list)
    milestones_done: list[str] = field(default_factory=list)
    checkins: int = 0
    slipped: list[str] = field(default_factory=list)
    waiting_on: list[str] = field(default_factory=list)
    goals: list[dict[str, Any]] = field(default_factory=list)
    next_week: list[dict[str, Any]] = field(default_factory=list)
    due_next_week: list[str] = field(default_factory=list)
    busy_days: list[str] = field(default_factory=list)
    focus: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        data = dict(self.__dict__)
        data["start"] = self.start.date().isoformat()
        data["end"] = self.end.date().isoformat()
        return data

    def render(self) -> str:
        lines = [f"Week of {self.start:%b %d} to {self.end:%b %d}"]
        done = self.tasks_done + self.promises_kept + self.milestones_done
        lines.append(
            f"\nDone: {len(self.tasks_done)} tasks, {len(self.promises_kept)} promises kept, "
            f"{len(self.sent)} messages and invites sent, {self.checkins} goal check-ins."
        )
        lines += [f"  + {item}" for item in done[:12]]
        if self.slipped:
            lines.append("\nSlipped:")
            lines += [f"  - {item}" for item in self.slipped]
        if self.waiting_on:
            lines.append("\nStill waiting on:")
            lines += [f"  ? {item}" for item in self.waiting_on]
        if self.goals:
            lines.append("\nGoals:")
            lines += [
                f"  {g['title']}: {g['milestones_done']}/{g['milestones']} milestones"
                + (f", quiet for {g['days_quiet']} days" if g["days_quiet"] >= 3 else "")
                for g in self.goals
            ]
        lines.append(f"\nNext week: {len(self.next_week)} events")
        if self.busy_days:
            lines.append(f"  Heavy days: {', '.join(self.busy_days)}")
        lines += [f"  Due: {item}" for item in self.due_next_week]
        if self.focus:
            lines.append("\nSuggested priorities:")
            lines += [f"  {i}. {item}" for i, item in enumerate(self.focus, 1)]
        return "\n".join(lines)


def _between(conn: sqlite3.Connection, sql: str, start: datetime, end: datetime) -> list[Any]:
    return list(conn.execute(sql, (start.isoformat(), end.isoformat())))


def build_review(conn: sqlite3.Connection, now: datetime) -> WeeklyReview:
    """The seven days up to ``now`` and the seven after it."""
    end = now
    start = end - WEEK
    ahead = end + WEEK
    review = WeeklyReview(start=start, end=end)

    review.tasks_done = [
        r["title"]
        for r in _between(
            conn,
            "SELECT title FROM tasks WHERE status = 'done' AND completed_at >= ?"
            " AND completed_at < ? ORDER BY completed_at",
            start,
            end,
        )
    ]
    review.promises_kept = [
        f"{r['person']}: {r['what']}"
        for r in _between(
            conn,
            "SELECT person, what FROM commitments WHERE direction = 'i_owe' AND status = 'done'"
            " AND resolved_at >= ? AND resolved_at < ? ORDER BY resolved_at",
            start,
            end,
        )
    ]
    review.sent = [
        r["summary"]
        for r in _between(
            conn,
            "SELECT summary FROM approvals WHERE status = 'executed' AND decided_at >= ?"
            " AND decided_at < ? ORDER BY decided_at",
            start,
            end,
        )
    ]
    review.checkins = conn.execute(
        "SELECT COUNT(*) FROM checkins WHERE created_at >= ? AND created_at < ?",
        (start.isoformat(), end.isoformat()),
    ).fetchone()[0]

    review.slipped = [
        f"{r['title']} (was due {r['due'][:10]})"
        for r in conn.execute(
            "SELECT title, due FROM tasks WHERE status = 'open' AND due IS NOT NULL AND due < ?"
            " ORDER BY due",
            (end.isoformat(),),
        )
    ]
    for c in followups.open_commitments(conn):
        if c.direction == "i_owe" and c.due is not None and c.due < end:
            review.slipped.append(f"{c.person}: {c.what} (was due {c.due:%a %b %d})")
        elif c.direction == "owed_to_me":
            review.waiting_on.append(f"{c.person}: {c.what}")

    today = end.date().isoformat()
    week_ahead = ahead.date().isoformat()
    for goal in conn.execute("SELECT * FROM goals WHERE status = 'active' ORDER BY id"):
        milestones = list(conn.execute("SELECT * FROM milestones WHERE goal_id = ?", (goal["id"],)))
        done_now = [m for m in milestones if m["done"]]
        last = conn.execute(
            "SELECT MAX(created_at) FROM checkins WHERE goal_id = ?", (goal["id"],)
        ).fetchone()[0]
        quiet = (end - datetime.fromisoformat(last or goal["created_at"])).days
        review.goals.append(
            {
                "id": goal["id"],
                "title": goal["title"],
                "milestones": len(milestones),
                "milestones_done": len(done_now),
                "days_quiet": quiet,
            }
        )
        for m in milestones:
            if not m["done"] and m["due"] and today <= m["due"] <= week_ahead:
                review.due_next_week.append(f"{goal['title']}: {m['title']} ({m['due']})")
    # A milestone has no done date, so "done this week" means done and due inside it.
    review.milestones_done = [
        r["title"]
        for r in conn.execute(
            "SELECT title FROM milestones WHERE done = 1 AND due >= ? AND due <= ?",
            (start.date().isoformat(), today),
        )
    ]

    review.next_week = [
        dict(r)
        for r in _between(
            conn, "SELECT * FROM events WHERE start >= ? AND start < ? ORDER BY start", end, ahead
        )
    ]
    hours: dict[str, float] = {}
    for event in review.next_week:
        length = datetime.fromisoformat(event["end"]) - datetime.fromisoformat(event["start"])
        day = datetime.fromisoformat(event["start"]).strftime("%a %b %d")
        hours[day] = hours.get(day, 0.0) + length.total_seconds() / 3600
    review.busy_days = [day for day, h in hours.items() if h >= BUSY_DAY_HOURS]
    review.due_next_week += [
        f"{r['title']} ({r['due'][:10]})"
        for r in _between(
            conn,
            "SELECT title, due FROM tasks WHERE status = 'open' AND due >= ? AND due < ?"
            " ORDER BY due",
            end,
            ahead,
        )
    ]
    review.due_next_week += [
        f"{c.person}: {c.what} ({c.due:%a})"
        for c in followups.open_commitments(conn, "i_owe")
        if c.due is not None and end <= c.due < ahead
    ]

    review.focus = (review.slipped + review.due_next_week)[:3]
    quiet_goals = sorted(
        (g for g in review.goals if g["days_quiet"] >= 7), key=lambda g: -g["days_quiet"]
    )
    if len(review.focus) < 3 and quiet_goals:
        review.focus.append(f"Check in on {quiet_goals[0]['title']}")
    return review
