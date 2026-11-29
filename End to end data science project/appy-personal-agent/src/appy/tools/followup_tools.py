"""Tools for what the user owes people, what they are waiting on, and reminders."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

from appy import followups, prefs
from appy.dates import parse_due
from appy.tools.registry import Tool, ToolContext, ToolError, parse_when, require_text
from appy.tools.untrusted import untrusted

DIRECTIONS = ("i_owe", "owed_to_me")


def my_addresses(ctx: ToolContext) -> list[str]:
    """The user's own addresses, from the my_email preference (comma-separated)."""
    raw = prefs.get(ctx.conn, "my_email")
    return [a.strip() for a in raw.split(",") if a.strip()]


def _when(value: Any, field: str, ctx: ToolContext) -> datetime | None:
    """An ISO time, or plain words like "friday" or "by 3pm tomorrow"."""
    if value in (None, ""):
        return None
    text = str(value)
    try:
        return parse_when(text, field)
    except ToolError:
        # A field holds only the time, so "friday" means "by friday".
        due = parse_due(text, ctx.clock.now()) or parse_due(f"by {text}", ctx.clock.now())
        if due is None:
            raise ToolError(f"{field}: give an ISO time or words like 'friday 3pm'") from None
        return due


def _add(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
    direction = args["direction"]
    if direction not in DIRECTIONS:
        raise ToolError("direction must be i_owe (the user owes it) or owed_to_me")
    person = require_text(args.get("person"), "person", limit=120)
    what = require_text(args.get("what"), "what", limit=500)
    due = _when(args.get("due"), "due", ctx)
    new_id = followups.add(ctx.conn, direction, person, what, ctx.clock.now(), due=due)
    if new_id is None:
        return {"status": "already tracked"}
    return {"id": new_id, "due": due.isoformat(timespec="minutes") if due else None}


def _list(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
    direction = args.get("direction")
    if direction is not None and direction not in DIRECTIONS:
        raise ToolError("direction must be i_owe or owed_to_me")
    # Commitments found in mail quote the sender's own sentence.
    items = [c.as_dict() for c in followups.open_commitments(ctx.conn, direction)]
    return untrusted("commitments", items)


def _done(ctx: ToolContext, args: dict[str, Any]) -> dict[str, str]:
    status = "dropped" if args.get("dropped") else "done"
    try:
        followups.resolve(ctx.conn, int(args["id"]), ctx.clock.now(), status)
    except KeyError as error:
        raise ToolError(str(error.args[0])) from None
    return {"status": status}


def _remind(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
    text = require_text(args.get("text"), "text", limit=300)
    when = _when(args.get("at"), "at", ctx)
    if when is None:
        raise ToolError("at is required")
    if when < ctx.clock.now() - timedelta(minutes=1):
        raise ToolError("that time has already passed; ask the user when they meant")
    return {
        "id": followups.add_reminder(ctx.conn, text, when, ctx.clock.now()),
        "at": when.isoformat(timespec="minutes"),
    }


def _reminder_done(ctx: ToolContext, args: dict[str, Any]) -> dict[str, str]:
    try:
        followups.finish_reminder(ctx.conn, int(args["id"]), ctx.clock.now())
    except KeyError as error:
        raise ToolError(str(error.args[0])) from None
    return {"status": "done"}


def _nudges(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
    items = [
        {
            "kind": n.kind,
            "text": n.text,
            "due": n.due.isoformat(timespec="minutes") if n.due else None,
            "commitment_id": n.commitment_id,
            "reminder_id": n.reminder_id,
        }
        for n in followups.nudges(ctx.conn, ctx.clock.now())
    ]
    return untrusted("nudges", items)


def _scan(ctx: ToolContext, args: dict[str, Any]) -> dict[str, int]:
    days = max(1, min(int(args.get("days", 14)), 90))
    now = ctx.clock.now()
    added = followups.scan_mail(ctx.conn, my_addresses(ctx), now, since=now - timedelta(days=days))
    return {"added": added, "open": len(followups.open_commitments(ctx.conn))}


def _weekly_review(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
    from appy.weekly import build_review

    # Commitments in the review can quote other people's mail.
    return untrusted("review", build_review(ctx.conn, ctx.clock.now()).as_dict())


def followup_tools() -> list[Tool]:
    when = {"type": "string", "description": "ISO time, or words like 'friday 3pm'"}
    return [
        Tool(
            "commitment_add",
            "Track something the user promised someone (i_owe) or is waiting on from "
            "someone (owed_to_me).",
            {
                "direction": {"type": "string", "enum": list(DIRECTIONS)},
                "person": {"type": "string"},
                "what": {"type": "string"},
                "due": when,
            },
            ("direction", "person", "what"),
            "write",
            _add,
        ),
        Tool(
            "commitment_list",
            "Open commitments, soonest due first: what the user owes and what they wait on.",
            {"direction": {"type": "string", "enum": list(DIRECTIONS)}},
            (),
            "read",
            _list,
        ),
        Tool(
            "commitment_done",
            "Close a commitment once it is done, or with dropped=true if it no longer matters.",
            {"id": {"type": "integer"}, "dropped": {"type": "boolean"}},
            ("id",),
            "write",
            _done,
        ),
        Tool(
            "reminder_add",
            "Remind the user of something at a time. It shows up in their brief and nudges.",
            {"text": {"type": "string"}, "at": when},
            ("text", "at"),
            "write",
            _remind,
        ),
        Tool(
            "reminder_done",
            "Mark a reminder done.",
            {"id": {"type": "integer"}},
            ("id",),
            "write",
            _reminder_done,
        ),
        Tool(
            "nudges",
            "What needs a nudge now: overdue promises, due reminders, things due within a "
            "day, and people who have not answered for three days (offer a follow-up draft).",
            {},
            (),
            "read",
            _nudges,
        ),
        Tool(
            "weekly_review",
            "The past seven days and the next seven: what got done, what slipped, who the "
            "user is waiting on, goal progress, next week's load and deadlines, and up to "
            "three suggested priorities.",
            {},
            (),
            "read",
            _weekly_review,
        ),
        Tool(
            "commitments_scan_mail",
            "Find promises and asks in synced mail from the last `days` days and track them. "
            "Replies in the same thread close them.",
            {"days": {"type": "integer", "minimum": 1, "maximum": 90}},
            (),
            "write",
            _scan,
        ),
    ]
