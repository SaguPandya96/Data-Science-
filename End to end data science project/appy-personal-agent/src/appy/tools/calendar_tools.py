"""Calendar tools beyond the basics: sync with Google, suggest times, and invite people."""

from __future__ import annotations

import re
import sqlite3
from datetime import timedelta
from pathlib import Path
from typing import Any

from appy import prefs
from appy.approvals import Action, register_action
from appy.clock import Clock
from appy.connectors import Services
from appy.connectors.calendar import CalendarEvent, sync, write_invite
from appy.scheduling import suggest_slots
from appy.settings import default_outbox
from appy.tools.registry import Tool, ToolContext, ToolError, parse_when, require_text

_EMAIL = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
MAX_GUESTS = 20


def _calendar_sync(ctx: ToolContext, args: dict[str, Any]) -> dict[str, int]:
    backend = ctx.services.calendar
    if backend is None:
        raise ToolError("no outside calendar is connected; Appy's own calendar is up to date")
    days = max(1, min(int(args.get("days", 14)), 60))
    now = ctx.clock.now()
    return sync(ctx.conn, backend, now - timedelta(days=1), now + timedelta(days=days))


def _suggest(ctx: ToolContext, args: dict[str, Any]) -> list[dict[str, Any]]:
    minutes = int(args["duration_minutes"])
    if not 5 <= minutes <= 480:
        raise ToolError("duration_minutes must be between 5 and 480")
    start_hour = int(args.get("earliest_hour", prefs.get_int(ctx.conn, "work_start_hour")))
    end_hour = int(args.get("latest_hour", prefs.get_int(ctx.conn, "work_end_hour")))
    try:
        slots = suggest_slots(
            ctx.conn,
            ctx.clock.now(),
            timedelta(minutes=minutes),
            days=max(1, min(int(args.get("days", 5)), 21)),
            work_start=start_hour,
            work_end=end_hour,
            buffer=timedelta(minutes=prefs.get_int(ctx.conn, "meeting_buffer_minutes")),
            include_weekends=bool(args.get("include_weekends", False)),
            count=max(1, min(int(args.get("count", 5)), 10)),
        )
    except ValueError as error:
        raise ToolError(str(error)) from None
    return [slot.as_dict() for slot in slots]


def _calendar_invite(ctx: ToolContext, args: dict[str, Any]) -> None:
    raise AssertionError("calendar_invite runs through appy.approvals")


# --- the approval -----------------------------------------------------------------------


def invite_from(payload: dict[str, Any]) -> CalendarEvent:
    title = require_text(payload.get("title"), "title", limit=200)
    start = parse_when(payload.get("start"), "start")
    end = parse_when(payload.get("end"), "end")
    if end <= start:
        raise ToolError("end must be after start")
    guests = payload.get("attendees") or []
    if not isinstance(guests, list) or not all(isinstance(g, str) for g in guests):
        raise ToolError("attendees must be a list of email addresses")
    bad = [g for g in guests if not _EMAIL.match(g)]
    if bad:
        raise ToolError(f"not email addresses: {', '.join(bad)}; ask the user for them")
    if len(guests) > MAX_GUESTS:
        raise ToolError(f"at most {MAX_GUESTS} guests per invite")
    return CalendarEvent(
        external_id="",
        title=title,
        start=start,
        end=end,
        location=payload.get("location"),
        notes=payload.get("notes"),
        attendees=tuple(sorted({g.lower() for g in guests})),
    )


def _describe(conn: sqlite3.Connection, payload: dict[str, Any]) -> str:
    event = invite_from(payload)
    who = ", ".join(event.attendees) if event.attendees else "no guests"
    when = f"{event.start:%a %b %d %H:%M}-{event.end:%H:%M}"
    return f"Put {event.title!r} on the calendar {when} and invite {who}"


def _execute(
    conn: sqlite3.Connection, payload: dict[str, Any], services: Services, clock: Clock
) -> str:
    try:
        event = invite_from(payload)
    except ToolError as error:
        raise ValueError(str(error)) from None
    values = (
        event.title,
        event.start.isoformat(),
        event.end.isoformat(),
        event.location,
        event.notes,
    )
    with conn:
        cursor = conn.execute(
            "INSERT INTO events (title, start, end, location, notes) VALUES (?, ?, ?, ?, ?)",
            values,
        )
        if services.calendar is not None:
            external = services.calendar.create_event(event, notify=bool(event.attendees))
            conn.execute(
                "INSERT INTO event_sources (event_id, provider, external_id) VALUES (?, ?, ?)",
                (cursor.lastrowid, services.calendar.name, external),
            )
            return f"Added to {services.calendar.name} calendar; invites sent by Google"
        folder = Path(getattr(services.mailer, "folder", default_outbox()))
        path = write_invite(folder, event, clock.now())
        return f"Added to Appy's calendar; invite file for the guests at {path}"


register_action(
    "calendar_invite",
    Action(
        _describe,
        _execute,
        target=lambda p: (p.get("title"), p.get("start"), tuple(sorted(p.get("attendees") or []))),
    ),
)


def calendar_tools() -> list[Tool]:
    iso = {"type": "string", "description": "ISO date-time, e.g. 2026-10-02T14:30"}
    return [
        Tool(
            "calendar_sync",
            "Copy the user's Google Calendar into Appy's calendar (next `days` days).",
            {"days": {"type": "integer", "minimum": 1, "maximum": 60}},
            (),
            "write",
            _calendar_sync,
        ),
        Tool(
            "calendar_suggest_slots",
            "Suggest good times for a meeting: free, inside working hours, with a buffer "
            "around other events, spread over the coming days. Each comes with a reason. "
            "Offer two or three of these instead of guessing a time.",
            {
                "duration_minutes": {"type": "integer"},
                "days": {"type": "integer", "minimum": 1, "maximum": 21},
                "earliest_hour": {"type": "integer", "minimum": 0, "maximum": 23},
                "latest_hour": {"type": "integer", "minimum": 1, "maximum": 24},
                "include_weekends": {"type": "boolean"},
                "count": {"type": "integer", "minimum": 1, "maximum": 10},
            },
            ("duration_minutes",),
            "read",
            _suggest,
        ),
        Tool(
            "calendar_invite",
            "Ask to put a meeting on the user's calendar and invite guests. This queues it "
            "for the user's approval; nobody is invited until they approve.",
            {
                "title": {"type": "string"},
                "start": iso,
                "end": iso,
                "attendees": {"type": "array", "items": {"type": "string"}},
                "location": {"type": "string"},
                "notes": {"type": "string"},
            },
            ("title", "start", "end"),
            "outward",
            _calendar_invite,
        ),
    ]
