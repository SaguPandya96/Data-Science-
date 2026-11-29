"""Tools for trips built from flight, hotel and other confirmation emails."""

from __future__ import annotations

from datetime import timedelta
from typing import Any

from appy import travel
from appy.tools.registry import Tool, ToolContext, ToolError
from appy.tools.untrusted import untrusted


def _scan(ctx: ToolContext, args: dict[str, Any]) -> dict[str, int]:
    days = max(1, min(int(args.get("days", 90)), 400))
    now = ctx.clock.now()
    return {"added": travel.scan(ctx.conn, now, since=now - timedelta(days=days))}


def _trips(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
    found = travel.trips(ctx.conn, ctx.clock.now(), include_past=bool(args.get("include_past")))
    # Titles and places come from the senders' emails.
    return untrusted("trips", [t.as_dict() for t in found])


def _to_calendar(ctx: ToolContext, args: dict[str, Any]) -> dict[str, int]:
    found = travel.trips(ctx.conn, ctx.clock.now())
    index = int(args.get("trip", 1))
    if not 1 <= index <= len(found):
        raise ToolError(f"there are {len(found)} upcoming trips; trip is 1 to {len(found)}")
    return {"added": travel.to_calendar(ctx.conn, found[index - 1])}


def travel_tools() -> list[Tool]:
    return [
        Tool(
            "travel_scan_mail",
            "Find flight, hotel, train, car and event confirmations in synced mail.",
            {"days": {"type": "integer", "minimum": 1, "maximum": 400}},
            (),
            "write",
            _scan,
        ),
        Tool(
            "trips",
            "Upcoming trips, each with a day-by-day plan and what to check (a night with no "
            "hotel, no flight home yet, calendar clashes, when to leave for the airport).",
            {"include_past": {"type": "boolean"}},
            (),
            "read",
            _trips,
        ),
        Tool(
            "trip_to_calendar",
            "Put an upcoming trip's flights and stays on Appy's own calendar (trip 1 is the "
            "soonest). Nothing is sent to anyone.",
            {"trip": {"type": "integer", "minimum": 1}},
            (),
            "write",
            _to_calendar,
        ),
    ]
