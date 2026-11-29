"""Calendars: read a Google Calendar into Appy's own, and send invites the user approved.

Appy's ``events`` table stays the calendar every tool reads, so conflict checks and free
time work the same with or without Google. ``sync`` copies a window of Google events into
it (and removes ones deleted in Google); ``event_sources`` remembers which local event is
which Google event. Times are stored as local wall-clock time, like the rest of Appy.

Creating an event with guests reaches other people, so it only ever happens through the
``calendar_invite`` approval (``appy.approvals``). Without Google, an approved invite is
written to the outbox as an .ics file you can send yourself.
"""

from __future__ import annotations

import sqlite3
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import quote

from appy.connectors.google import GoogleAuth
from appy.connectors.http import HttpClient, get_json, send_json, with_query

CALENDAR = "https://www.googleapis.com/calendar/v3/calendars"


@dataclass(frozen=True)
class CalendarEvent:
    external_id: str
    title: str
    start: datetime
    end: datetime
    location: str | None = None
    notes: str | None = None
    attendees: tuple[str, ...] = field(default=())


class CalendarBackend(Protocol):
    name: str

    def list_events(self, start: datetime, end: datetime) -> list[CalendarEvent]: ...

    def create_event(self, event: CalendarEvent, *, notify: bool) -> str: ...


class FakeCalendar:
    name = "fake"

    def __init__(self, events: Sequence[CalendarEvent] = ()) -> None:
        self.events = list(events)
        self.created: list[tuple[CalendarEvent, bool]] = []

    def list_events(self, start: datetime, end: datetime) -> list[CalendarEvent]:
        return [e for e in self.events if e.start < end and e.end > start]

    def create_event(self, event: CalendarEvent, *, notify: bool) -> str:
        self.created.append((event, notify))
        external = f"fake-event-{len(self.created)}"
        self.events.append(CalendarEvent(external, event.title, event.start, event.end))
        return external


class GoogleCalendar:
    name = "google"

    def __init__(self, auth: GoogleAuth, http: HttpClient, calendar_id: str = "primary") -> None:
        self.auth = auth
        self.http = http
        self.url = f"{CALENDAR}/{quote(calendar_id, safe='')}/events"

    def list_events(self, start: datetime, end: datetime) -> list[CalendarEvent]:
        events: list[CalendarEvent] = []
        page: str | None = None
        while True:
            reply = get_json(
                self.http,
                self.url,
                {
                    "timeMin": _rfc3339(start),
                    "timeMax": _rfc3339(end),
                    "singleEvents": "true",
                    "orderBy": "startTime",
                    "maxResults": 250,
                    "pageToken": page,
                },
                self.auth.token(),
            )
            events += [
                parse_google_event(item)
                for item in reply.get("items", [])
                if item.get("status") != "cancelled"
            ]
            page = reply.get("nextPageToken")
            if not page:
                return events

    def create_event(self, event: CalendarEvent, *, notify: bool) -> str:
        body: dict[str, Any] = {
            "summary": event.title,
            "start": {"dateTime": _rfc3339(event.start)},
            "end": {"dateTime": _rfc3339(event.end)},
        }
        if event.location:
            body["location"] = event.location
        if event.notes:
            body["description"] = event.notes
        if event.attendees:
            body["attendees"] = [{"email": a} for a in event.attendees]
        url = with_query(self.url, {"sendUpdates": "all" if notify else "none"})
        reply = send_json(self.http, "POST", url, body, self.auth.token())
        return str(reply["id"])


def parse_google_event(item: dict[str, Any]) -> CalendarEvent:
    start, end = item.get("start", {}), item.get("end", {})
    if "dateTime" in start:
        begins, ends = _local(start["dateTime"]), _local(end["dateTime"])
    else:  # an all-day event: midnight to midnight, end date exclusive
        begins = datetime.fromisoformat(start["date"])
        ends = datetime.fromisoformat(end.get("date", start["date"]))
        if ends <= begins:
            ends = begins + timedelta(days=1)
    return CalendarEvent(
        external_id=str(item["id"]),
        title=str(item.get("summary") or "(no title)"),
        start=begins,
        end=ends,
        location=item.get("location"),
        notes=item.get("description"),
        attendees=tuple(a["email"] for a in item.get("attendees", []) if "email" in a),
    )


def _local(value: str) -> datetime:
    """A Google date-time, as naive local wall-clock time."""
    moment = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return moment.astimezone().replace(tzinfo=None) if moment.tzinfo else moment


def _rfc3339(moment: datetime) -> str:
    aware = moment if moment.tzinfo else moment.astimezone()
    return aware.isoformat(timespec="seconds")


def sync(
    conn: sqlite3.Connection, backend: CalendarBackend, start: datetime, end: datetime
) -> dict[str, int]:
    """Make Appy's calendar match the backend between ``start`` and ``end``."""
    remote = backend.list_events(start, end)
    known = {
        row["external_id"]: row["event_id"]
        for row in conn.execute(
            "SELECT s.external_id, s.event_id FROM event_sources s JOIN events e"
            " ON e.id = s.event_id WHERE s.provider = ? AND e.start < ? AND e.end > ?",
            (backend.name, end.isoformat(), start.isoformat()),
        )
    }
    counts = {"added": 0, "updated": 0, "removed": 0}
    with conn:
        for event in remote:
            values = (
                event.title,
                event.start.isoformat(),
                event.end.isoformat(),
                event.location,
                event.notes,
            )
            existing = conn.execute(
                "SELECT event_id FROM event_sources WHERE provider = ? AND external_id = ?",
                (backend.name, event.external_id),
            ).fetchone()
            if existing:
                conn.execute(
                    "UPDATE events SET title = ?, start = ?, end = ?, location = ?, notes = ?"
                    " WHERE id = ?",
                    (*values, existing["event_id"]),
                )
                counts["updated"] += 1
            else:
                cursor = conn.execute(
                    "INSERT INTO events (title, start, end, location, notes)"
                    " VALUES (?, ?, ?, ?, ?)",
                    values,
                )
                conn.execute(
                    "INSERT INTO event_sources (event_id, provider, external_id) VALUES (?, ?, ?)",
                    (cursor.lastrowid, backend.name, event.external_id),
                )
                counts["added"] += 1
        seen = {e.external_id for e in remote}
        for external_id, event_id in known.items():
            if external_id not in seen:
                conn.execute("DELETE FROM event_sources WHERE event_id = ?", (event_id,))
                conn.execute("DELETE FROM events WHERE id = ?", (event_id,))
                counts["removed"] += 1
    return counts


# --- invites as .ics files ---------------------------------------------------------------


def _ics_text(value: str) -> str:
    return value.replace("\\", "\\\\").replace(";", r"\;").replace(",", "\\,").replace("\n", "\\n")


def _ics_time(moment: datetime) -> str:
    return moment.strftime("%Y%m%dT%H%M%S")


def invite_ics(event: CalendarEvent, organizer: str | None, now: datetime) -> str:
    """An iCalendar invite (METHOD:REQUEST) that any mail or calendar app can open."""
    lines = [
        "BEGIN:VCALENDAR",
        "VERSION:2.0",
        "PRODID:-//Appy//Personal agent//EN",
        "METHOD:REQUEST",
        "BEGIN:VEVENT",
        f"UID:{uuid.uuid4()}@appy",
        f"DTSTAMP:{_ics_time(now)}",
        f"DTSTART:{_ics_time(event.start)}",
        f"DTEND:{_ics_time(event.end)}",
        f"SUMMARY:{_ics_text(event.title)}",
    ]
    if event.location:
        lines.append(f"LOCATION:{_ics_text(event.location)}")
    if event.notes:
        lines.append(f"DESCRIPTION:{_ics_text(event.notes)}")
    if organizer:
        lines.append(f"ORGANIZER:mailto:{organizer}")
    lines += [f"ATTENDEE;RSVP=TRUE;ROLE=REQ-PARTICIPANT:mailto:{a}" for a in event.attendees]
    lines += ["END:VEVENT", "END:VCALENDAR"]
    return "\r\n".join(lines) + "\r\n"


def write_invite(folder: Path, event: CalendarEvent, now: datetime) -> Path:
    folder = folder.expanduser()
    folder.mkdir(parents=True, exist_ok=True)
    stamp = event.start.strftime("%Y%m%d-%H%M")
    path = folder / f"invite-{stamp}-{uuid.uuid4().hex[:6]}.ics"
    path.write_text(invite_ics(event, None, now))
    return path
