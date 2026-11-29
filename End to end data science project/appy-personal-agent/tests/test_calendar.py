from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

import pytest

from appy import approvals, prefs
from appy.connectors import load_services
from appy.connectors.calendar import (
    CalendarEvent,
    FakeCalendar,
    GoogleCalendar,
    invite_ics,
    parse_google_event,
    sync,
)
from appy.connectors.google import GoogleAuth
from appy.memory.store import MemoryStore
from appy.scheduling import suggest_slots
from appy.tools.registry import ToolContext
from fakes import FakeHttp, clear_connector_settings, full_toolbox, services_with, token_route

EVENTS = "https://www.googleapis.com/calendar/v3/calendars/primary/events"
MONDAY = datetime(2026, 10, 5, 8, 0)  # conftest's clock says Thursday Oct 1; tests set their own


@pytest.fixture(autouse=True)
def _no_connectors(monkeypatch):  # type: ignore[no-untyped-def]
    clear_connector_settings(monkeypatch)


def add_event(conn, title, start, end):  # type: ignore[no-untyped-def]
    with conn:
        conn.execute(
            "INSERT INTO events (title, start, end) VALUES (?, ?, ?)",
            (title, start.isoformat(), end.isoformat()),
        )


def at(day: int, hour: int, minute: int = 0) -> datetime:
    return MONDAY.replace(hour=0) + timedelta(days=day, hours=hour, minutes=minute)


# --- suggesting times -------------------------------------------------------------------


def test_suggestions_avoid_busy_time_with_a_buffer_and_stay_inside_work_hours(conn):
    add_event(conn, "Standup", at(0, 10), at(0, 10, 30))
    slots = suggest_slots(conn, MONDAY, timedelta(minutes=30), days=0, count=10)
    assert slots, "Monday has free time"
    for slot in slots:
        assert slot.start.hour >= 9 and slot.end <= at(0, 17)
        # 15 minutes clear of the standup on both sides
        assert slot.end <= at(0, 9, 45) or slot.start >= at(0, 10, 45)


def test_suggestions_prefer_focused_hours_lighter_days_and_spread_out(conn):
    for hour in (9, 11, 13, 15):
        add_event(conn, "Busy", at(0, hour), at(0, hour, 30))
    slots = suggest_slots(conn, MONDAY, timedelta(minutes=30), days=4, count=4)
    assert len(slots) == 4
    assert len({s.start.date() for s in slots}) >= 2  # at most two per day
    assert all(not (12 <= s.start.hour < 13) for s in slots)  # nothing over lunch
    assert any("free day" in s.reason for s in slots)
    assert slots == sorted(slots, key=lambda s: s.start)


def test_suggestions_skip_weekends_and_the_next_half_hour(conn):
    friday_afternoon = datetime(2026, 10, 9, 16, 40)
    slots = suggest_slots(conn, friday_afternoon, timedelta(minutes=60), days=2)
    assert slots == []  # Friday is over and the weekend is off
    weekend = suggest_slots(
        conn, friday_afternoon, timedelta(minutes=60), days=2, include_weekends=True
    )
    assert weekend and all(s.start.weekday() == 5 or s.start.weekday() == 6 for s in weekend)


def test_bad_durations_and_hours_are_refused(conn):
    with pytest.raises(ValueError):
        suggest_slots(conn, MONDAY, timedelta(hours=9))
    with pytest.raises(ValueError):
        suggest_slots(conn, MONDAY, timedelta(minutes=30), work_start=18, work_end=9)


def test_the_tool_uses_the_users_working_hours(conn, clock):
    clock.set(MONDAY)
    prefs.set_value(conn, "work_start_hour", "13")
    box = full_toolbox(ToolContext(conn, clock, MemoryStore(conn, clock), "t"))
    slots = json.loads(box.run("t", "calendar_suggest_slots", {"duration_minutes": 45}).output)
    assert slots and all(datetime.fromisoformat(s["start"]).hour >= 13 for s in slots)
    with pytest.raises(KeyError):
        prefs.set_value(conn, "favourite_colour", "blue")


# --- Google Calendar --------------------------------------------------------------------


def google_item(event_id: str, title: str, start: str, end: str) -> dict:
    return {
        "id": event_id,
        "summary": title,
        "start": {"dateTime": start},
        "end": {"dateTime": end},
    }


def test_google_events_are_read_as_local_time_and_all_day_events_span_the_day():
    timed = parse_google_event(
        google_item("a", "Call", "2026-10-05T14:00:00Z", "2026-10-05T15:00:00Z")
    )
    expected = datetime(2026, 10, 5, 14, 0, tzinfo=UTC).astimezone().replace(tzinfo=None)
    assert timed.start == expected
    all_day = parse_google_event(
        {"id": "b", "start": {"date": "2026-10-06"}, "end": {"date": "2026-10-07"}}
    )
    assert all_day.title == "(no title)"
    assert (all_day.start, all_day.end) == (datetime(2026, 10, 6), datetime(2026, 10, 7))


def test_google_calendar_lists_pages_and_skips_cancelled_events():
    def events(method, url, headers, body):  # type: ignore[no-untyped-def]
        from appy.connectors.http import Response

        if "pageToken=next" in url:
            items = [google_item("2", "Second", "2026-10-05T10:00:00", "2026-10-05T11:00:00")]
            return Response(200, json.dumps({"items": items}).encode())
        items = [
            google_item("1", "First", "2026-10-05T09:00:00", "2026-10-05T09:30:00"),
            {"id": "x", "status": "cancelled"},
        ]
        return Response(200, json.dumps({"items": items, "nextPageToken": "next"}).encode())

    http = FakeHttp(token_route() | {("GET", EVENTS): events})
    calendar = GoogleCalendar(GoogleAuth("i", "s", "r", http), http)
    found = calendar.list_events(at(0, 0), at(1, 0))
    assert [e.title for e in found] == ["First", "Second"]
    assert "singleEvents=true" in http.calls[1][1]


def test_google_invites_notify_guests_only_when_there_are_guests():
    http = FakeHttp(token_route() | {("POST", EVENTS): {"id": "g1"}})
    calendar = GoogleCalendar(GoogleAuth("i", "s", "r", http), http)
    event = CalendarEvent("", "Sync", at(0, 14), at(0, 15), attendees=("jo@example.com",))
    assert calendar.create_event(event, notify=True) == "g1"
    assert "sendUpdates=all" in http.calls[-1][1]
    (body,) = http.json_bodies("POST", EVENTS)
    assert body["attendees"] == [{"email": "jo@example.com"}] and body["summary"] == "Sync"


def test_sync_adds_updates_and_removes_to_match_the_outside_calendar(conn):
    remote = FakeCalendar(
        [
            CalendarEvent("a", "Planning", at(0, 9), at(0, 10)),
            CalendarEvent("b", "Review", at(1, 9), at(1, 10)),
        ]
    )
    assert sync(conn, remote, at(0, 0), at(3, 0)) == {"added": 2, "updated": 0, "removed": 0}
    remote.events = [CalendarEvent("a", "Planning (moved)", at(0, 11), at(0, 12))]
    assert sync(conn, remote, at(0, 0), at(3, 0)) == {"added": 0, "updated": 1, "removed": 1}
    rows = conn.execute("SELECT title, start FROM events").fetchall()
    assert [tuple(r) for r in rows] == [("Planning (moved)", at(0, 11).isoformat())]


# --- invites through the approval queue --------------------------------------------------


def invite(conn, clock, services):  # type: ignore[no-untyped-def]
    box = full_toolbox(ToolContext(conn, clock, MemoryStore(conn, clock), "t", services=services))
    return box.run(
        "t",
        "calendar_invite",
        {
            "title": "Roadmap, Q4",
            "start": at(1, 14).isoformat(),
            "end": at(1, 15).isoformat(),
            "attendees": ["Jo@Example.com", "sam@example.org"],
        },
    )


def test_an_invite_waits_for_approval_and_then_goes_through_google(conn, clock):
    google = FakeCalendar()
    services = services_with(calendar=google)
    queued = invite(conn, clock, services)
    assert queued.approval_id and google.created == []
    summary = approvals.get(conn, queued.approval_id).summary
    assert "jo@example.com, sam@example.org" in summary and "Tue Oct 06 14:00-15:00" in summary
    assert invite(conn, clock, services).is_error  # the same invite is queued once
    approvals.approve(conn, queued.approval_id, clock, services=services)
    ((event, notify),) = google.created
    assert notify and event.attendees == ("jo@example.com", "sam@example.org")
    assert conn.execute("SELECT COUNT(*) FROM event_sources").fetchone()[0] == 1


def test_without_google_an_approved_invite_becomes_an_ics_file(conn, clock, tmp_path):
    queued = invite(conn, clock, services_with())
    done = approvals.approve(conn, queued.approval_id, clock, tmp_path)
    (ics,) = tmp_path.glob("invite-*.ics")
    text = ics.read_text()
    assert "METHOD:REQUEST" in text and "SUMMARY:Roadmap\\, Q4" in text
    assert "ATTENDEE;RSVP=TRUE;ROLE=REQ-PARTICIPANT:mailto:jo@example.com" in text
    assert str(ics) in (done.result or "")
    assert conn.execute("SELECT title FROM events").fetchone()[0] == "Roadmap, Q4"


def test_invites_with_bad_addresses_or_times_are_refused(conn, clock):
    box = full_toolbox(ToolContext(conn, clock, MemoryStore(conn, clock), "t"))
    bad = box.run(
        "t",
        "calendar_invite",
        {"title": "x", "start": at(0, 10).isoformat(), "end": at(0, 9).isoformat()},
    )
    assert bad.is_error and "after start" in bad.output
    bad = box.run(
        "t",
        "calendar_invite",
        {
            "title": "x",
            "start": at(0, 10).isoformat(),
            "end": at(0, 11).isoformat(),
            "attendees": ["not-an-address"],
        },
    )
    assert bad.is_error and "not email addresses" in bad.output


def test_ics_escapes_text():
    event = CalendarEvent("", "A; B, C", at(0, 9), at(0, 10), notes="line one\nline two")
    text = invite_ics(event, "me@example.com", at(0, 8))
    assert "SUMMARY:A\\; B\\, C" in text and "DESCRIPTION:line one\\nline two" in text


def test_google_calendar_is_its_own_switch(monkeypatch):
    for name, value in {
        "GOOGLE_CLIENT_ID": "id",
        "GOOGLE_CLIENT_SECRET": "secret",
        "GOOGLE_REFRESH_TOKEN": "refresh",
    }.items():
        monkeypatch.setenv(f"APPY_{name}", value)
    assert load_services(http_factory=FakeHttp).calendar is None
    monkeypatch.setenv("APPY_GOOGLE_CALENDAR", "1")
    assert load_services(http_factory=FakeHttp).calendar is not None


def test_cli_suggests_slots_and_changes_preferences(tmp_path, capsys):
    from appy.cli import main

    db = str(tmp_path / "a.db")
    assert main(["--db", db, "set", "work_end_hour", "18"]) == 0
    assert main(["--db", db, "set"]) == 0
    assert "work_end_hour = 18" in capsys.readouterr().out
    assert main(["--db", db, "slots", "30", "--days", "7"]) == 0
    assert capsys.readouterr().out.strip()
    assert main(["--db", db, "calendar-sync"]) == 1
