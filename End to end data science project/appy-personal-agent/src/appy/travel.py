"""Trips from confirmation emails: flights, hotels, trains, rental cars and events.

``extract`` reads one message. Airlines, hotels and booking sites embed schema.org
reservations (``FlightReservation``, ``LodgingReservation`` ...) in their emails, and
that is read first; for flights and hotels without it there is a cautious text fallback
(a flight number, a route like "JFK to ORD", and dates). Bookings close together in time
group into trips, and each trip gets a day-by-day plan with the gaps worth checking: a
night with no hotel, a missing flight home, and clashes with the user's calendar.

Times are kept as the local time printed on the booking (the airport's own time), which
is how people read an itinerary.
"""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from typing import Any

from appy.connectors.mail import MailMessage, cached
from appy.dates import MONTHS
from appy.structured import json_ld, text, types

TRIP_GAP = timedelta(days=2)
KINDS = ("flight", "hotel", "train", "car", "event")
_RESERVATION_KIND = {
    "FlightReservation": "flight",
    "LodgingReservation": "hotel",
    "TrainReservation": "train",
    "BusReservation": "train",
    "RentalCarReservation": "car",
    "EventReservation": "event",
    "FoodEstablishmentReservation": "event",
}


@dataclass(frozen=True)
class Booking:
    kind: str
    title: str
    start: datetime
    end: datetime | None = None
    origin: str = ""
    destination: str = ""
    place: str = ""
    confirmation: str = ""
    provider: str = ""
    message_id: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "title": self.title,
            "start": self.start.isoformat(timespec="minutes"),
            "end": self.end.isoformat(timespec="minutes") if self.end else None,
            "origin": self.origin,
            "destination": self.destination,
            "place": self.place,
            "confirmation": self.confirmation,
            "provider": self.provider,
        }


@dataclass
class Trip:
    destination: str
    start: datetime
    end: datetime
    bookings: list[Booking]
    days: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "destination": self.destination,
            "start": self.start.isoformat(timespec="minutes"),
            "end": self.end.isoformat(timespec="minutes"),
            "bookings": [b.as_dict() for b in self.bookings],
            "days": self.days,
            "warnings": self.warnings,
        }


# --- reading one message -----------------------------------------------------------------


def _when(value: Any) -> datetime | None:
    if not value:
        return None
    raw = str(value).strip()
    try:
        parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        try:
            parsed = datetime.combine(date.fromisoformat(raw[:10]), time(0, 0))
        except ValueError:
            return None
    # The time on the booking is local to the place, so keep the wall-clock time.
    return parsed.replace(tzinfo=None)


def _place(value: Any) -> str:
    if isinstance(value, dict):
        code = value.get("iataCode") or ""
        name = text(value)
        address = value.get("address")
        city = text(address.get("addressLocality")) if isinstance(address, dict) else ""
        return str(code or city or name)
    return text(value)


def _from_markup(message: MailMessage) -> list[Booking]:
    found = []
    for item in json_ld(message.html):
        kinds = [_RESERVATION_KIND[t] for t in types(item) if t in _RESERVATION_KIND]
        if not kinds:
            continue
        kind = kinds[0]
        what = item.get("reservationFor") or {}
        if not isinstance(what, dict):
            continue
        code = text(item.get("reservationNumber"))
        if kind in ("flight", "train"):
            start = _when(what.get("departureTime"))
            if start is None:
                continue
            origin = _place(what.get("departureAirport") or what.get("departureStation"))
            destination = _place(what.get("arrivalAirport") or what.get("arrivalStation"))
            carrier = what.get("airline") or what.get("provider") or {}
            number = text(what.get("flightNumber") or what.get("trainNumber"))
            prefix = carrier.get("iataCode", "") if isinstance(carrier, dict) else ""
            label = f"{prefix}{number}".strip() or kind.title()
            found.append(
                Booking(
                    kind,
                    f"{label} {origin} to {destination}".strip(),
                    start,
                    _when(what.get("arrivalTime")),
                    origin,
                    destination,
                    confirmation=code,
                    provider=text(carrier),
                    message_id=message.id,
                )
            )
        elif kind == "hotel":
            start = _when(item.get("checkinTime") or item.get("checkinDate"))
            if start is None:
                continue
            if start.time() == time(0, 0):
                start = start.replace(hour=15)
            end = _when(item.get("checkoutTime") or item.get("checkoutDate"))
            if end is not None and end.time() == time(0, 0):
                end = end.replace(hour=11)
            name = text(what)
            found.append(
                Booking(
                    "hotel",
                    name or "Hotel",
                    start,
                    end,
                    place=_place(what),
                    confirmation=code,
                    provider=name,
                    message_id=message.id,
                )
            )
        else:
            start = _when(item.get("pickupTime") or item.get("startTime") or what.get("startDate"))
            if start is None:
                continue
            end = _when(item.get("dropoffTime") or item.get("endTime") or what.get("endDate"))
            location = item.get("pickupLocation") or what.get("location")
            found.append(
                Booking(
                    kind,
                    text(what) or kind.title(),
                    start,
                    end,
                    place=_place(location),
                    confirmation=code,
                    provider=text(item.get("provider")),
                    message_id=message.id,
                )
            )
    return found


_MON = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?"
_DATE = re.compile(
    rf"\b(?:(?P<m1>{_MON})\s+(?P<d1>\d{{1,2}})(?:st|nd|rd|th)?,?\s+(?P<y1>\d{{4}})"
    rf"|(?P<d2>\d{{1,2}})\s+(?P<m2>{_MON})\s+(?P<y2>\d{{4}})"
    r"|(?P<iso>\d{4}-\d{2}-\d{2}))"
    r"(?:[ ,T]+(?:at\s+)?(?P<h>\d{1,2})[:.](?P<mi>\d{2})\s*(?P<ap>am|pm)?)?",
    re.IGNORECASE,
)
_FLIGHT_NO = re.compile(r"\bflight\s*(?:no\.?|number|#)?\s*:?\s*([A-Z0-9]{2})\s?(\d{1,4})\b", re.I)
_ROUTE = re.compile(r"\b([A-Z]{3})\s*(?:->|→|\u2013|-|to)\s*([A-Z]{3})\b")
_CODE = re.compile(
    r"\b(?:confirmation|booking|record locator|reservation)\s*(?:code|number|no\.?|#)?\s*:?\s*"
    r"((?=[A-Z]*\d)[A-Z0-9]{5,10})\b",  # a code has a digit; "Booking confirmed" isn't one
    re.IGNORECASE,
)
_CHECK = re.compile(r"check[- ]?(in|out)\s*:?\s*", re.IGNORECASE)
_STAY = re.compile(r"(?:stay at|reservation at|booking at|welcome to)\s+([^\n.,!]{3,60})", re.I)


def _dates(chunk: str) -> list[datetime]:
    found = []
    for m in _DATE.finditer(chunk):
        if m.group("iso"):
            day = date.fromisoformat(m.group("iso"))
        else:
            month_name = (m.group("m1") or m.group("m2")).lower().rstrip(".")[:3]
            month = [name[:3] for name in MONTHS].index(month_name) + 1
            try:
                day = date(
                    int(m.group("y1") or m.group("y2")), month, int(m.group("d1") or m.group("d2"))
                )
            except ValueError:
                continue
        hour = int(m.group("h")) if m.group("h") else 0
        if m.group("ap"):
            hour = hour % 12 + (12 if m.group("ap").lower() == "pm" else 0)
        minute = int(m.group("mi")) if m.group("mi") else 0
        if hour > 23 or minute > 59:
            continue
        found.append(datetime.combine(day, time(hour, minute)))
    return found


def _from_text(message: MailMessage) -> list[Booking]:
    body = f"{message.subject}\n{message.body}"
    code_match = _CODE.search(body)
    code = code_match.group(1).upper() if code_match else ""
    flight = _FLIGHT_NO.search(body)
    route = _ROUTE.search(body)
    if flight and route:
        times = _dates(body[flight.start() :]) or _dates(body)
        if times:
            number = f"{flight.group(1).upper()}{flight.group(2)}"
            origin, destination = route.group(1), route.group(2)
            return [
                Booking(
                    "flight",
                    f"{number} {origin} to {destination}",
                    times[0],
                    times[1] if len(times) > 1 and times[1] > times[0] else None,
                    origin,
                    destination,
                    confirmation=code,
                    message_id=message.id,
                )
            ]
    checks = {m.group(1).lower(): m.end() for m in _CHECK.finditer(body)}
    if "in" in checks:
        arrive = _dates(body[checks["in"] : checks["in"] + 60])
        leave = _dates(body[checks["out"] : checks["out"] + 60]) if "out" in checks else []
        stay = _STAY.search(body)
        if arrive:
            start = arrive[0] if arrive[0].time() != time(0, 0) else arrive[0].replace(hour=15)
            end = None
            if leave:
                end = leave[0] if leave[0].time() != time(0, 0) else leave[0].replace(hour=11)
            name = stay.group(1).strip() if stay else message.subject[:60]
            return [
                Booking(
                    "hotel", name, start, end, place=name, confirmation=code, message_id=message.id
                )
            ]
    return []


def extract(message: MailMessage) -> list[Booking]:
    """The bookings a confirmation email holds (often one, sometimes several legs)."""
    return _from_markup(message) or _from_text(message)


# --- storing and planning ----------------------------------------------------------------


def save(conn: sqlite3.Connection, booking: Booking, now: datetime) -> bool:
    with conn:
        cursor = conn.execute(
            "INSERT OR IGNORE INTO bookings (message_id, kind, title, start, end, origin,"
            " destination, place, confirmation, provider, created_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                booking.message_id,
                booking.kind,
                booking.title,
                booking.start.isoformat(),
                booking.end.isoformat() if booking.end else None,
                booking.origin,
                booking.destination,
                booking.place,
                booking.confirmation,
                booking.provider,
                now.isoformat(),
            ),
        )
    return bool(cursor.rowcount)


def scan(conn: sqlite3.Connection, now: datetime, since: datetime | None = None) -> int:
    """Record the bookings in synced mail; returns how many were new."""
    added = 0
    for message in cached(conn, direction="in", since=since, limit=2000):
        for booking in extract(message):
            added += save(conn, booking, now)
    return added


def _booking(row: sqlite3.Row) -> Booking:
    return Booking(
        row["kind"],
        row["title"],
        datetime.fromisoformat(row["start"]),
        datetime.fromisoformat(row["end"]) if row["end"] else None,
        row["origin"],
        row["destination"],
        row["place"],
        row["confirmation"],
        row["provider"],
        row["message_id"],
    )


def trips(conn: sqlite3.Connection, now: datetime, *, include_past: bool = False) -> list[Trip]:
    """Bookings grouped into trips, each with a day-by-day plan and warnings."""
    rows = conn.execute("SELECT * FROM bookings ORDER BY start, id").fetchall()
    groups: list[list[Booking]] = []
    for booking in (_booking(r) for r in rows):
        if groups:
            last = groups[-1]
            last_end = max((b.end or b.start) for b in last)
            if booking.start - last_end <= TRIP_GAP:
                last.append(booking)
                continue
        groups.append([booking])
    result = []
    for group in groups:
        start = group[0].start
        end = max((b.end or b.start) for b in group)
        if end < now and not include_past:
            continue
        trip = Trip(_destination(group), start, end, group)
        _plan(conn, trip)
        result.append(trip)
    return result


def _destination(group: list[Booking]) -> str:
    flights = [b for b in group if b.kind in ("flight", "train")]
    if flights:
        home = flights[0].origin
        away = [b.destination for b in flights if b.destination and b.destination != home]
        if away:
            return away[0]
    hotels = [b for b in group if b.kind == "hotel"]
    return (hotels[0].place or hotels[0].title) if hotels else group[0].title


def _plan(conn: sqlite3.Connection, trip: Trip) -> None:
    day = trip.start.date()
    while day <= trip.end.date():
        items = [
            {"time": f"{b.start:%H:%M}", "what": _line(b, "start")}
            for b in trip.bookings
            if b.start.date() == day
        ] + [
            {"time": f"{b.end:%H:%M}", "what": _line(b, "end")}
            for b in trip.bookings
            if b.end and b.end.date() == day and b.kind in ("hotel", "car")
        ]
        trip.days.append({"date": day.isoformat(), "items": sorted(items, key=lambda i: i["time"])})
        day += timedelta(days=1)

    flights = [b for b in trip.bookings if b.kind in ("flight", "train")]
    hotels = [b for b in trip.bookings if b.kind == "hotel"]
    if flights:
        home = flights[0].origin
        if flights[-1].destination != home:
            trip.warnings.append(f"No trip home to {home} found yet")
        first = flights[0]
        trip.warnings.append(
            f"Leave for {first.origin} by {first.start - timedelta(hours=2):%a %H:%M}"
            " (two hours before departure)"
        )
    # Every night away should have somewhere to sleep.
    if flights and len(flights) > 1:
        night = (flights[0].end or flights[0].start).date()
        last_night = flights[-1].start.date()
        while night < last_night:
            covered = any(
                h.start.date() <= night < (h.end or h.start + timedelta(days=1)).date()
                for h in hotels
            )
            if not covered:
                trip.warnings.append(f"No hotel booked for the night of {night:%a %b %d}")
            night += timedelta(days=1)
    for event in conn.execute(
        "SELECT title, start FROM events WHERE start < ? AND end > ? ORDER BY start",
        (trip.end.isoformat(), trip.start.isoformat()),
    ):
        when = datetime.fromisoformat(event["start"])
        trip.warnings.append(
            f"{event['title']} ({when:%a %H:%M}) is on your calendar during the trip"
        )


def _line(booking: Booking, which: str) -> str:
    if booking.kind in ("flight", "train"):
        arrive = f", lands {booking.end:%H:%M}" if booking.end else ""
        return f"{booking.title}{arrive}" + (
            f" (conf {booking.confirmation})" if booking.confirmation else ""
        )
    if booking.kind == "hotel":
        return (
            f"Check in at {booking.title}" if which == "start" else f"Check out of {booking.title}"
        )
    if booking.kind == "car":
        return (
            f"Pick up car: {booking.title}" if which == "start" else f"Return car: {booking.title}"
        )
    return booking.title + (f" at {booking.place}" if booking.place else "")


def to_calendar(conn: sqlite3.Connection, trip: Trip) -> int:
    """Put a trip's flights, trains and stays on Appy's own calendar; returns how many."""
    added = 0
    with conn:
        for b in trip.bookings:
            end = b.end or b.start + timedelta(hours=1)
            exists = conn.execute(
                "SELECT 1 FROM events WHERE title = ? AND start = ?", (b.title, b.start.isoformat())
            ).fetchone()
            if exists:
                continue
            notes = f"Confirmation {b.confirmation}" if b.confirmation else None
            conn.execute(
                "INSERT INTO events (title, start, end, location, notes) VALUES (?, ?, ?, ?, ?)",
                (b.title, b.start.isoformat(), end.isoformat(), b.place or b.origin or None, notes),
            )
            added += 1
    return added
