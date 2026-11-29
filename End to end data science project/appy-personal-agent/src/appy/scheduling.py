"""Suggest meeting times: free, inside working hours, and well placed.

``suggest_slots`` finds every free start on the half hour in the coming days, keeps a
buffer around existing events, and ranks what is left so that the first few suggestions
are the ones a thoughtful assistant would offer: late morning or mid-afternoon, not
straight after lunch, on lighter days, sooner rather than later, and spread across days.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import datetime, time, timedelta

STEP = timedelta(minutes=30)
LEAD = timedelta(minutes=30)  # never suggest a slot that starts in under half an hour
PER_DAY = 2


@dataclass(frozen=True)
class Slot:
    start: datetime
    end: datetime
    score: float
    reason: str

    def as_dict(self) -> dict[str, str | float]:
        return {
            "start": self.start.isoformat(timespec="minutes"),
            "end": self.end.isoformat(timespec="minutes"),
            "why": self.reason,
        }


def busy_intervals(
    conn: sqlite3.Connection, start: datetime, end: datetime
) -> list[tuple[datetime, datetime]]:
    rows = conn.execute(
        "SELECT start, end FROM events WHERE start < ? AND end > ? ORDER BY start",
        (end.isoformat(), start.isoformat()),
    )
    return [(datetime.fromisoformat(r["start"]), datetime.fromisoformat(r["end"])) for r in rows]


def suggest_slots(
    conn: sqlite3.Connection,
    now: datetime,
    duration: timedelta,
    *,
    days: int = 5,
    work_start: int = 9,
    work_end: int = 17,
    buffer: timedelta = timedelta(minutes=15),
    include_weekends: bool = False,
    count: int = 5,
) -> list[Slot]:
    if duration <= timedelta(0) or duration > timedelta(hours=8):
        raise ValueError("duration must be between 1 minute and 8 hours")
    if not 0 <= work_start < work_end <= 24:
        raise ValueError("working hours must satisfy 0 <= start < end <= 24")
    candidates: list[Slot] = []
    first_day = now.date()
    for offset in range(days + 1):
        day = first_day + timedelta(days=offset)
        if day.weekday() >= 5 and not include_weekends:
            continue
        open_at = datetime.combine(day, time(work_start))
        close_at = (
            datetime.combine(day, time(23, 59))
            if work_end == 24
            else datetime.combine(day, time(work_end))
        )
        busy = busy_intervals(conn, open_at - buffer, close_at + buffer)
        load = sum(1 for b in busy if b[0] >= open_at and b[1] <= close_at)
        start = _round_up(max(open_at, now + LEAD))
        while start + duration <= close_at:
            end = start + duration
            if all(end + buffer <= b0 or start - buffer >= b1 for b0, b1 in busy):
                score, reason = _score(start, offset, load)
                candidates.append(Slot(start, end, score, reason))
            start += STEP
    candidates.sort(key=lambda s: (-s.score, s.start))
    chosen: list[Slot] = []
    per_day: dict[object, int] = {}
    for slot in candidates:
        day_key = slot.start.date()
        if per_day.get(day_key, 0) >= PER_DAY:
            continue
        if any(abs(slot.start - c.start) < timedelta(hours=2) for c in chosen):
            continue  # offer real alternatives, not 10:00, 10:30 and 11:00
        chosen.append(slot)
        per_day[day_key] = per_day.get(day_key, 0) + 1
        if len(chosen) == count:
            break
    return sorted(chosen, key=lambda s: s.start)


def _round_up(moment: datetime) -> datetime:
    moment = moment.replace(second=0, microsecond=0)
    extra = moment.minute % 30
    return moment if extra == 0 else moment + timedelta(minutes=30 - extra)


def _score(start: datetime, day_offset: int, load: int) -> tuple[float, str]:
    hour = start.hour + start.minute / 60
    score = 0.0
    reasons = []
    if 10 <= hour < 12 or 14 <= hour < 16:
        score += 2
        reasons.append("a focused time of day")
    elif 12 <= hour < 13.5:
        score -= 2
        reasons.append("close to lunch")
    elif hour < 9.5 or hour >= 16.5:
        score -= 1
        reasons.append("at the edge of the day")
    score -= 0.5 * load
    reasons.append("a free day" if load == 0 else f"{load} other meeting{'s' * (load > 1)}")
    score -= 0.3 * day_offset
    return score, ", ".join(reasons)
