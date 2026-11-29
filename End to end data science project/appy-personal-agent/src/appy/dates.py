"""Reading deadlines out of ordinary sentences: "by 3pm today", "by Friday", "EOD".

``parse_due`` returns the moment a phrase points to, relative to when the message was
written, or None when there is no deadline in it. It only understands phrases that are
unambiguous in practice; a vague "soon" or "when you can" is no deadline at all. A bare
weekday ("by Tuesday", "next Tuesday") means the coming one.
"""

from __future__ import annotations

import re
from datetime import datetime, time, timedelta

END_OF_DAY = time(17, 0)
WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
MONTHS = [
    "january",
    "february",
    "march",
    "april",
    "may",
    "june",
    "july",
    "august",
    "september",
    "october",
    "november",
    "december",
]
_DAY = r"(?:mon|tues?|wed(?:nes)?|thu(?:rs?)?|fri|sat(?:ur)?|sun)(?:day)?"
_MONTH = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*"
_TODAY = re.compile(
    r"\b(today|tonight|this (?:morning|afternoon|evening)|eod|end of (?:the )?day|cob"
    r"|asap|urgent(?:ly)?)\b"
)
_TONIGHT = re.compile(r"\b(tonight|this evening)\b")
_TOMORROW = re.compile(r"\btomorrow\b")
_WEEKDAY = re.compile(rf"\b(?:by|on|before|this|next|until|till)\s+({_DAY})\b")
_THIS_WEEK = re.compile(r"\b(?:this |end of (?:the )?)week\b")
_NEXT_WEEK = re.compile(r"\bnext week\b")
_MONTH_DAY = re.compile(rf"\b(?:by|on|before|until)\s+({_MONTH})\s+(\d{{1,2}})(?:st|nd|rd|th)?\b")
_DAY_MONTH = re.compile(rf"\b(?:by|on|before|until)\s+(\d{{1,2}})(?:st|nd|rd|th)?\s+({_MONTH})\b")
_BY_CLOCK = re.compile(r"\b(?:by|before|at)\s+(?:\d|noon|midday)")
_CLOCK = re.compile(r"\b(\d{1,2})(?::(\d{2}))?\s*(am|pm)\b|\b(\d{1,2}):(\d{2})\b|\b(noon|midday)\b")


def _clock(text: str) -> time | None:
    match = _CLOCK.search(text)
    if not match:
        return None
    if match.group(6):
        return time(12, 0)
    if match.group(3):
        hour = int(match.group(1))
        if not 1 <= hour <= 12:
            return None
        return time(hour % 12 + (12 if match.group(3) == "pm" else 0), int(match.group(2) or 0))
    hour, minute = int(match.group(4)), int(match.group(5))
    return time(hour, minute) if hour < 24 and minute < 60 else None


def _weekday(name: str) -> int:
    return next(i for i, day in enumerate(WEEKDAYS) if day.startswith(name.lower()[:3]))


def _coming(start: datetime, weekday: int) -> datetime:
    """The next ``weekday`` after today (a week away if it is today)."""
    days = (weekday - start.weekday()) % 7 or 7
    return start + timedelta(days=days)


def parse_due(text: str, written_at: datetime) -> datetime | None:
    lower = text.lower()
    at = _clock(lower)
    base = written_at.replace(second=0, microsecond=0)
    day: datetime | None = None
    if _TODAY.search(lower):
        day = base
        if at is None and _TONIGHT.search(lower):
            at = time(20, 0)
    elif _TOMORROW.search(lower):
        day = base + timedelta(days=1)
    elif match := _WEEKDAY.search(lower):
        day = _coming(base, _weekday(match.group(1)))
    elif _THIS_WEEK.search(lower):
        friday = base + timedelta(days=(4 - base.weekday()) % 7)
        day = friday if base.weekday() <= 4 else base
    elif _NEXT_WEEK.search(lower):
        day = _coming(base, 0)
        at = at or time(9, 0)
    elif match := _MONTH_DAY.search(lower):
        day = _month_day(base, match.group(1), int(match.group(2)))
    elif match := _DAY_MONTH.search(lower):
        day = _month_day(base, match.group(2), int(match.group(1)))
    elif at is not None and _BY_CLOCK.search(lower):
        day = base  # "by 3pm" with no day means today
        if datetime.combine(base.date(), at) < base:
            day = base + timedelta(days=1)  # "by 8am" said at 10am means tomorrow
    if day is None:
        return None
    return datetime.combine(day.date(), at or END_OF_DAY)


def _month_day(base: datetime, month_name: str, day: int) -> datetime | None:
    month = next(i for i, m in enumerate(MONTHS, 1) if m.startswith(month_name[:3]))
    try:
        candidate = base.replace(month=month, day=day)
    except ValueError:
        return None
    if candidate.date() < base.date() - timedelta(days=30):
        candidate = candidate.replace(year=base.year + 1)
    return candidate
