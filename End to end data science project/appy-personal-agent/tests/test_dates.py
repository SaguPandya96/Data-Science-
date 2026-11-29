from __future__ import annotations

from datetime import datetime

import pytest

from appy.dates import parse_due

WRITTEN = datetime(2026, 10, 1, 9, 0)  # a Thursday morning


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Could you send it by 3pm today?", datetime(2026, 10, 1, 15, 0)),
        ("Need this EOD please", datetime(2026, 10, 1, 17, 0)),
        ("Can you do it tonight?", datetime(2026, 10, 1, 20, 0)),
        ("Send it tomorrow", datetime(2026, 10, 2, 17, 0)),
        ("tomorrow at 10am works", datetime(2026, 10, 2, 10, 0)),
        ("by Monday", datetime(2026, 10, 5, 17, 0)),
        ("by Thursday", datetime(2026, 10, 8, 17, 0)),  # today's weekday means next week
        ("sometime this week", datetime(2026, 10, 2, 17, 0)),
        ("early next week", datetime(2026, 10, 5, 9, 0)),
        ("by Oct 14", datetime(2026, 10, 14, 17, 0)),
        ("before 3 November", datetime(2026, 11, 3, 17, 0)),
        ("by noon", datetime(2026, 10, 1, 12, 0)),
        ("by 8am", datetime(2026, 10, 2, 8, 0)),  # already past today, so tomorrow
    ],
)
def test_deadlines(text: str, expected: datetime) -> None:
    assert parse_due(text, WRITTEN) == expected


@pytest.mark.parametrize(
    "text", ["no rush", "whenever you can", "when you get a chance", "by 9", "hello", ""]
)
def test_no_deadline(text: str) -> None:
    assert parse_due(text, WRITTEN) is None


def test_a_past_month_day_means_next_year() -> None:
    assert parse_due("by Jan 5", WRITTEN) == datetime(2027, 1, 5, 17, 0)
