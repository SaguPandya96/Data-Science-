"""Small user preferences kept in the ``settings`` table (working hours and the like).

Unlike environment settings these are the user's choices, changed with ``appy set`` or the
web app, and they live in the database with everything else Appy knows.
"""

from __future__ import annotations

import sqlite3

DEFAULTS = {
    "work_start_hour": "9",
    "work_end_hour": "17",
    "meeting_buffer_minutes": "15",
    "my_email": "",
    # Comma-separated addresses or @domains whose mail always comes first.
    "vip_senders": "",
}


def get(conn: sqlite3.Connection, key: str) -> str:
    row = conn.execute("SELECT value FROM settings WHERE key = ?", (key,)).fetchone()
    return str(row["value"]) if row else DEFAULTS.get(key, "")


def get_int(conn: sqlite3.Connection, key: str) -> int:
    return int(get(conn, key) or DEFAULTS.get(key, "0") or 0)


def set_value(conn: sqlite3.Connection, key: str, value: str) -> None:
    if key not in DEFAULTS:
        raise KeyError(f"unknown setting {key}; one of {', '.join(sorted(DEFAULTS))}")
    with conn:
        conn.execute(
            "INSERT INTO settings (key, value) VALUES (?, ?)"
            " ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, value),
        )


def all_values(conn: sqlite3.Connection) -> dict[str, str]:
    return {key: get(conn, key) for key in DEFAULTS}
