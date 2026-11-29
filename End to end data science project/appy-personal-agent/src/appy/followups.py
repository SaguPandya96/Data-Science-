"""What the user owes people, what they are waiting on, and when to nudge them.

Commitments come from two places: the agent (or the user) adds them, and ``scan_mail``
finds them in synced mail with a few plain rules:

- someone writes to the user directly and asks for something ("could you send...") ->
  the user owes them that, due when the message says ("by 3pm today");
- the user promises something in a sent message ("I'll send it tomorrow") -> the user owes it;
- the user asks someone for something in a sent message -> the user is waiting on them.

A later message in the same thread from the side that owed it closes the commitment, so
answering an email clears it without any bookkeeping. The rules are deliberately cautious:
a missed promise costs a nudge, a false one costs trust, and the user can drop either.

``nudges`` turns all of this into a short list for the brief, the CLI and the web app:
what is overdue, what is due soon, reminders that are due, and people who have not
answered in a while (a polite follow-up is worth drafting).
"""

from __future__ import annotations

import re
import sqlite3
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta
from email.utils import parseaddr

from appy.connectors.mail import MailMessage, address_of, cached
from appy.dates import parse_due

SOON = timedelta(hours=24)
FOLLOW_UP_AFTER = timedelta(days=3)

_ASK = re.compile(
    r"\b(?:could|can|would|will) you\b|\bplease (?:send|share|review|confirm|let me know|"
    r"get back|reply|sign|update|take a look)\b|\bare you able to\b|\bwhen you get a chance\b",
    re.IGNORECASE,
)
_PROMISE = re.compile(
    r"\b(?:i'll|i will|i can|let me|i'm going to|i am going to)\s+(?:send|share|get back|"
    r"follow up|look into|check|review|draft|update|call|have|put together|write)\b",
    re.IGNORECASE,
)
_SENTENCE = re.compile(r"(?<=[.!?])\s+|\n+")
_QUOTED = re.compile(r"^\s*>|^on .+ wrote:$", re.IGNORECASE)


@dataclass(frozen=True)
class Commitment:
    id: int
    direction: str
    person: str
    what: str
    due: datetime | None
    status: str
    source_message_id: str | None
    created_at: datetime

    def as_dict(self) -> dict[str, str | int | None]:
        return {
            "id": self.id,
            "direction": self.direction,
            "person": self.person,
            "what": self.what,
            "due": self.due.isoformat(timespec="minutes") if self.due else None,
            "status": self.status,
        }


@dataclass(frozen=True)
class Nudge:
    kind: str  # overdue | due_soon | reminder | follow_up
    text: str
    due: datetime | None
    commitment_id: int | None = None
    reminder_id: int | None = None


# --- storing ----------------------------------------------------------------------------


def add(
    conn: sqlite3.Connection,
    direction: str,
    person: str,
    what: str,
    now: datetime,
    *,
    due: datetime | None = None,
    source_message_id: str | None = None,
    thread_id: str | None = None,
) -> int | None:
    """Add a commitment; returns its id, or None if it was already known."""
    if direction not in ("i_owe", "owed_to_me"):
        raise ValueError("direction must be i_owe or owed_to_me")
    with conn:
        cursor = conn.execute(
            "INSERT OR IGNORE INTO commitments (direction, person, what, due, source_message_id,"
            " thread_id, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                direction,
                person.strip(),
                what.strip(),
                due.isoformat() if due else None,
                source_message_id,
                thread_id,
                now.isoformat(),
            ),
        )
    return int(cursor.lastrowid or 0) if cursor.rowcount else None


def resolve(
    conn: sqlite3.Connection, commitment_id: int, now: datetime, status: str = "done"
) -> None:
    if status not in ("done", "dropped"):
        raise ValueError("status must be done or dropped")
    with conn:
        changed = conn.execute(
            "UPDATE commitments SET status = ?, resolved_at = ? WHERE id = ? AND status = 'open'",
            (status, now.isoformat(), commitment_id),
        ).rowcount
    if not changed:
        raise KeyError(f"no open commitment #{commitment_id}")


def open_commitments(conn: sqlite3.Connection, direction: str | None = None) -> list[Commitment]:
    sql = "SELECT * FROM commitments WHERE status = 'open'"
    params: list[str] = []
    if direction:
        sql += " AND direction = ?"
        params.append(direction)
    sql += " ORDER BY due IS NULL, due, created_at"
    return [_commitment(r) for r in conn.execute(sql, params)]


def _commitment(row: sqlite3.Row) -> Commitment:
    return Commitment(
        id=row["id"],
        direction=row["direction"],
        person=row["person"],
        what=row["what"],
        due=datetime.fromisoformat(row["due"]) if row["due"] else None,
        status=row["status"],
        source_message_id=row["source_message_id"],
        created_at=datetime.fromisoformat(row["created_at"]),
    )


def add_reminder(conn: sqlite3.Connection, text: str, remind_at: datetime, now: datetime) -> int:
    with conn:
        cursor = conn.execute(
            "INSERT INTO reminders (text, remind_at, created_at) VALUES (?, ?, ?)",
            (text.strip(), remind_at.isoformat(), now.isoformat()),
        )
    return int(cursor.lastrowid or 0)


def finish_reminder(conn: sqlite3.Connection, reminder_id: int, now: datetime) -> None:
    with conn:
        changed = conn.execute(
            "UPDATE reminders SET status = 'done', done_at = ? WHERE id = ? AND status = 'pending'",
            (now.isoformat(), reminder_id),
        ).rowcount
    if not changed:
        raise KeyError(f"no pending reminder #{reminder_id}")


def pending_reminders(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    return list(
        conn.execute("SELECT * FROM reminders WHERE status = 'pending' ORDER BY remind_at, id")
    )


# --- finding commitments in mail ---------------------------------------------------------


def _own_text(body: str) -> str:
    """The new part of a message: everything above the quoted reply."""
    lines = []
    for line in body.splitlines():
        if _QUOTED.match(line.strip()):
            break
        lines.append(line)
    return "\n".join(lines)


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE.split(text) if len(s.strip()) > 8]


def _name(sender: str) -> str:
    name, address = parseaddr(sender)
    return name or address or sender


def scan_mail(
    conn: sqlite3.Connection, me: Iterable[str], now: datetime, since: datetime | None = None
) -> int:
    """Find commitments in synced mail; returns how many new ones were added.

    ``me`` is the user's own addresses: a message only creates an ask for the user when it
    is addressed to them directly (To, not Cc), and a newsletter never does.
    """
    mine = {address.lower() for address in me}
    added = 0
    messages = cached(conn, since=since, limit=1000)
    for message in sorted(messages, key=lambda m: m.received_at):
        for direction, person, what, due in _found_in(message, mine):
            if add(
                conn,
                direction,
                person,
                what,
                message.received_at,  # waiting is counted from the message, not the scan
                due=due,
                source_message_id=message.id,
                thread_id=message.thread_id,
            ):
                added += 1
    _close_answered(conn, now)
    return added


def _found_in(message: MailMessage, mine: set[str]) -> list[tuple[str, str, str, datetime | None]]:
    if "list-unsubscribe" in message.headers or "precedence" in message.headers:
        return []
    found: list[tuple[str, str, str, datetime | None]] = []
    text = _own_text(message.body)
    sent = message.direction == "out" or message.sender_address in mine
    if sent:
        recipient = _name(message.to[0]) if message.to else "someone"
        for sentence in _sentences(text):
            due = parse_due(sentence, message.received_at)
            if _PROMISE.search(sentence):
                found.append(("i_owe", recipient, sentence, due))
            elif _ASK.search(sentence) and sentence.rstrip().endswith("?"):
                found.append(("owed_to_me", recipient, sentence, due))
    elif not mine or mine & {address_of(a).lower() for a in message.to}:
        for sentence in _sentences(text):
            if _ASK.search(sentence):
                due = parse_due(sentence, message.received_at) or parse_due(
                    text, message.received_at
                )
                found.append(("i_owe", _name(message.sender), sentence, due))
                break  # one ask per message: the first is almost always the real one
    return found


def _close_answered(conn: sqlite3.Connection, now: datetime) -> None:
    """Close commitments whose owing side has written again in the same thread."""
    with conn:
        for row in conn.execute(
            "SELECT c.id, c.direction, m.received_at FROM commitments c"
            " JOIN mail_messages m ON m.id = c.source_message_id"
            " WHERE c.status = 'open' AND c.thread_id IS NOT NULL"
        ).fetchall():
            owing_side = "out" if row["direction"] == "i_owe" else "in"
            later = conn.execute(
                "SELECT 1 FROM mail_messages WHERE thread_id = (SELECT thread_id FROM commitments"
                " WHERE id = ?) AND direction = ? AND received_at > ? LIMIT 1",
                (row["id"], owing_side, row["received_at"]),
            ).fetchone()
            if later:
                conn.execute(
                    "UPDATE commitments SET status = 'done', resolved_at = ? WHERE id = ?",
                    (now.isoformat(), row["id"]),
                )


# --- nudges ------------------------------------------------------------------------------


def nudges(conn: sqlite3.Connection, now: datetime) -> list[Nudge]:
    items: list[Nudge] = []
    for c in open_commitments(conn):
        if c.direction == "i_owe" and c.due is not None:
            if c.due < now:
                items.append(Nudge("overdue", f"Overdue for {c.person}: {c.what}", c.due, c.id))
            elif c.due - now <= SOON:
                items.append(Nudge("due_soon", f"Due soon for {c.person}: {c.what}", c.due, c.id))
        elif c.direction == "owed_to_me":
            waited = now - (c.due or c.created_at)
            if waited >= FOLLOW_UP_AFTER or (c.due is not None and c.due < now):
                items.append(
                    Nudge(
                        "follow_up",
                        f"No answer from {c.person} yet: {c.what}",
                        c.due,
                        c.id,
                    )
                )
    for reminder in pending_reminders(conn):
        when = datetime.fromisoformat(reminder["remind_at"])
        if when <= now:
            items.append(Nudge("reminder", reminder["text"], when, reminder_id=reminder["id"]))
    order = {"overdue": 0, "reminder": 1, "due_soon": 2, "follow_up": 3}
    return sorted(items, key=lambda n: (order[n.kind], n.due or now))
