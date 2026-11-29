"""Inbox triage: which mail is urgent, which waits on the user, which can be ignored.

Every synced message gets one label, with the reason in plain words:

- ``urgent``: written to the user and due within a day ("by 3pm today", "ASAP"), or an
  ask from someone on their VIP list;
- ``needs_you``: written to the user with a question or an ask, and not answered yet;
- ``fyi``: everything else that a person wrote (a Cc, an announcement, a thank-you);
- ``ignore``: newsletters, promotions, automated notifications and the user's own mail.

The rules run on the local copy with no model call, so triage is free and instant, and
the user's own calls win: a label they set on a message stays, and "always ignore this
sender" becomes a rule. Answering a thread (a later message from the user) moves it out
of the urgent and needs-you piles by itself.
"""

from __future__ import annotations

import re
import sqlite3
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta

from appy.connectors.mail import MailMessage, address_of, cached
from appy.dates import parse_due
from appy.followups import ASK, own_text

LABELS = ("urgent", "needs_you", "fyi", "ignore")
URGENT_WITHIN = timedelta(hours=24)

_AUTOMATED = re.compile(
    r"^(?:no-?reply|do-?not-?reply|notifications?|alerts?|mailer-daemon|bounce|news|"
    r"newsletter|updates?|marketing|digest)[@+.-]",
    re.IGNORECASE,
)
_BULK_LABELS = {"CATEGORY_PROMOTIONS", "CATEGORY_SOCIAL", "CATEGORY_UPDATES", "SPAM"}
_URGENT_WORDS = re.compile(r"\b(?:urgent|asap|immediately|right away|time[- ]sensitive)\b", re.I)


@dataclass(frozen=True)
class Triaged:
    message: MailMessage
    label: str
    reason: str

    def as_dict(self) -> dict[str, str]:
        return self.message.summary() | {"label": self.label, "reason": self.reason}


def _vip(sender: str, vips: Iterable[str]) -> bool:
    sender = sender.lower()
    for vip in vips:
        vip = vip.strip().lower()
        if vip and (sender == vip or (vip.startswith("@") and sender.endswith(vip))):
            return True
    return False


def classify(
    message: MailMessage,
    *,
    me: set[str],
    vips: Iterable[str] = (),
    answered: bool = False,
    now: datetime | None = None,
) -> tuple[str, str]:
    """The label for one message and why, from the message alone."""
    sender = message.sender_address.lower()
    if message.direction == "out" or sender in me:
        return "ignore", "you sent it"
    if "list-unsubscribe" in message.headers or message.headers.get("precedence") in (
        "bulk",
        "list",
        "junk",
    ):
        return "ignore", "a mailing list or newsletter"
    if _BULK_LABELS & set(message.labels):
        return "ignore", "Gmail filed it under promotions, social or updates"
    if _AUTOMATED.match(sender):
        return "ignore", "an automated sender"
    to_me = not me or bool(me & {address_of(a).lower() for a in message.to})
    if not to_me:
        return "fyi", "you are copied, not asked"
    text = own_text(message.body)
    asks = bool(ASK.search(text)) or "?" in text
    if answered:
        return "fyi", "you already replied in this thread"
    due = parse_due(text, message.received_at) if asks else None
    moment = now or message.received_at
    if due is not None and due < moment:
        return "urgent", f"was due {due:%a %H:%M}"
    if due is not None and due - moment <= URGENT_WITHIN:
        return "urgent", f"asks for something by {due:%a %H:%M}"
    if asks and _URGENT_WORDS.search(text):
        return "urgent", "marked urgent"
    if asks and _vip(sender, vips):
        return "urgent", "an ask from someone on your VIP list"
    if asks:
        return "needs_you", "asks you something"
    return "fyi", "no question for you"


def _answered_threads(conn: sqlite3.Connection) -> dict[str, str]:
    """For each thread, when the user last wrote in it."""
    return {
        row["thread_id"]: row["last"]
        for row in conn.execute(
            "SELECT thread_id, MAX(received_at) AS last FROM mail_messages"
            " WHERE direction = 'out' GROUP BY thread_id"
        )
    }


def triage(
    conn: sqlite3.Connection,
    now: datetime,
    *,
    me: Iterable[str] = (),
    vips: Iterable[str] = (),
    days: int = 7,
    limit: int = 200,
) -> list[Triaged]:
    """Label the incoming mail of the last ``days`` days, most pressing first."""
    mine = {a.strip().lower() for a in me if a.strip()}
    answered = _answered_threads(conn)
    overrides = {r["message_id"]: r["label"] for r in conn.execute("SELECT * FROM mail_triage")}
    rules = {r["sender"]: r["label"] for r in conn.execute("SELECT * FROM triage_rules")}
    results = []
    for message in cached(conn, direction="in", since=now - timedelta(days=days), limit=limit):
        if message.id in overrides:
            label, reason = overrides[message.id], "you labeled it"
        elif message.sender_address.lower() in rules:
            label, reason = rules[message.sender_address.lower()], "your rule for this sender"
        else:
            last_reply = answered.get(message.thread_id)
            label, reason = classify(
                message,
                me=mine,
                vips=vips,
                answered=bool(last_reply and last_reply > message.received_at.isoformat()),
                now=now,
            )
        results.append(Triaged(message, label, reason))
    rank = {label: i for i, label in enumerate(LABELS)}
    return sorted(results, key=lambda t: (rank[t.label], -t.message.received_at.timestamp()))


def set_label(
    conn: sqlite3.Connection,
    message_id: str,
    label: str,
    now: datetime,
    *,
    for_sender: bool = False,
) -> str:
    """Record the user's call; returns what it applied to."""
    if label not in LABELS:
        raise ValueError(f"label must be one of {', '.join(LABELS)}")
    row = conn.execute(
        "SELECT sender_address FROM mail_messages WHERE id = ?", (message_id,)
    ).fetchone()
    if row is None:
        raise KeyError(f"no synced message {message_id}")
    with conn:
        if for_sender:
            sender = row["sender_address"].lower()
            conn.execute(
                "INSERT INTO triage_rules (sender, label, set_at) VALUES (?, ?, ?)"
                " ON CONFLICT(sender) DO UPDATE SET label = excluded.label,"
                " set_at = excluded.set_at",
                (sender, label, now.isoformat()),
            )
            conn.execute("DELETE FROM mail_triage WHERE message_id = ?", (message_id,))
            return f"all mail from {sender}"
        conn.execute(
            "INSERT INTO mail_triage (message_id, label, set_at) VALUES (?, ?, ?)"
            " ON CONFLICT(message_id) DO UPDATE SET label = excluded.label,"
            " set_at = excluded.set_at",
            (message_id, label, now.isoformat()),
        )
    return f"message {message_id}"


def counts(items: Iterable[Triaged]) -> dict[str, int]:
    found = dict.fromkeys(LABELS, 0)
    for item in items:
        found[item.label] += 1
    return found
