"""Mail: read the inbox, and send the emails the user approved.

Two roles, kept apart on purpose:

- A ``MailBackend`` reads mail. ``GmailBackend`` reads a real Gmail account; ``FakeMailbox``
  reads a JSON file, which the demo and the tests use.
- A ``Mailer`` sends one approved email. ``OutboxMailer`` writes it to a folder as a .eml
  file (the default, so nothing leaves the machine); ``GmailMailer`` sends it through Gmail.
  Only ``appy.approvals`` calls a mailer, and only after the user approves the send.

Messages are copied into the local ``mail_messages`` table by ``sync``. Triage, reminders,
expenses and trips all read that table, so they work offline and never re-download mail.
Everything in a message is someone else's text: tools hand it to the model marked as
untrusted, and nothing in it is ever treated as an instruction.
"""

from __future__ import annotations

import base64
import json
import re
import sqlite3
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from email import policy
from email.message import EmailMessage
from email.parser import BytesParser
from email.utils import getaddresses, parsedate_to_datetime
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Protocol

from appy.clock import Clock
from appy.connectors.google import GoogleAuth
from appy.connectors.http import HttpClient, get_json, send_json

GMAIL = "https://gmail.googleapis.com/gmail/v1/users/me"
_KEPT_HEADERS = ("list-unsubscribe", "message-id", "in-reply-to", "references", "precedence")


@dataclass(frozen=True)
class MailMessage:
    id: str
    thread_id: str
    sender: str
    to: tuple[str, ...]
    subject: str
    received_at: datetime
    body: str
    snippet: str = ""
    html: str = ""
    cc: tuple[str, ...] = ()
    labels: tuple[str, ...] = ()
    headers: dict[str, str] = field(default_factory=dict)

    @property
    def direction(self) -> str:
        return "out" if "SENT" in self.labels else "in"

    @property
    def sender_address(self) -> str:
        return address_of(self.sender)

    def summary(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "from": self.sender,
            "subject": self.subject,
            "received_at": self.received_at.isoformat(timespec="minutes"),
            "snippet": self.snippet or self.body[:200],
        }


class MailBackend(Protocol):
    name: str

    def search(self, query: str = "", limit: int = 50) -> list[MailMessage]: ...

    def get(self, message_id: str) -> MailMessage: ...


class Mailer(Protocol):
    name: str

    def send(self, message: EmailMessage, thread_id: str | None = None) -> str:
        """Send one message and return where it went (a file path or a message id)."""
        ...


# --- backends ---------------------------------------------------------------------------


class FakeMailbox:
    """Mail from a JSON file: a list of objects with the ``MailMessage`` fields.

    ``received_at`` is an ISO date-time. Sent messages are kept in ``sent`` so tests can
    check them; nothing goes anywhere.
    """

    name = "fake"

    def __init__(self, messages: Iterable[MailMessage]) -> None:
        self.messages = sorted(messages, key=lambda m: m.received_at, reverse=True)
        self.sent: list[tuple[EmailMessage, str | None]] = []

    @classmethod
    def from_file(cls, path: str | Path) -> FakeMailbox:
        raw = json.loads(Path(path).expanduser().read_text())
        return cls(message_from_dict(item) for item in raw)

    def search(self, query: str = "", limit: int = 50) -> list[MailMessage]:
        words = query.lower().split()
        found = [
            m
            for m in self.messages
            if all(w in f"{m.sender} {m.subject} {m.body}".lower() for w in words)
        ]
        return found[:limit]

    def get(self, message_id: str) -> MailMessage:
        for message in self.messages:
            if message.id == message_id:
                return message
        raise KeyError(f"no message {message_id}")

    def send(self, message: EmailMessage, thread_id: str | None = None) -> str:
        self.sent.append((message, thread_id))
        return f"fake-sent-{len(self.sent)}"


class GmailBackend:
    """Reads a Gmail account through the Gmail REST API (scope gmail.readonly)."""

    name = "gmail"

    def __init__(self, auth: GoogleAuth, http: HttpClient) -> None:
        self.auth = auth
        self.http = http

    def search(self, query: str = "", limit: int = 50) -> list[MailMessage]:
        ids: list[str] = []
        page: str | None = None
        while len(ids) < limit:
            reply = get_json(
                self.http,
                f"{GMAIL}/messages",
                {"q": query or None, "maxResults": min(100, limit - len(ids)), "pageToken": page},
                self.auth.token(),
            )
            ids += [m["id"] for m in reply.get("messages", [])]
            page = reply.get("nextPageToken")
            if not page:
                break
        return [self.get(message_id) for message_id in ids[:limit]]

    def get(self, message_id: str) -> MailMessage:
        data = get_json(
            self.http, f"{GMAIL}/messages/{message_id}", {"format": "full"}, self.auth.token()
        )
        return parse_gmail(data)


class GmailMailer:
    """Sends approved mail through Gmail (scope gmail.send)."""

    name = "gmail"

    def __init__(self, auth: GoogleAuth, http: HttpClient) -> None:
        self.auth = auth
        self.http = http

    def send(self, message: EmailMessage, thread_id: str | None = None) -> str:
        del message["X-Appy-Draft"]  # Appy's own bookkeeping; not for the recipient
        raw = base64.urlsafe_b64encode(bytes(message)).decode()
        payload: dict[str, str] = {"raw": raw}
        if thread_id:
            payload["threadId"] = thread_id
        reply = send_json(self.http, "POST", f"{GMAIL}/messages/send", payload, self.auth.token())
        return f"gmail:{reply['id']}"


class OutboxMailer:
    """Writes each approved email to a folder as a .eml file. Nothing leaves the machine."""

    name = "outbox"

    def __init__(self, folder: str | Path) -> None:
        self.folder = Path(folder).expanduser()

    def send(self, message: EmailMessage, thread_id: str | None = None) -> str:
        self.folder.mkdir(parents=True, exist_ok=True)
        name = message.get("X-Appy-Draft", "message")
        path = self.folder / f"draft-{name}.eml"
        path.write_bytes(bytes(message))
        return str(path)


# --- parsing ----------------------------------------------------------------------------


def parse_gmail(data: dict[str, Any]) -> MailMessage:
    payload = data.get("payload", {})
    headers = {h["name"].lower(): h["value"] for h in payload.get("headers", [])}
    plain, html = _gmail_parts(payload)
    received = datetime.fromtimestamp(int(data.get("internalDate", "0")) / 1000, UTC)
    return MailMessage(
        id=str(data["id"]),
        thread_id=str(data.get("threadId", data["id"])),
        sender=headers.get("from", ""),
        to=tuple(_addresses(headers.get("to", ""))),
        cc=tuple(_addresses(headers.get("cc", ""))),
        subject=headers.get("subject", ""),
        received_at=received,
        body=plain or html_to_text(html),
        snippet=str(data.get("snippet", "")),
        html=html,
        labels=tuple(data.get("labelIds", [])),
        headers={k: v for k, v in headers.items() if k in _KEPT_HEADERS},
    )


def _gmail_parts(part: dict[str, Any]) -> tuple[str, str]:
    """The first text/plain and text/html bodies anywhere in a Gmail payload."""
    plain = html = ""
    stack = [part]
    while stack:
        current = stack.pop(0)
        mime = current.get("mimeType", "")
        data = current.get("body", {}).get("data")
        if data and mime == "text/plain" and not plain:
            plain = _b64(data)
        elif data and mime == "text/html" and not html:
            html = _b64(data)
        stack.extend(current.get("parts", []))
    return plain, html


def parse_rfc822(raw: bytes, message_id: str, labels: Sequence[str] = ()) -> MailMessage:
    """A ``MailMessage`` from raw RFC 822 bytes (a .eml file)."""
    parsed = BytesParser(policy=policy.default).parsebytes(raw)
    plain_part = parsed.get_body(preferencelist=("plain",))
    html_part = parsed.get_body(preferencelist=("html",))
    plain = plain_part.get_content() if plain_part is not None else ""
    html = html_part.get_content() if html_part is not None else ""
    date = parsed.get("date")
    received = parsedate_to_datetime(date) if date else datetime.now(UTC)
    headers = {k.lower(): str(v) for k, v in parsed.items() if k.lower() in _KEPT_HEADERS}
    return MailMessage(
        id=message_id,
        thread_id=message_id,
        sender=str(parsed.get("from", "")),
        to=tuple(_addresses(str(parsed.get("to", "")))),
        cc=tuple(_addresses(str(parsed.get("cc", "")))),
        subject=str(parsed.get("subject", "")),
        received_at=received,
        body=plain or html_to_text(html),
        html=html,
        labels=tuple(labels),
        headers=headers,
    )


def message_from_dict(item: dict[str, Any]) -> MailMessage:
    received = datetime.fromisoformat(str(item["received_at"]))
    return MailMessage(
        id=str(item["id"]),
        thread_id=str(item.get("thread_id", item["id"])),
        sender=str(item.get("sender", "")),
        to=tuple(item.get("to", ())),
        cc=tuple(item.get("cc", ())),
        subject=str(item.get("subject", "")),
        received_at=received,
        body=str(item.get("body", "")) or html_to_text(str(item.get("html", ""))),
        snippet=str(item.get("snippet", "")),
        html=str(item.get("html", "")),
        labels=tuple(item.get("labels", ())),
        headers={str(k).lower(): str(v) for k, v in item.get("headers", {}).items()},
    )


def address_of(value: str) -> str:
    found = getaddresses([value])
    return found[0][1].lower() if found and found[0][1] else value.strip().lower()


def _addresses(value: str) -> list[str]:
    return [addr for _, addr in getaddresses([value]) if addr]


def _b64(data: str) -> str:
    padded = data + "=" * (-len(data) % 4)
    return base64.urlsafe_b64decode(padded).decode("utf-8", errors="replace")


class _TextOnly(HTMLParser):
    _SKIP = frozenset({"script", "style", "head", "title"})
    _BREAK = frozenset({"br", "p", "div", "tr", "li", "h1", "h2", "h3", "h4", "table"})

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._skipping = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in self._SKIP:
            self._skipping += 1
        elif tag in self._BREAK:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in self._SKIP and self._skipping:
            self._skipping -= 1

    def handle_data(self, data: str) -> None:
        if not self._skipping:
            self.parts.append(data)


def html_to_text(html: str) -> str:
    if not html:
        return ""
    parser = _TextOnly()
    parser.feed(html)
    text = "".join(parser.parts)
    lines = [re.sub(r"[ \t\xa0]+", " ", line).strip() for line in text.splitlines()]
    return "\n".join(line for line in lines if line)


# --- the local copy ---------------------------------------------------------------------


def store(conn: sqlite3.Connection, messages: Iterable[MailMessage], clock: Clock) -> int:
    """Copy messages into ``mail_messages``; returns how many were new."""
    now = clock.now().isoformat()
    added = 0
    with conn:
        for m in messages:
            cursor = conn.execute(
                "INSERT OR IGNORE INTO mail_messages (id, thread_id, sender, sender_address,"
                " to_addrs, cc_addrs, subject, received_at, snippet, body, html, labels,"
                " headers, direction, synced_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,"
                " ?, ?, ?)",
                (
                    m.id,
                    m.thread_id,
                    m.sender,
                    m.sender_address,
                    json.dumps(list(m.to)),
                    json.dumps(list(m.cc)),
                    m.subject,
                    m.received_at.isoformat(),
                    m.snippet,
                    m.body,
                    m.html,
                    json.dumps(list(m.labels)),
                    json.dumps(m.headers, sort_keys=True),
                    m.direction,
                    now,
                ),
            )
            added += cursor.rowcount
    return added


def sync(
    conn: sqlite3.Connection, backend: MailBackend, clock: Clock, query: str = "", limit: int = 100
) -> int:
    return store(conn, backend.search(query, limit), clock)


def cached(
    conn: sqlite3.Connection,
    *,
    query: str = "",
    direction: str | None = None,
    since: datetime | None = None,
    limit: int = 50,
) -> list[MailMessage]:
    """Messages from the local copy, newest first, matching every word of ``query``."""
    sql = "SELECT * FROM mail_messages WHERE 1 = 1"
    params: list[Any] = []
    for word in query.lower().split():
        sql += " AND lower(sender || ' ' || subject || ' ' || body) LIKE ?"
        params.append(f"%{word}%")
    if direction:
        sql += " AND direction = ?"
        params.append(direction)
    if since:
        sql += " AND received_at >= ?"
        params.append(since.isoformat())
    sql += " ORDER BY received_at DESC LIMIT ?"
    params.append(limit)
    return [_from_row(row) for row in conn.execute(sql, params)]


def cached_one(conn: sqlite3.Connection, message_id: str) -> MailMessage | None:
    row = conn.execute("SELECT * FROM mail_messages WHERE id = ?", (message_id,)).fetchone()
    return _from_row(row) if row else None


def _from_row(row: sqlite3.Row) -> MailMessage:
    return MailMessage(
        id=row["id"],
        thread_id=row["thread_id"],
        sender=row["sender"],
        to=tuple(json.loads(row["to_addrs"])),
        cc=tuple(json.loads(row["cc_addrs"])),
        subject=row["subject"],
        received_at=datetime.fromisoformat(row["received_at"]),
        body=row["body"],
        snippet=row["snippet"],
        html=row["html"],
        labels=tuple(json.loads(row["labels"])),
        headers=json.loads(row["headers"]),
    )


def to_dict(message: MailMessage) -> dict[str, Any]:
    data = asdict(message)
    data["received_at"] = message.received_at.isoformat()
    return data
