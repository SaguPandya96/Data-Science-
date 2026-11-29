"""Chat: reading Slack, and sending Slack or WhatsApp messages the user approved.

Reading copies recent messages from the channels and DMs the user picks into
``chat_messages``, where the agent can search them like mail. Sending only ever happens
from the approval queue (``chat_send``), and only through a platform whose sending is
switched on; otherwise the approved message is written to the outbox folder as a JSON
file, the same way approved email is.

WhatsApp is send-only: the Cloud API delivers incoming messages to a public webhook,
which a local app can't receive, so Appy doesn't read WhatsApp.
"""

from __future__ import annotations

import json
import re
import sqlite3
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from appy.clock import Clock
from appy.connectors.http import HttpClient, HttpError, get_json, send_json

SLACK = "https://slack.com/api"
WHATSAPP = "https://graph.facebook.com/v21.0"
PLATFORMS = ("slack", "whatsapp")
SLACK_TARGET = re.compile(r"^(?:[CDGU][A-Z0-9]{6,}|#[a-z0-9][a-z0-9._-]{0,79})$")
PHONE = re.compile(r"^\+?[1-9]\d{7,14}$")
MAX_TEXT = 4000


@dataclass(frozen=True)
class ChatMessage:
    id: str
    platform: str
    channel: str
    channel_name: str
    sender: str
    text: str
    sent_at: datetime
    thread: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "platform": self.platform,
            "channel": self.channel,
            "channel_name": self.channel_name,
            "sender": self.sender,
            "text": self.text,
            "sent_at": self.sent_at.isoformat(timespec="minutes"),
            "thread": self.thread,
        }


class ChatReader(Protocol):
    name: str

    def recent(self, since: datetime) -> list[ChatMessage]: ...


class ChatSender(Protocol):
    name: str

    def send(self, to: str, text: str, thread: str | None = None) -> str: ...


def check_target(platform: str, to: str) -> str:
    """The recipient, normalised, or a ValueError the model can act on."""
    to = to.strip()
    if platform == "slack":
        if not SLACK_TARGET.match(to):
            raise ValueError("Slack recipients are a channel or user ID (C0123ABCD) or #name")
        return to
    if platform == "whatsapp":
        digits = re.sub(r"[\s().-]", "", to)
        if not PHONE.match(digits):
            raise ValueError("WhatsApp recipients are a phone number with country code")
        return digits.lstrip("+")
    raise ValueError(f"platform must be one of {', '.join(PLATFORMS)}")


class OutboxChat:
    """Writes each approved chat message to a folder. Nothing leaves the machine."""

    name = "outbox"

    def __init__(self, folder: str | Path, platform: str) -> None:
        self.folder = Path(folder).expanduser()
        self.platform = platform

    def send(self, to: str, text: str, thread: str | None = None) -> str:
        self.folder.mkdir(parents=True, exist_ok=True)
        count = len(list(self.folder.glob(f"{self.platform}-*.json"))) + 1
        path = self.folder / f"{self.platform}-{count:04d}.json"
        path.write_text(
            json.dumps(
                {"platform": self.platform, "to": to, "thread": thread, "text": text}, indent=2
            ),
            encoding="utf-8",
        )
        return str(path)


class FakeChat:
    """Reads messages given to it and records sends; for tests and the demo."""

    name = "fake"

    def __init__(self, messages: Iterable[ChatMessage] = ()) -> None:
        self.messages = list(messages)
        self.sent: list[tuple[str, str, str | None]] = []

    @classmethod
    def from_file(cls, path: str | Path) -> FakeChat:
        raw = json.loads(Path(path).expanduser().read_text())
        return cls(
            ChatMessage(
                id=str(item["id"]),
                platform=item.get("platform", "slack"),
                channel=item.get("channel", "C0000000"),
                channel_name=item.get("channel_name", "general"),
                sender=item.get("sender", ""),
                text=item.get("text", ""),
                sent_at=datetime.fromisoformat(item["sent_at"]),
                thread=item.get("thread"),
            )
            for item in raw
        )

    def recent(self, since: datetime) -> list[ChatMessage]:
        return [m for m in self.messages if m.sent_at >= since]

    def send(self, to: str, text: str, thread: str | None = None) -> str:
        self.sent.append((to, text, thread))
        return f"fake:{len(self.sent)}"


class Slack:
    """A Slack user or bot token. Reading needs channels:history, groups:history,
    im:history and users:read; sending needs chat:write."""

    name = "slack"

    def __init__(self, token: str, http: HttpClient, channels: Iterable[str] = ()) -> None:
        self.token = token
        self.http = http
        self.channels = [c.strip() for c in channels if c.strip()]
        self._names: dict[str, str] = {}

    def _call(self, method: str, http_method: str = "GET", **params: Any) -> Any:
        url = f"{SLACK}/{method}"
        if http_method == "GET":
            reply = get_json(self.http, url, params, self.token)
        else:
            reply = send_json(self.http, "POST", url, params, self.token)
        if not reply.get("ok"):
            raise HttpError(200, url, str(reply.get("error", "unknown error")))
        return reply

    def _user(self, user_id: str) -> str:
        if user_id not in self._names:
            try:
                profile = self._call("users.info", user=user_id)["user"]
                self._names[user_id] = profile.get("real_name") or profile.get("name") or user_id
            except HttpError:
                self._names[user_id] = user_id
        return self._names[user_id]

    def _channels(self) -> list[tuple[str, str]]:
        if self.channels:
            found = []
            for channel in self.channels:
                info = self._call("conversations.info", channel=channel)["channel"]
                found.append((channel, info.get("name") or "direct message"))
            return found
        reply = self._call(
            "conversations.list", types="im,mpim,private_channel", exclude_archived="true", limit=50
        )
        return [(c["id"], c.get("name") or "direct message") for c in reply.get("channels", [])]

    def recent(self, since: datetime) -> list[ChatMessage]:
        found = []
        oldest = f"{since.astimezone(UTC).timestamp():.6f}"
        for channel, name in self._channels():
            reply = self._call("conversations.history", channel=channel, oldest=oldest, limit=200)
            for item in reply.get("messages", []):
                if item.get("subtype") in ("channel_join", "channel_leave", "bot_message"):
                    continue
                found.append(
                    ChatMessage(
                        id=f"{channel}:{item['ts']}",
                        platform="slack",
                        channel=channel,
                        channel_name=name,
                        sender=self._user(item.get("user", "")) if item.get("user") else "",
                        text=item.get("text", ""),
                        sent_at=datetime.fromtimestamp(float(item["ts"]), UTC)
                        .astimezone()
                        .replace(tzinfo=None),
                        thread=item.get("thread_ts"),
                    )
                )
        return found

    def send(self, to: str, text: str, thread: str | None = None) -> str:
        channel = to
        if to.startswith("U"):  # a person: open (or reuse) the DM first
            channel = self._call("conversations.open", "POST", users=to)["channel"]["id"]
        payload: dict[str, Any] = {"channel": channel, "text": text}
        if thread:
            payload["thread_ts"] = thread
        reply = self._call("chat.postMessage", "POST", **payload)
        return f"slack:{reply.get('channel', channel)}:{reply.get('ts', '')}"


class WhatsApp:
    """The WhatsApp Business Cloud API. Send-only; see the module notes."""

    name = "whatsapp"

    def __init__(self, token: str, phone_id: str, http: HttpClient) -> None:
        self.token = token
        self.url = f"{WHATSAPP}/{phone_id}/messages"
        self.http = http

    def send(self, to: str, text: str, thread: str | None = None) -> str:
        payload: dict[str, Any] = {
            "messaging_product": "whatsapp",
            "to": to,
            "type": "text",
            "text": {"body": text, "preview_url": False},
        }
        if thread:
            payload["context"] = {"message_id": thread}
        reply = send_json(self.http, "POST", self.url, payload, self.token)
        return f"whatsapp:{(reply.get('messages') or [{}])[0].get('id', '')}"


# --- the local copy ----------------------------------------------------------------------


def store(conn: sqlite3.Connection, messages: Iterable[ChatMessage], clock: Clock) -> int:
    added = 0
    with conn:
        for m in messages:
            cursor = conn.execute(
                "INSERT OR IGNORE INTO chat_messages (id, platform, channel, channel_name, sender,"
                " text, sent_at, thread, synced_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    m.id,
                    m.platform,
                    m.channel,
                    m.channel_name,
                    m.sender,
                    m.text,
                    m.sent_at.isoformat(),
                    m.thread,
                    clock.now().isoformat(),
                ),
            )
            added += cursor.rowcount
    return added


def cached(
    conn: sqlite3.Connection, query: str = "", since: datetime | None = None, limit: int = 30
) -> list[ChatMessage]:
    sql = "SELECT * FROM chat_messages WHERE 1 = 1"
    params: list[Any] = []
    for word in query.lower().split():
        sql += " AND lower(sender || ' ' || channel_name || ' ' || text) LIKE ?"
        params.append(f"%{word}%")
    if since:
        sql += " AND sent_at >= ?"
        params.append(since.isoformat())
    sql += " ORDER BY sent_at DESC LIMIT ?"
    params.append(limit)
    return [
        ChatMessage(
            r["id"],
            r["platform"],
            r["channel"],
            r["channel_name"],
            r["sender"],
            r["text"],
            datetime.fromisoformat(r["sent_at"]),
            r["thread"],
        )
        for r in conn.execute(sql, params)
    ]
