"""Tools for chat: read recent Slack messages, and ask to send Slack or WhatsApp messages.

Sending is outward: ``chat_send`` only queues an approval, and the message goes out when
the user approves it, through the platform if its sending is switched on and to the
outbox folder otherwise.
"""

from __future__ import annotations

import sqlite3
from datetime import timedelta
from typing import Any

from appy.approvals import Action, register_action
from appy.clock import Clock
from appy.connectors import Services
from appy.connectors.chat import MAX_TEXT, PLATFORMS, cached, check_target, store
from appy.connectors.http import HttpError
from appy.tools.registry import Tool, ToolContext, ToolError, require_text
from appy.tools.untrusted import untrusted

NAMES = {"slack": "Slack", "whatsapp": "WhatsApp"}


def _sync(ctx: ToolContext, args: dict[str, Any]) -> dict[str, int]:
    if ctx.services.chat is None:
        raise ToolError("Slack is not connected; appy connections shows how")
    hours = max(1, min(int(args.get("hours", 48)), 24 * 14))
    try:
        found = ctx.services.chat.recent(ctx.clock.now() - timedelta(hours=hours))
    except HttpError as error:
        raise ToolError(f"Slack said: {error}") from None
    return {"added": store(ctx.conn, found, ctx.clock), "seen": len(found)}


def _search(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
    limit = max(1, min(int(args.get("limit", 20)), 50))
    found = cached(ctx.conn, str(args.get("query", "")), limit=limit)
    return untrusted("messages", [m.as_dict() for m in found])


def _send(ctx: ToolContext, args: dict[str, Any]) -> None:
    raise AssertionError("chat_send runs through appy.approvals")


def message_from(payload: dict[str, Any]) -> tuple[str, str, str, str | None]:
    platform = str(payload.get("platform", ""))
    try:
        to = check_target(platform, str(payload.get("to", "")))
    except ValueError as error:
        raise ToolError(str(error)) from None
    text = require_text(payload.get("text"), "text", limit=MAX_TEXT)
    thread = payload.get("thread")
    return platform, to, text, str(thread) if thread else None


def _describe(conn: sqlite3.Connection, payload: dict[str, Any]) -> str:
    platform, to, text, thread = message_from(payload)
    where = f"{NAMES[platform]} message to {to}" + (" (in thread)" if thread else "")
    preview = text if len(text) <= 120 else text[:117] + "..."
    return f"Send {where}: {preview!r}"


def _execute(
    conn: sqlite3.Connection, payload: dict[str, Any], services: Services, clock: Clock
) -> str:
    try:
        platform, to, text, thread = message_from(payload)
    except ToolError as error:
        raise ValueError(str(error)) from None
    sender = services.chat_senders[platform]
    receipt = sender.send(to, text, thread)
    if sender.name == "outbox":
        return f"written to {receipt} (sending through {NAMES[platform]} is off)"
    return f"sent through {NAMES[platform]} ({receipt})"


register_action(
    "chat_send",
    Action(
        _describe,
        _execute,
        target=lambda p: (p.get("platform"), p.get("to"), p.get("text")),
    ),
)


def chat_tools() -> list[Tool]:
    return [
        Tool(
            "chat_sync",
            "Copy recent Slack messages (last `hours` hours) from the channels the user "
            "connected into Appy.",
            {"hours": {"type": "integer", "minimum": 1, "maximum": 336}},
            (),
            "write",
            _sync,
        ),
        Tool(
            "chat_search",
            "Search the synced Slack messages, newest first.",
            {
                "query": {"type": "string"},
                "limit": {"type": "integer", "minimum": 1, "maximum": 50},
            },
            (),
            "read",
            _search,
        ),
        Tool(
            "chat_send",
            "Ask to send a Slack or WhatsApp message for the user. This queues it for their "
            "approval; nothing is sent until they approve. Slack `to` is a channel or user "
            "ID from chat_search (or #channel); WhatsApp `to` is a phone number with country "
            "code. `thread` replies in a Slack thread.",
            {
                "platform": {"type": "string", "enum": list(PLATFORMS)},
                "to": {"type": "string"},
                "text": {"type": "string"},
                "thread": {"type": "string"},
            },
            ("platform", "to", "text"),
            "outward",
            _send,
        ),
    ]
