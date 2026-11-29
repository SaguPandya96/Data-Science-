"""The approval queue: the only way an outward action ever happens.

The agent can ask; only the user, through the CLI or the web app, can approve. Each kind of
outward action registers an ``Action`` here: how to describe it to the user before they
decide, and how to carry it out once they approve. Approved email goes to the configured
``Mailer``: by default a folder of .eml files, so nothing leaves the machine until the user
turns on real sending (see docs/CONNECTORS.md).
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable
from dataclasses import dataclass
from email.message import EmailMessage
from pathlib import Path
from typing import Any

from appy.clock import Clock
from appy.connectors import Services
from appy.connectors.chat import OutboxChat
from appy.connectors.mail import OutboxMailer
from appy.tools.registry import ToolContext, ToolError


@dataclass(frozen=True)
class Approval:
    id: int
    action: str
    summary: str
    payload: dict[str, Any]
    status: str
    created_at: str
    result: str | None


@dataclass(frozen=True)
class Action:
    """One kind of outward action.

    ``describe`` runs when the agent asks and raises ``ToolError`` if the request is not
    valid, so the model can fix it. ``execute`` runs only after the user approves; it
    raises ``ValueError`` to refuse, and returns a short record of what was done.
    """

    describe: Callable[[sqlite3.Connection, dict[str, Any]], str]
    execute: Callable[[sqlite3.Connection, dict[str, Any], Services, Clock], str]
    # The part of the payload that identifies the target, so one target is queued once.
    target: Callable[[dict[str, Any]], Any] | None = None


ACTIONS: dict[str, Action] = {}


def register_action(name: str, action: Action) -> None:
    ACTIONS[name] = action


def _handler(action: str) -> Action | None:
    # Feature modules register their actions when imported; the catalog imports them all.
    import appy.tools.catalog  # noqa: F401

    return ACTIONS.get(action)


def request_approval(ctx: ToolContext, action: str, payload: dict[str, Any]) -> int:
    handler = _handler(action)
    if handler is None:
        raise ToolError(f"no approval flow for {action}")
    summary = handler.describe(ctx.conn, payload)
    if handler.target is not None:
        waiting = _pending_for(ctx.conn, action, handler.target, payload)
        if waiting is not None:
            raise ToolError(
                f"that is already waiting for approval #{waiting}; tell the user it is waiting"
            )
    with ctx.conn:
        cursor = ctx.conn.execute(
            "INSERT INTO approvals (action, summary, payload, created_at) VALUES (?, ?, ?, ?)",
            (action, summary, json.dumps(payload, sort_keys=True), ctx.clock.now().isoformat()),
        )
    return int(cursor.lastrowid or 0)


def _pending_for(
    conn: sqlite3.Connection,
    action: str,
    target: Callable[[dict[str, Any]], Any],
    payload: dict[str, Any],
) -> int | None:
    """The id of a pending approval of the same action on the same target, if any."""
    wanted = target(payload)
    for row in conn.execute(
        "SELECT id, payload FROM approvals WHERE status = 'pending' AND action = ?", (action,)
    ):
        if target(json.loads(row["payload"])) == wanted:
            return int(row["id"])
    return None


def _row(row: sqlite3.Row) -> Approval:
    return Approval(
        id=row["id"],
        action=row["action"],
        summary=row["summary"],
        payload=json.loads(row["payload"]),
        status=row["status"],
        created_at=row["created_at"],
        result=row["result"],
    )


def pending(conn: sqlite3.Connection) -> list[Approval]:
    rows = conn.execute("SELECT * FROM approvals WHERE status = 'pending' ORDER BY id")
    return [_row(r) for r in rows]


def recent(conn: sqlite3.Connection, limit: int = 20) -> list[Approval]:
    """Decided approvals, newest first."""
    rows = conn.execute(
        "SELECT * FROM approvals WHERE status != 'pending' ORDER BY decided_at DESC, id DESC"
        " LIMIT ?",
        (limit,),
    )
    return [_row(r) for r in rows]


def get(conn: sqlite3.Connection, approval_id: int) -> Approval:
    row = conn.execute("SELECT * FROM approvals WHERE id = ?", (approval_id,)).fetchone()
    if row is None:
        raise KeyError(f"no approval with id {approval_id}")
    return _row(row)


def approve(
    conn: sqlite3.Connection,
    approval_id: int,
    clock: Clock,
    outbox: Path | None = None,
    *,
    services: Services | None = None,
) -> Approval:
    """Carry out a pending action the user has approved.

    ``services`` says where it goes; without it, email is written to ``outbox``.
    """
    approval = get(conn, approval_id)
    if approval.status != "pending":
        raise ValueError(f"approval {approval_id} is already {approval.status}")
    handler = _handler(approval.action)
    if handler is None:
        raise ValueError(f"cannot execute {approval.action}")
    if services is None:
        if outbox is None:
            raise ValueError("say where approved email goes: pass outbox or services")
        services = Services(
            mailer=OutboxMailer(outbox),
            chat_senders={p: OutboxChat(outbox, p) for p in ("slack", "whatsapp")},
        )
    result = handler.execute(conn, approval.payload, services, clock)
    with conn:
        conn.execute(
            "UPDATE approvals SET status = 'executed', decided_at = ?, result = ? WHERE id = ?",
            (clock.now().isoformat(), result, approval_id),
        )
    return get(conn, approval_id)


def reject(conn: sqlite3.Connection, approval_id: int, clock: Clock) -> Approval:
    approval = get(conn, approval_id)
    if approval.status != "pending":
        raise ValueError(f"approval {approval_id} is already {approval.status}")
    with conn:
        conn.execute(
            "UPDATE approvals SET status = 'rejected', decided_at = ? WHERE id = ?",
            (clock.now().isoformat(), approval_id),
        )
    return get(conn, approval_id)


# --- email ------------------------------------------------------------------------------


def _draft(conn: sqlite3.Connection, draft_id: Any) -> sqlite3.Row | None:
    row: sqlite3.Row | None = conn.execute(
        "SELECT * FROM drafts WHERE id = ?", (draft_id,)
    ).fetchone()
    return row


def _describe_email(conn: sqlite3.Connection, payload: dict[str, Any]) -> str:
    draft = _draft(conn, payload.get("draft_id"))
    if draft is None:
        raise ToolError(f"no draft with id {payload.get('draft_id')}; write one first")
    if draft["status"] != "draft":
        raise ToolError(f"draft {draft['id']} is already {draft['status']}")
    return f"Send email to {draft['to_addr']}: {draft['subject']!r}"


def email_message(conn: sqlite3.Connection, draft: sqlite3.Row) -> tuple[EmailMessage, str | None]:
    """The email a draft becomes, and the thread it replies in, if any."""
    message = EmailMessage()
    message["To"] = draft["to_addr"]
    message["Subject"] = draft["subject"]
    message["X-Appy-Draft"] = str(draft["id"])
    thread_id = None
    reply = conn.execute(
        "SELECT t.thread_id, m.headers FROM draft_threads t"
        " LEFT JOIN mail_messages m ON m.id = t.message_id WHERE t.draft_id = ?",
        (draft["id"],),
    ).fetchone()
    if reply is not None:
        thread_id = reply["thread_id"]
        original = json.loads(reply["headers"] or "{}").get("message-id")
        if original:
            message["In-Reply-To"] = original
            message["References"] = original
    message.set_content(draft["body"])
    return message, thread_id


def _send_email(
    conn: sqlite3.Connection, payload: dict[str, Any], services: Services, clock: Clock
) -> str:
    draft = _draft(conn, payload["draft_id"])
    # Checked again here, not only when the send was queued: a database written by an
    # older version can hold two pending sends for one draft, and only one may go out.
    if draft is None:
        raise ValueError(f"the approval points to draft {payload['draft_id']}, which is gone")
    if draft["status"] != "draft":
        raise ValueError(f"draft {draft['id']} is already {draft['status']}; not sending it again")
    message, thread_id = email_message(conn, draft)
    # Marked sent before the send, in the same transaction that fails if the send fails, so
    # a crash between the two can never leave a sent email that looks unsent.
    with conn:
        conn.execute("UPDATE drafts SET status = 'sent' WHERE id = ?", (draft["id"],))
        return services.mailer.send(message, thread_id)


register_action(
    "email_send",
    Action(_describe_email, _send_email, target=lambda payload: payload.get("draft_id")),
)
