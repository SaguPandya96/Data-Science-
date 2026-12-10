"""The JSON API behind the web app.

Every route is a plain function of the request: ``Api.handle(method, path, query, body)``
returns a status and a JSON value, so the whole API is tested without a socket. The
server in ``appy.web.server`` adds HTTP, the security checks and the static files.

Two connections are kept: one for the API, used under a lock, and one owned by the chat
agent, so a slow model reply never holds up the rest of the app.
"""

from __future__ import annotations

import re
import sqlite3
import threading
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

from appy import approvals, followups, knowledge, prefs, receipts, style, travel, triage
from appy.briefing import build_brief
from appy.clock import Clock, SystemClock
from appy.connectors import Services
from appy.connectors import chat as chat_store
from appy.connectors.mail import cached_one
from appy.db import connect
from appy.memory.store import MemoryStore
from appy.model import Model
from appy.scheduling import suggest_slots
from appy.tools.followup_tools import my_addresses
from appy.tools.registry import ToolContext
from appy.tools.triage_tools import run_triage
from appy.weekly import build_review

MAX_CHAT = 8000
MAX_CHAT_SESSIONS = 4  # conversations kept per user; the oldest is dropped
GROQ_KEY = re.compile(r"^[A-Za-z0-9_-]{20,200}$")


class ApiError(Exception):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status


@dataclass
class Route:
    method: str
    pattern: re.Pattern[str]
    handler: Callable[..., Any]


def _iso(value: datetime | None) -> str | None:
    return value.isoformat(timespec="minutes") if value else None


class Api:
    def __init__(
        self,
        db: str | Path,
        *,
        clock: Clock | None = None,
        services: Services | None = None,
        model_factory: Callable[[], Model] | None = None,
        key_model: Callable[[str], Model] | None = None,
    ) -> None:
        """``key_model`` is for the test server: each chat request brings the user's own
        Groq key, which builds the model for that one turn and is never stored."""
        self.db = str(db)
        self.clock = clock or SystemClock()
        self.services = services or Services()
        self.model_factory = model_factory
        self.key_model = key_model
        self.conn = connect(self.db)
        self.lock = threading.Lock()
        self.chat_lock = threading.Lock()
        self._chat_conn: sqlite3.Connection | None = None
        self._agents: dict[str, Any] = {}
        self.routes: list[Route] = []
        table: list[tuple[str, str, Callable[..., Any]]] = [
            ("GET", r"/api/overview", self.overview),
            ("GET", r"/api/approvals", self.list_approvals),
            ("POST", r"/api/approvals/(\d+)/approve", self.approve),
            ("POST", r"/api/approvals/(\d+)/reject", self.reject),
            ("POST", r"/api/drafts/(\d+)", self.edit_draft),
            ("GET", r"/api/inbox", self.inbox),
            ("GET", r"/api/messages/([^/]+)", self.message),
            ("POST", r"/api/messages/([^/]+)/label", self.label),
            ("GET", r"/api/followups", self.followups_view),
            ("POST", r"/api/commitments", self.add_commitment),
            ("POST", r"/api/commitments/(\d+)/(done|dropped)", self.close_commitment),
            ("POST", r"/api/reminders", self.add_reminder),
            ("POST", r"/api/reminders/(\d+)/done", self.finish_reminder),
            ("POST", r"/api/tasks", self.add_task),
            ("POST", r"/api/tasks/(\d+)/done", self.finish_task),
            ("GET", r"/api/calendar", self.calendar),
            ("GET", r"/api/week", self.week),
            ("GET", r"/api/expenses", self.expenses),
            ("GET", r"/api/trips", self.trips),
            ("GET", r"/api/chats", self.chats),
            ("GET", r"/api/search", self.search),
            ("GET", r"/api/settings", self.settings),
            ("POST", r"/api/settings", self.change_setting),
            ("GET", r"/api/memories", self.memories),
            ("POST", r"/api/memories/(\d+)/forget", self.forget),
            ("POST", r"/api/refresh", self.refresh),
            ("POST", r"/api/chat", self.chat),
        ]
        for method, path, handler in table:
            self.routes.append(Route(method, re.compile(f"^{path}$"), handler))

    # --- plumbing ------------------------------------------------------------------------

    def handle(
        self, method: str, path: str, query: dict[str, str], body: dict[str, Any] | None
    ) -> tuple[int, Any]:
        allowed = False
        for route in self.routes:
            match = route.pattern.match(path)
            if not match:
                continue
            allowed = True
            if route.method != method:
                continue
            try:
                if route.handler == self.chat:  # its own connection and lock
                    return 200, route.handler(*match.groups(), query=query, body=body or {})
                with self.lock:
                    return 200, route.handler(*match.groups(), query=query, body=body or {})
            except ApiError as error:
                return error.status, {"error": str(error)}
            except KeyError as error:
                return 404, {"error": str(error.args[0]) if error.args else "not found"}
            except ValueError as error:
                return 400, {"error": str(error)}
        if allowed:
            return 405, {"error": f"{method} is not allowed here"}
        return 404, {"error": f"no such page: {path}"}

    def _ctx(self) -> ToolContext:
        return ToolContext(
            self.conn, self.clock, MemoryStore(self.conn, self.clock), "web", services=self.services
        )

    @staticmethod
    def _text(body: dict[str, Any], key: str, limit: int = 2000) -> str:
        value = body.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ApiError(400, f"{key} is required")
        if len(value) > limit:
            raise ApiError(400, f"{key} is longer than {limit} characters")
        return value.strip()

    # --- today ---------------------------------------------------------------------------

    def overview(self, *, query: dict[str, str], body: dict[str, Any]) -> dict[str, Any]:
        brief = build_brief(self._ctx())
        now = self.clock.now()
        return {
            "now": _iso(now),
            "greeting": "Good morning"
            if now.hour < 12
            else ("Good afternoon" if now.hour < 18 else "Good evening"),
            "events": brief.events,
            "conflicts": [list(pair) for pair in brief.conflicts],
            "overdue": brief.overdue,
            "due_today": brief.due_today,
            "milestones": brief.milestones_soon,
            "stale_goals": [{"id": g["id"], "title": g["title"]} for g in brief.stale_goals],
            "nudges": [self._nudge(n) for n in brief.nudges],
            "inbox": brief.inbox,
            "approvals": len(brief.pending_approvals),
            "empty": brief.empty,
        }

    @staticmethod
    def _nudge(n: followups.Nudge) -> dict[str, Any]:
        return {
            "kind": n.kind,
            "text": n.text,
            "due": _iso(n.due),
            "commitment_id": n.commitment_id,
            "reminder_id": n.reminder_id,
        }

    # --- approvals -----------------------------------------------------------------------

    def _approval(self, item: approvals.Approval) -> dict[str, Any]:
        data: dict[str, Any] = {
            "id": item.id,
            "action": item.action,
            "summary": item.summary,
            "status": item.status,
            "created_at": item.created_at,
            "result": item.result,
        }
        payload = item.payload
        if item.action == "email_send":
            draft = self.conn.execute(
                "SELECT * FROM drafts WHERE id = ?", (payload.get("draft_id"),)
            ).fetchone()
            if draft is not None:
                reply = self.conn.execute(
                    "SELECT m.subject, m.sender FROM draft_threads t JOIN mail_messages m"
                    " ON m.id = t.message_id WHERE t.draft_id = ?",
                    (draft["id"],),
                ).fetchone()
                edited = self.conn.execute(
                    "SELECT COUNT(*) FROM draft_edits WHERE draft_id = ?", (draft["id"],)
                ).fetchone()[0]
                data["email"] = {
                    "draft_id": draft["id"],
                    "to": draft["to_addr"],
                    "subject": draft["subject"],
                    "body": draft["body"],
                    "in_reply_to": dict(reply) if reply else None,
                    "edited": bool(edited),
                    "editable": draft["status"] == "draft",
                }
        elif item.action == "chat_send":
            data["chat"] = {k: payload.get(k) for k in ("platform", "to", "text", "thread")}
        elif item.action == "calendar_invite":
            data["invite"] = {
                k: payload.get(k)
                for k in ("title", "start", "end", "attendees", "location", "notes")
            }
        return data

    def list_approvals(self, *, query: dict[str, str], body: dict[str, Any]) -> dict[str, Any]:
        return {
            "pending": [self._approval(a) for a in approvals.pending(self.conn)],
            "recent": [self._approval(a) for a in approvals.recent(self.conn, limit=10)],
            "sending": {
                "email": self.services.mailer.name,
                **{p: s.name for p, s in self.services.chat_senders.items()},
                "calendar": self.services.calendar.name if self.services.calendar else "local",
            },
        }

    def approve(
        self, approval_id: str, *, query: dict[str, str], body: dict[str, Any]
    ) -> dict[str, Any]:
        done = approvals.approve(self.conn, int(approval_id), self.clock, services=self.services)
        return self._approval(done)

    def reject(
        self, approval_id: str, *, query: dict[str, str], body: dict[str, Any]
    ) -> dict[str, Any]:
        return self._approval(approvals.reject(self.conn, int(approval_id), self.clock))

    def edit_draft(
        self, draft_id: str, *, query: dict[str, str], body: dict[str, Any]
    ) -> dict[str, Any]:
        subject = body.get("subject")
        changed = style.record_edit(
            self.conn,
            int(draft_id),
            self._text(body, "body", limit=20000),
            self.clock.now(),
            subject=self._text(body, "subject", limit=300) if subject else None,
        )
        return {"draft_id": int(draft_id), "changed": changed}

    # --- inbox ---------------------------------------------------------------------------

    def inbox(self, *, query: dict[str, str], body: dict[str, Any]) -> dict[str, Any]:
        days = max(1, min(int(query.get("days", "7")), 60))
        items = run_triage(self._ctx(), days=days)
        return {
            "counts": triage.counts(items),
            "messages": [
                {
                    "id": t.message.id,
                    "sender": t.message.sender,
                    "subject": t.message.subject,
                    "snippet": (t.message.snippet or t.message.body)[:200],
                    "received_at": _iso(t.message.received_at),
                    "label": t.label,
                    "reason": t.reason,
                }
                for t in items
            ],
            "connected": self.services.mail is not None,
        }

    def message(
        self, message_id: str, *, query: dict[str, str], body: dict[str, Any]
    ) -> dict[str, Any]:
        found = cached_one(self.conn, message_id)
        if found is None:
            raise KeyError(f"no synced message {message_id}")
        return {
            "id": found.id,
            "sender": found.sender,
            "to": list(found.to),
            "cc": list(found.cc),
            "subject": found.subject,
            "received_at": _iso(found.received_at),
            "body": found.body[:20000],
        }

    def label(
        self, message_id: str, *, query: dict[str, str], body: dict[str, Any]
    ) -> dict[str, str]:
        applied = triage.set_label(
            self.conn,
            message_id,
            self._text(body, "label", 20),
            self.clock.now(),
            for_sender=bool(body.get("sender")),
        )
        return {"applied_to": applied}

    # --- to-dos, promises and reminders --------------------------------------------------

    def followups_view(self, *, query: dict[str, str], body: dict[str, Any]) -> dict[str, Any]:
        now = self.clock.now()
        return {
            "i_owe": [c.as_dict() for c in followups.open_commitments(self.conn, "i_owe")],
            "waiting_on": [
                c.as_dict() for c in followups.open_commitments(self.conn, "owed_to_me")
            ],
            "reminders": [
                {
                    "id": r["id"],
                    "text": r["text"],
                    "at": r["remind_at"][:16],
                    "due": r["remind_at"] <= now.isoformat(),
                }
                for r in followups.pending_reminders(self.conn)
            ],
            "tasks": [
                dict(r)
                for r in self.conn.execute(
                    "SELECT id, title, due, priority FROM tasks WHERE status = 'open'"
                    " ORDER BY due IS NULL, due, priority"
                )
            ],
            "nudges": [self._nudge(n) for n in followups.nudges(self.conn, now)],
        }

    def _when(self, value: Any, field: str) -> datetime | None:
        from appy.dates import parse_due

        if value in (None, ""):
            return None
        text = str(value).strip()
        try:
            return datetime.fromisoformat(text)
        except ValueError:
            now = self.clock.now()
            found = parse_due(text, now) or parse_due(f"by {text}", now)
            if found is None:
                raise ApiError(
                    400,
                    f'I couldn\'t read "{text}" as a date. Try "friday 3pm" or 2026-12-03 14:00.',
                ) from None
            return found

    def add_commitment(self, *, query: dict[str, str], body: dict[str, Any]) -> dict[str, Any]:
        direction = body.get("direction", "i_owe")
        new_id = followups.add(
            self.conn,
            str(direction),
            self._text(body, "person", 120),
            self._text(body, "what", 500),
            self.clock.now(),
            due=self._when(body.get("due"), "due"),
        )
        return {"id": new_id}

    def close_commitment(
        self, commitment_id: str, status: str, *, query: dict[str, str], body: dict[str, Any]
    ) -> dict[str, str]:
        followups.resolve(self.conn, int(commitment_id), self.clock.now(), status)
        return {"status": status}

    def add_reminder(self, *, query: dict[str, str], body: dict[str, Any]) -> dict[str, Any]:
        when = self._when(body.get("at"), "at")
        if when is None:
            raise ApiError(400, "at is required")
        new_id = followups.add_reminder(
            self.conn, self._text(body, "text", 300), when, self.clock.now()
        )
        return {"id": new_id, "at": _iso(when)}

    def finish_reminder(
        self, reminder_id: str, *, query: dict[str, str], body: dict[str, Any]
    ) -> dict[str, str]:
        followups.finish_reminder(self.conn, int(reminder_id), self.clock.now())
        return {"status": "done"}

    def add_task(self, *, query: dict[str, str], body: dict[str, Any]) -> dict[str, Any]:
        due = self._when(body.get("due"), "due")
        with self.conn:
            cursor = self.conn.execute(
                "INSERT INTO tasks (title, due, priority, created_at) VALUES (?, ?, ?, ?)",
                (
                    self._text(body, "title", 300),
                    due.isoformat(timespec="minutes") if due else None,
                    max(1, min(int(body.get("priority", 2)), 3)),
                    self.clock.now().isoformat(),
                ),
            )
        return {"id": cursor.lastrowid}

    def finish_task(
        self, task_id: str, *, query: dict[str, str], body: dict[str, Any]
    ) -> dict[str, str]:
        with self.conn:
            changed = self.conn.execute(
                "UPDATE tasks SET status = 'done', completed_at = ?"
                " WHERE id = ? AND status = 'open'",
                (self.clock.now().isoformat(), int(task_id)),
            ).rowcount
        if not changed:
            raise KeyError(f"no open task #{task_id}")
        return {"status": "done"}

    # --- calendar, week, money, trips ----------------------------------------------------

    def calendar(self, *, query: dict[str, str], body: dict[str, Any]) -> dict[str, Any]:
        now = self.clock.now()
        days = max(1, min(int(query.get("days", "7")), 31))
        start = now.replace(hour=0, minute=0, second=0, microsecond=0)
        rows = self.conn.execute(
            "SELECT id, title, start, end, location FROM events WHERE start < ? AND end > ?"
            " ORDER BY start",
            ((start + timedelta(days=days)).isoformat(), start.isoformat()),
        ).fetchall()
        by_day: dict[str, list[dict[str, Any]]] = {}
        for i in range(days):
            by_day[(start + timedelta(days=i)).date().isoformat()] = []
        for row in rows:
            key = row["start"][:10]
            if key in by_day:
                by_day[key].append(dict(row))
        minutes = max(15, min(int(query.get("minutes", "30")), 240))
        slots = suggest_slots(
            self.conn,
            now,
            timedelta(minutes=minutes),
            work_start=prefs.get_int(self.conn, "work_start_hour"),
            work_end=prefs.get_int(self.conn, "work_end_hour"),
            buffer=timedelta(minutes=prefs.get_int(self.conn, "meeting_buffer_minutes")),
            count=4,
        )
        return {
            "days": [{"date": d, "events": e} for d, e in by_day.items()],
            "slots": [s.as_dict() for s in slots],
            "minutes": minutes,
            "connected": self.services.calendar.name if self.services.calendar else None,
        }

    def week(self, *, query: dict[str, str], body: dict[str, Any]) -> dict[str, Any]:
        return build_review(self.conn, self.clock.now()).as_dict()

    def expenses(self, *, query: dict[str, str], body: dict[str, Any]) -> dict[str, Any]:
        month = query.get("month") or self.clock.now().strftime("%Y-%m")
        if not re.match(r"^\d{4}-(0[1-9]|1[0-2])$", month):
            raise ApiError(400, "month must look like 2026-10")
        first = date.fromisoformat(f"{month}-01")
        previous = (first - timedelta(days=1)).strftime("%Y-%m")
        return {
            "summary": receipts.summary(self.conn, month),
            "previous": receipts.summary(self.conn, previous),
            "items": receipts.listing(self.conn, month, limit=200),
        }

    def trips(self, *, query: dict[str, str], body: dict[str, Any]) -> dict[str, Any]:
        return {"trips": [t.as_dict() for t in travel.trips(self.conn, self.clock.now())]}

    def chats(self, *, query: dict[str, str], body: dict[str, Any]) -> dict[str, Any]:
        found = chat_store.cached(self.conn, query.get("q", ""), limit=50)
        return {
            "messages": [m.as_dict() for m in found],
            "connected": self.services.chat is not None,
        }

    def search(self, *, query: dict[str, str], body: dict[str, Any]) -> dict[str, Any]:
        q = query.get("q", "").strip()
        return {"passages": [p.as_dict() for p in knowledge.search(self.conn, q, 8)] if q else []}

    # --- settings and memory -------------------------------------------------------------

    def settings(self, *, query: dict[str, str], body: dict[str, Any]) -> dict[str, Any]:
        return {
            "connections": [c.__dict__ for c in self.services.status()],
            # `appy web` passes a model only when chat can work: a key, or a local model.
            "chat_ready": bool(self.model_factory or self.key_model),
            # On the test server each user brings their own Groq key (kept in their browser).
            "own_key": self.key_model is not None,
            "prefs": prefs.all_values(self.conn),
            "style": style.profile(self.conn).as_dict(),
            "documents": knowledge.stats(self.conn),
            "memories": len(MemoryStore(self.conn, self.clock).all()),
        }

    def change_setting(self, *, query: dict[str, str], body: dict[str, Any]) -> dict[str, str]:
        key = self._text(body, "key", 60)
        value = str(body.get("value", "")).strip()
        numeric = key.endswith(("_hour", "_minutes"))
        if numeric and (not value.isdigit() or int(value) > (24 if key.endswith("_hour") else 240)):
            raise ApiError(400, f"{key} must be a whole number")
        prefs.set_value(self.conn, key, value)
        return {"key": key, "value": prefs.get(self.conn, key)}

    def memories(self, *, query: dict[str, str], body: dict[str, Any]) -> dict[str, Any]:
        return {
            "memories": [
                {
                    "id": m.id,
                    "kind": m.kind,
                    "key": m.key,
                    "text": m.text,
                    "created_at": _iso(m.created_at),
                }
                for m in MemoryStore(self.conn, self.clock).all()
            ]
        }

    def forget(
        self, memory_id: str, *, query: dict[str, str], body: dict[str, Any]
    ) -> dict[str, str]:
        MemoryStore(self.conn, self.clock).forget(int(memory_id))
        return {"status": "forgotten"}

    def refresh(self, *, query: dict[str, str], body: dict[str, Any]) -> dict[str, Any]:
        """Sync what is connected, then read the mail again for promises, receipts, trips."""
        from appy.connectors.calendar import sync as calendar_sync
        from appy.connectors.mail import sync as mail_sync

        now = self.clock.now()
        done: dict[str, Any] = {}
        problems: list[str] = []
        steps: list[tuple[str, Callable[[], Any]]] = []
        if self.services.mail is not None:
            mail = self.services.mail
            steps.append(
                ("mail", lambda: mail_sync(self.conn, mail, self.clock, "newer_than:14d", 200))
            )
        if self.services.calendar is not None:
            cal = self.services.calendar
            steps.append(
                (
                    "calendar",
                    lambda: calendar_sync(
                        self.conn, cal, now - timedelta(days=1), now + timedelta(days=14)
                    ),
                )
            )
        if self.services.chat is not None:
            reader = self.services.chat
            steps.append(
                (
                    "chat",
                    lambda: chat_store.store(
                        self.conn, reader.recent(now - timedelta(hours=48)), self.clock
                    ),
                )
            )
        for backend in self.services.docs:
            steps.append((backend.name, self._docs_step(backend, now)))
        steps += [
            ("commitments", lambda: followups.scan_mail(self.conn, my_addresses(self._ctx()), now)),
            ("receipts", lambda: receipts.scan(self.conn, now)),
            ("trips", lambda: travel.scan(self.conn, now)),
        ]
        for name, step in steps:
            try:
                done[name] = step()
            except Exception as error:  # one broken connection shouldn't stop the rest
                problems.append(f"{name}: {str(error)[:200]}")
        return {"done": done, "problems": problems}

    def _docs_step(self, backend: Any, now: datetime) -> Callable[[], Any]:
        def step() -> Any:
            return knowledge.sync(self.conn, backend, now)

        return step

    # --- chat ----------------------------------------------------------------------------

    def chat(self, *, query: dict[str, str], body: dict[str, Any]) -> dict[str, Any]:
        from appy.agent import Agent

        model: Model | None = None
        if self.key_model is not None:
            key = str(body.get("groq_key") or "").strip()
            if not key:
                raise ApiError(400, "Add your free Groq key in Settings to chat.")
            if not GROQ_KEY.match(key):
                raise ApiError(400, "That doesn't look like a Groq key. Copy it again from Groq.")
            model = self.key_model(key)
        elif self.model_factory is None:
            raise ApiError(
                503,
                "Chat needs a model: set ANTHROPIC_API_KEY, or restart with "
                "`appy web --provider groq` (free key) or `--provider ollama` (local).",
            )
        message = self._text(body, "message", MAX_CHAT)
        session = str(body.get("session") or "web")[:40]
        with self.chat_lock:
            if self._chat_conn is None:
                self._chat_conn = connect(self.db)
            agent = self._agents.pop(session, None)  # re-added below, as the newest
            if agent is None:
                agent = Agent(
                    self._chat_conn,
                    model or self.model_factory(),  # type: ignore[misc]
                    self.clock,
                    services=self.services,
                )
            elif model is not None:
                agent.model = model
            self._agents[session] = agent
            while len(self._agents) > MAX_CHAT_SESSIONS:
                del self._agents[next(iter(self._agents))]
            start = len(agent.messages)
            try:
                turn = agent.send(message)
            except Exception as error:
                del agent.messages[start:]  # keep the history valid for the next message
                reason = str(error)[:300]
                if self.key_model is not None:
                    reason = reason.replace("GROQ_API_KEY", "your Groq key in Settings")
                raise ApiError(502, f"The model call failed: {reason}") from None
            finally:
                if model is not None:
                    agent.model = _NO_KEY  # the key is used for this turn only
        return {
            "text": turn.text,
            "approvals": [r.approval_id for r in turn.tool_results if r.approval_id],
            "tools": [{"name": r.name, "error": r.is_error} for r in turn.tool_results],
        }

    def close(self) -> None:
        """Close both database connections (the test server does this before deleting)."""
        with self.lock, self.chat_lock:
            self.conn.close()
            if self._chat_conn is not None:
                self._chat_conn.close()
                self._chat_conn = None
            self._agents.clear()


class _KeyGone:
    """Stands in for the model between turns on the test server, so no key is kept."""

    def reply(self, *args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("no model between turns")


_NO_KEY: Any = _KeyGone()
