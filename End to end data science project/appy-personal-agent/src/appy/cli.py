"""appy: chat with your agent, read your brief, review what it wants to do.

appy web [--demo]         open the app in your browser (phone-friendly; chat needs a key)
appy chat                 talk to Appy (needs an Anthropic API key)
appy brief                today's agenda, due tasks, stale goals, pending approvals
appy week                 weekly review: done, slipped, goals, next week, priorities
appy memories [--all]     what Appy remembers (--all includes retired values)
appy forget ID            delete a memory
appy approvals            actions waiting for you
appy approve ID [--yes]   show the action, then ask before carrying it out
appy reject ID            drop a pending action
appy demo                 load a made-up user to explore
appy connections          which outside services are on (Gmail, Calendar...)
appy connect google       sign in to Google once and print the refresh token
appy mail-sync            copy recent mail into Appy;  appy inbox  lists it
appy calendar-sync        copy Google Calendar into Appy
appy slots [MINUTES]      suggest good meeting times
appy commitments          what you owe people and what you wait on;  appy done ID
appy remind TEXT WHEN     set a reminder ("friday 3pm");  appy nudges  shows what's due
appy triage [--label L]   sort recent mail: urgent, needs_you, fyi, ignore
appy expenses [--scan]    this month's spending from receipt emails (--month 2026-10)
appy trips [--scan]       upcoming trips from confirmation emails, with a daily plan
appy edit-draft ID        change a draft before approving it (Appy learns your style)
appy style                what Appy has learned about how you write
appy docs-sync            copy your documents (folder, Notion, Drive) into Appy
appy ask QUESTION         the passages of your documents and notes that answer it
appy chat-sync            copy recent Slack messages into Appy;  appy chats  lists them
appy scan-mail            find promises and asks in synced mail
appy set [KEY VALUE]      preferences: work_start_hour, work_end_hour, my_email...
appy eval                 run the offline memory benchmark
appy eval-live --yes      end-to-end benchmark with Claude (costs money)
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
import sys
from pathlib import Path

from appy import approvals
from appy.clock import SystemClock
from appy.db import connect
from appy.evaluation.answer_prompts import ANSWER_PROMPT, ANSWER_PROMPTS
from appy.memory.store import MemoryStore
from appy.model import DEFAULT_GROQ_MODEL, DEFAULT_MODEL, DEFAULT_OLLAMA_MODEL, PROVIDERS
from appy.settings import default_db, default_outbox, setting
from appy.tools.registry import ToolContext

DEFAULT_DB = Path(setting("DB", str(default_db())))
ROOT = Path(__file__).resolve().parents[2]
LIVE_DIR = ROOT / "reports" / "live"


def _ctx(conn: sqlite3.Connection) -> ToolContext:
    clock = SystemClock()
    return ToolContext(conn, clock, MemoryStore(conn, clock))


def cmd_chat(args: argparse.Namespace) -> int:
    import anthropic

    from appy.agent import Agent
    from appy.connectors import load_services
    from appy.model import (
        GroqModel,
        ModelUnavailableError,
        OllamaModel,
        api_key_available,
        make_model,
    )

    if args.provider == "anthropic" and not api_key_available():
        print("Set ANTHROPIC_API_KEY (or run `ant auth login`) to chat.", file=sys.stderr)
        print("Or chat with a free local model: `appy chat --provider ollama`.", file=sys.stderr)
    model = make_model(args.provider, args.model, effort=args.effort)
    if isinstance(model, (OllamaModel, GroqModel)):
        try:
            model.check()
        except ModelUnavailableError as error:
            print(error, file=sys.stderr)
            return 1
    conn = connect(args.db)
    agent = Agent(conn, model, SystemClock(), services=load_services())
    print("Appy is listening. /brief, /memories, /approvals, /quit\n")
    while True:
        try:
            message = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            message = "/quit"
            print()
        if not message:
            continue
        if message == "/quit":
            turn = agent.reflect()
            saved = [r for r in turn.tool_results if r.name == "remember" and not r.is_error]
            if saved:
                print(f"(saved {len(saved)} memories from this session)")
            return 0
        if message == "/brief":
            cmd_brief(args)
            continue
        if message == "/memories":
            cmd_memories(argparse.Namespace(db=args.db, all=False))
            continue
        if message == "/approvals":
            cmd_approvals(args)
            continue
        start = len(agent.messages)
        try:
            turn = agent.send(message)
        except anthropic.AuthenticationError:
            print("The API rejected the credentials. Check ANTHROPIC_API_KEY.", file=sys.stderr)
            return 1
        except anthropic.APIError as error:
            print(f"(API error on that message: {error})\n", file=sys.stderr)
            del agent.messages[start:]  # roll back the unfinished turn; history stays valid
            continue
        except ModelUnavailableError as error:
            print(f"({error})\n", file=sys.stderr)
            del agent.messages[start:]
            continue
        for result in turn.tool_results:
            flag = " (error)" if result.is_error else ""
            print(f"  · {result.name}{flag}")
        print(f"\nappy> {turn.text}\n")
        if turn.approvals:
            ids = ", ".join(f"#{i}" for i in turn.approvals)
            print(f"  Waiting for your approval: {ids}. Run `appy approve <id>`.\n")


def cmd_brief(args: argparse.Namespace) -> int:
    from appy.briefing import build_brief

    print(build_brief(_ctx(connect(args.db))).render())
    return 0


def cmd_memories(args: argparse.Namespace) -> int:
    store = MemoryStore(connect(args.db))
    for memory in store.all(include_inactive=args.all):
        status = "" if memory.active else ("  [forgotten]" if memory.deleted else "  [replaced]")
        key = f" {{{memory.key}}}" if memory.key else ""
        print(f"#{memory.id:<4} {memory.render()}{key}{status}")
    return 0


def cmd_forget(args: argparse.Namespace) -> int:
    store = MemoryStore(connect(args.db))
    memory = store.forget(args.id)
    print(f"Forgot #{memory.id}: {memory.text}")
    return 0


def cmd_approvals(args: argparse.Namespace) -> int:
    items = approvals.pending(connect(args.db))
    if not items:
        print("Nothing waiting for approval.")
    for item in items:
        print(f"#{item.id} {item.summary}  ({item.created_at[:16]})")
    return 0


def cmd_approve(args: argparse.Namespace) -> int:
    conn = connect(args.db)
    item = approvals.get(conn, args.id)
    if item.status != "pending":
        raise ValueError(f"approval {item.id} is already {item.status}")
    if item.action == "email_send":
        draft = conn.execute(
            "SELECT * FROM drafts WHERE id = ?", (item.payload["draft_id"],)
        ).fetchone()
        if draft is not None:
            print(f"To: {draft['to_addr']}\nSubject: {draft['subject']}\n\n{draft['body']}\n")
    elif item.action == "chat_send":
        from appy.tools.chat_tools import NAMES

        platform = NAMES.get(str(item.payload.get("platform")), "Chat")
        print(f"{platform} message to {item.payload.get('to')}:\n\n{item.payload.get('text')}\n")
    # The full email is shown above before anything goes out, so the yes is to what was read.
    if not args.yes and not _confirm(f"Send #{item.id} ({item.summary})? [y/N] "):
        print(f"Not sent. #{item.id} is still waiting; `appy reject {item.id}` to drop it.")
        return 1
    from appy.connectors import load_services

    services = load_services(outbox=args.outbox)
    done = approvals.approve(conn, args.id, SystemClock(), services=services)
    if item.action == "email_send":
        where = "Sent through Gmail" if services.mailer.name == "gmail" else "Written to"
        print(f"Approved #{done.id}. {where} {done.result}")
    else:
        print(f"Approved #{done.id}: {done.result}")
    return 0


def cmd_connections(args: argparse.Namespace) -> int:
    from appy.connectors import load_services

    for item in load_services().status():
        print(f"{item.status:>4}  {item.name}: {item.detail}")
    print("\nSetup for each one: docs/CONNECTORS.md")
    return 0


def cmd_mail_sync(args: argparse.Namespace) -> int:
    from appy.connectors import load_services
    from appy.connectors.mail import sync

    services = load_services()
    if services.mail is None:
        print("Mail is not connected. See `appy connections`.", file=sys.stderr)
        return 1
    added = sync(connect(args.db), services.mail, SystemClock(), args.query, args.limit)
    print(f"{added} new messages from {services.mail.name}.")
    return 0


def cmd_inbox(args: argparse.Namespace) -> int:
    from appy.connectors.mail import cached

    messages = cached(connect(args.db), query=args.query, direction="in", limit=args.limit)
    if not messages:
        print("No synced mail. Run `appy mail-sync` first.")
    for m in messages:
        print(f"{m.received_at:%b %d %H:%M}  {m.sender[:32]:<32}  {m.subject[:60]}  [{m.id}]")
    return 0


def cmd_calendar_sync(args: argparse.Namespace) -> int:
    from datetime import timedelta

    from appy.connectors import load_services
    from appy.connectors.calendar import sync

    services = load_services()
    if services.calendar is None:
        print("No outside calendar is connected. See `appy connections`.", file=sys.stderr)
        return 1
    now = SystemClock().now()
    counts = sync(
        connect(args.db),
        services.calendar,
        now - timedelta(days=1),
        now + timedelta(days=args.days),
    )
    print(f"{counts['added']} added, {counts['updated']} updated, {counts['removed']} removed.")
    return 0


def cmd_slots(args: argparse.Namespace) -> int:
    from datetime import timedelta

    from appy import prefs
    from appy.scheduling import suggest_slots

    conn = connect(args.db)
    slots = suggest_slots(
        conn,
        SystemClock().now(),
        timedelta(minutes=args.minutes),
        days=args.days,
        work_start=prefs.get_int(conn, "work_start_hour"),
        work_end=prefs.get_int(conn, "work_end_hour"),
        buffer=timedelta(minutes=prefs.get_int(conn, "meeting_buffer_minutes")),
    )
    if not slots:
        print("No free time that fits in the next few days.")
    for slot in slots:
        print(f"{slot.start:%a %b %d  %H:%M}-{slot.end:%H:%M}   {slot.reason}")
    return 0


def cmd_set(args: argparse.Namespace) -> int:
    from appy import prefs

    conn = connect(args.db)
    if args.key is None:
        for key, value in prefs.all_values(conn).items():
            print(f"{key} = {value}")
        return 0
    prefs.set_value(conn, args.key, args.value or "")
    print(f"{args.key} = {prefs.get(conn, args.key)}")
    return 0


def cmd_commitments(args: argparse.Namespace) -> int:
    from appy import followups

    items = followups.open_commitments(connect(args.db))
    if not items:
        print("Nothing open. `appy scan-mail` finds promises and asks in your mail.")
    for c in items:
        side = "you owe" if c.direction == "i_owe" else "waiting on"
        due = f"  due {c.due:%a %b %d %H:%M}" if c.due else ""
        print(f"#{c.id:<3} {side:<10} {c.person}: {c.what[:70]}{due}")
    return 0


def cmd_done(args: argparse.Namespace) -> int:
    from appy import followups

    status = "dropped" if args.drop else "done"
    followups.resolve(connect(args.db), args.id, SystemClock().now(), status)
    print(f"#{args.id} {status}.")
    return 0


def cmd_remind(args: argparse.Namespace) -> int:
    from appy import followups
    from appy.dates import parse_due

    now = SystemClock().now()
    when = parse_due(args.when, now)
    if when is None:
        from datetime import datetime

        when = datetime.fromisoformat(args.when)
    reminder = followups.add_reminder(connect(args.db), args.text, when, now)
    print(f"Reminder #{reminder} for {when:%a %b %d %H:%M}.")
    return 0


def cmd_nudges(args: argparse.Namespace) -> int:
    from appy import followups

    items = followups.nudges(connect(args.db), SystemClock().now())
    if not items:
        print("Nothing needs a nudge.")
    for n in items:
        print(f"{n.kind:<9} {n.text}")
    return 0


def cmd_scan_mail(args: argparse.Namespace) -> int:
    from datetime import timedelta

    from appy import followups, prefs

    conn = connect(args.db)
    me = [a.strip() for a in prefs.get(conn, "my_email").split(",") if a.strip()]
    if not me:
        print("Tip: `appy set my_email you@example.com` so only mail to you counts.")
    now = SystemClock().now()
    added = followups.scan_mail(conn, me, now, since=now - timedelta(days=args.days))
    print(f"{added} new commitments found.")
    return 0


def cmd_week(args: argparse.Namespace) -> int:
    from appy.weekly import build_review

    print(build_review(connect(args.db), SystemClock().now()).render())
    return 0


def cmd_expenses(args: argparse.Namespace) -> int:
    from datetime import timedelta

    from appy import receipts

    conn = connect(args.db)
    now = SystemClock().now()
    if args.scan:
        added = receipts.scan(conn, now, since=now - timedelta(days=args.days))
        print(f"{added} new receipts recorded.")
    month = args.month or now.strftime("%Y-%m")
    summary = receipts.summary(conn, month)
    if not summary["count"]:
        print(f"No expenses for {month}. `appy expenses --scan` reads receipts from your mail.")
        return 0
    print(f"{month}: {summary['count']} expenses")
    for currency, info in summary["currencies"].items():
        print(f"\n{currency} {info['total']}")
        for category, total in info["by_category"].items():
            print(f"  {category:<14} {total:>10}")
    print()
    for item in receipts.listing(conn, month, limit=args.limit):
        print(
            f"#{item['id']:<4} {item['spent_on']}  {item['merchant'][:24]:<24}"
            f" {item['currency']} {item['amount']:>9}  {item['category']}"
        )
    return 0


def cmd_trips(args: argparse.Namespace) -> int:
    from datetime import date, timedelta

    from appy import travel

    conn = connect(args.db)
    now = SystemClock().now()
    if args.scan:
        added = travel.scan(conn, now, since=now - timedelta(days=args.days))
        print(f"{added} new bookings recorded.")
    found = travel.trips(conn, now)
    if not found:
        print("No upcoming trips. `appy trips --scan` reads confirmations from your mail.")
    for number, trip in enumerate(found, 1):
        print(f"\n{number}. {trip.destination}: {trip.start:%a %b %d} to {trip.end:%a %b %d}")
        for day in trip.days:
            if day["items"]:
                print(f"   {date.fromisoformat(day['date']):%a %b %d}")
                for item in day["items"]:
                    print(f"     {item['time']}  {item['what']}")
        for warning in trip.warnings:
            print(f"   ! {warning}")
    if args.calendar and found:
        print(f"\n{travel.to_calendar(conn, found[0])} entries added to your calendar.")
    return 0


def cmd_edit_draft(args: argparse.Namespace) -> int:
    import os
    import shlex
    import subprocess
    import tempfile

    from appy import style

    conn = connect(args.db)
    draft = conn.execute("SELECT * FROM drafts WHERE id = ?", (args.id,)).fetchone()
    if draft is None:
        raise KeyError(f"no draft #{args.id}")
    if args.body_file == "-":
        body = sys.stdin.read()
    elif args.body_file:
        body = Path(args.body_file).read_text(encoding="utf-8")
    else:
        editor = os.environ.get("VISUAL") or os.environ.get("EDITOR") or "nano"
        with tempfile.NamedTemporaryFile("w+", suffix=".txt", delete=False) as handle:
            handle.write(draft["body"])
        try:
            subprocess.run([*shlex.split(editor), handle.name], check=True)
            body = Path(handle.name).read_text(encoding="utf-8")
        finally:
            Path(handle.name).unlink(missing_ok=True)
    changed = style.record_edit(conn, args.id, body, SystemClock().now(), subject=args.subject)
    print(f"Draft #{args.id} {'updated' if changed else 'unchanged'}.")
    return 0


def cmd_style(args: argparse.Namespace) -> int:
    from appy import style

    learned = style.profile(connect(args.db))
    if not learned.notes():
        print(
            f"Nothing learned yet ({learned.edits} edited drafts). Edit a few drafts before "
            "approving them and Appy will start to write like you."
        )
        return 0
    print(f"From {learned.edits} edited drafts and {learned.examples} emails:")
    for note in learned.notes():
        print(f"  - {note}")
    return 0


def cmd_docs_sync(args: argparse.Namespace) -> int:
    from appy import knowledge
    from appy.connectors import load_services

    services = load_services()
    if not services.docs:
        print("No documents are connected. See `appy connections`.", file=sys.stderr)
        return 1
    conn = connect(args.db)
    for backend in services.docs:
        counts = knowledge.sync(conn, backend, SystemClock().now())
        print(
            f"{backend.name}: {counts['added']} added, {counts['updated']} updated,"
            f" {counts['removed']} removed"
        )
    return 0


def cmd_ask(args: argparse.Namespace) -> int:
    from appy import knowledge

    found = knowledge.search(connect(args.db), " ".join(args.question), args.k)
    if not found:
        print("Nothing in your documents or notes matches. `appy docs-sync` refreshes them.")
    for passage in found:
        print(f"\n{passage.title}  ({passage.source}, score {passage.score:.1f})")
        print("  " + passage.text[:600].replace("\n", "\n  "))
    return 0


def cmd_chat_sync(args: argparse.Namespace) -> int:
    from datetime import timedelta

    from appy.connectors import load_services
    from appy.connectors.chat import store

    services = load_services()
    if services.chat is None:
        print("Slack is not connected. See `appy connections`.", file=sys.stderr)
        return 1
    clock = SystemClock()
    found = services.chat.recent(clock.now() - timedelta(hours=args.hours))
    print(f"{store(connect(args.db), found, clock)} new messages from {services.chat.name}.")
    return 0


def cmd_chats(args: argparse.Namespace) -> int:
    from appy.connectors.chat import cached

    found = cached(connect(args.db), args.query, limit=args.limit)
    if not found:
        print("No synced chat messages. Run `appy chat-sync` first.")
    for m in found:
        where = f"#{m.channel_name}" if m.channel_name != "direct message" else "DM"
        print(
            f"{m.sent_at:%b %d %H:%M}  {where:<16} {m.sender[:20]:<20} {m.text[:70]}  [{m.channel}]"
        )
    return 0


def cmd_triage(args: argparse.Namespace) -> int:
    from appy import triage
    from appy.memory.store import MemoryStore
    from appy.tools.registry import ToolContext
    from appy.tools.triage_tools import run_triage

    conn = connect(args.db)
    if args.set:
        message_id, label = args.set
        applied = triage.set_label(
            conn, message_id, label, SystemClock().now(), for_sender=args.sender
        )
        print(f"{label} for {applied}.")
        return 0
    clock = SystemClock()
    items = run_triage(ToolContext(conn, clock, MemoryStore(conn, clock)), days=args.days)
    shown = [
        t for t in items if args.label in (None, t.label) and (args.all or t.label != "ignore")
    ]
    if not items:
        print("No synced mail. Run `appy mail-sync` first.")
    current = None
    for item in shown:
        if item.label != current:
            current = item.label
            print(f"\n{current.upper().replace('_', ' ')}")
        m = item.message
        print(f"  {m.sender[:28]:<28}  {m.subject[:48]:<48}  {item.reason}  [{m.id}]")
    hidden = sum(t.label == "ignore" for t in items) if not args.all and args.label is None else 0
    if hidden:
        print(f"\n{hidden} ignored (newsletters, notifications); --all shows them.")
    return 0


def cmd_connect(args: argparse.Namespace) -> int:
    from appy.connectors.google_login import sign_in

    return sign_in(args.services.split(","))


def _confirm(prompt: str) -> bool:
    """Ask on the terminal; anything but y or yes, or no terminal at all, is a no."""
    try:
        answer = input(prompt)
    except EOFError:
        print()
        return False
    return answer.strip().lower() in {"y", "yes"}


def cmd_reject(args: argparse.Namespace) -> int:
    done = approvals.reject(connect(args.db), args.id, SystemClock())
    print(f"Rejected #{done.id}: {done.summary}")
    return 0


def _lan_address() -> str:
    """This computer's address on the local network, for opening the app on a phone."""
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        try:
            probe.connect(("10.255.255.255", 1))  # picks a route; sends nothing
            return str(probe.getsockname()[0])
        except OSError:
            return "127.0.0.1"


def cmd_web(args: argparse.Namespace) -> int:
    import secrets
    import webbrowser

    from appy.connectors import load_services
    from appy.demo import seed_if_empty
    from appy.model import Model, ModelUnavailableError, OllamaModel, api_key_available, make_model
    from appy.web.api import Api
    from appy.web.server import Config, make_server

    if args.hosted:
        return _serve_hosted(args)

    db = Path(args.db).expanduser()
    if args.demo:
        if args.db == str(DEFAULT_DB):  # never mix the made-up user into your real data
            db = default_db().with_name("demo.db")
        db.parent.mkdir(parents=True, exist_ok=True)
        seed_if_empty(connect(db), SystemClock())

    def model() -> Model:
        return make_model(args.provider, args.model, effort=args.effort)

    chat_note = ""
    if args.provider == "groq":
        chat_ready = bool(os.environ.get("GROQ_API_KEY"))
        if not chat_ready:
            chat_note = "Chat is off until GROQ_API_KEY is set; everything else works."
    elif args.provider == "ollama":
        try:
            OllamaModel(args.model or DEFAULT_OLLAMA_MODEL).check()
            chat_ready = True
        except ModelUnavailableError as error:
            chat_ready, chat_note = False, f"Chat is off: {error}"
    else:
        chat_ready = api_key_available()
        if not chat_ready:
            chat_note = (
                "Chat is off until ANTHROPIC_API_KEY is set, or run with `--provider ollama` "
                "for a free local model; everything else works."
            )

    config = Config(host=args.host, port=args.port)
    if not config.local_only:
        config.access_key = secrets.token_urlsafe(18)
    api = Api(db, services=load_services(), model_factory=model if chat_ready else None)
    try:
        server = make_server(api, config)
    except OSError as error:
        print(f"Can't listen on {args.host}:{args.port}: {error.strerror}.", file=sys.stderr)
        print("Try another port, for example `appy web --port 8766`.", file=sys.stderr)
        return 1
    if config.local_only:
        url = f"http://127.0.0.1:{config.port}/"
    else:
        host = _lan_address() if args.host in ("0.0.0.0", "::") else args.host
        url = f"http://{host}:{config.port}/?key={config.access_key}"
    print(f"Appy is open at {url}")
    print(f"Data: {db}" + ("  (the made-up demo user)" if args.demo else ""))
    if chat_note:
        print(chat_note)
    if not config.local_only:
        print("Anyone on this network with that link can use Appy. Keep the key private.")
    print("Press Ctrl+C to stop.")
    if args.open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print()
    finally:
        server.server_close()
    return 0


def _serve_hosted(args: argparse.Namespace) -> int:
    """The test server: a made-up user per visitor, chat on each visitor's own Groq key."""
    from appy.model import DEFAULT_GROQ_MODEL, GroqModel, Model
    from appy.web.hosted import DEFAULT_LIMIT, Sandboxes
    from appy.web.server import Config, make_server

    model_name = args.model or setting("GROQ_MODEL") or DEFAULT_GROQ_MODEL

    def key_model(key: str) -> Model:
        # One tester's chat at a time per copy; long waits are cut short, as people wait.
        return GroqModel(model_name, api_key=key, retries=2, longest_wait=20.0)

    folder = Path(setting("DATA_DIR") or "~/.appy/testers").expanduser()
    try:
        limit = int(setting("MAX_TESTERS") or DEFAULT_LIMIT)
    except ValueError:
        print("APPY_MAX_TESTERS must be a whole number.", file=sys.stderr)
        return 1
    sandboxes = Sandboxes(folder, key_model=key_model, limit=limit)
    hosts = [h.strip() for h in setting("PUBLIC_HOST").split(",") if h.strip()]
    if os.environ.get("RENDER_EXTERNAL_HOSTNAME"):  # set by Render for every web service
        hosts.append(os.environ["RENDER_EXTERNAL_HOSTNAME"])
    host = "0.0.0.0" if args.host == "127.0.0.1" else args.host
    port = int(os.environ.get("PORT") or args.port)  # hosts tell the app its port this way
    config = Config(host=host, port=port, hosted=True, public_hosts=tuple(hosts))
    config.access_key = setting("INVITE") or None
    try:
        server = make_server(None, config, sandboxes=sandboxes)
    except OSError as error:
        print(f"Can't listen on {host}:{port}: {error.strerror}.", file=sys.stderr)
        return 1
    print(f"Appy test server listening on {host}:{config.port}")
    print(f"Each visitor gets their own made-up user, kept in {folder} (up to {limit} at once).")
    print(f"Chat uses each visitor's own Groq key, with {model_name}. Nothing is connected.")
    if config.access_key:
        print("Visitors need the invite link: the address with ?key=<APPY_INVITE>.")
    else:
        print("Anyone with the address can use it. Set APPY_INVITE to require an invite link.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print()
    finally:
        server.server_close()
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    from appy.demo import seed_if_empty

    if seed_if_empty(connect(args.db), SystemClock()):
        print(f"Demo user loaded into {Path(args.db).expanduser()}.")
    else:
        print("That database already has memories; use a fresh --db for the demo.")
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    from appy.evaluation.benchmark import run
    from appy.evaluation.report import to_markdown

    results = run(args.config, args.split)
    if args.json:
        Path(args.json).write_text(json.dumps(results, indent=2) + "\n")
    print(to_markdown(results))
    return 0 if results["pass_rule"]["passed"] else 1


def cmd_eval_live(args: argparse.Namespace) -> int:
    import time

    from appy.evaluation.benchmark import load_config
    from appy.evaluation.live import LiveRunStoppedError, planned_calls, run_live, to_markdown
    from appy.model import (
        DEFAULT_GROQ_MODEL,
        ClaudeModel,
        GroqModel,
        Model,
        ModelUnavailableError,
        OllamaModel,
        model_label,
    )

    plan = load_config(args.config)["live"]
    personas = args.personas or plan["personas"]
    arms = args.arms.split(",") if args.arms else plan["arms"]
    provider = args.provider
    defaults = {"ollama": DEFAULT_OLLAMA_MODEL, "groq": DEFAULT_GROQ_MODEL}
    model_name = args.model or defaults.get(provider, plan["model"])
    label = model_label(provider, model_name)
    # Each model gets its own answer cache and report files, so results never mix.
    suffix = "" if provider == "anthropic" else "-" + re.sub(r"[^A-Za-z0-9.]+", "-", label)
    suffix = suffix.rstrip("-")
    cache = Path(args.cache) if args.cache else LIVE_DIR / f"answers{suffix}.jsonl"
    workers = args.workers or (8 if provider == "anthropic" else 1)
    calls = planned_calls(personas, arms)
    kind = {
        "anthropic": "API calls",
        "ollama": "calls, free on this computer,",
        "groq": "calls on Groq's free plan,",
    }[provider]
    print(
        f"Up to {calls:,} {kind} to {label} ({personas} personas, {len(arms)} arms). "
        f"Answers already in {cache} are reused."
    )
    if provider != "anthropic":
        print("Results measure Appy with this open model, not with Claude.")
    if provider == "groq":
        print(
            "Calls are spaced out to stay under Groq's per-minute limit. If the daily limit "
            "runs out, the run stops and the next one carries on where it stopped."
        )
    if not args.yes:
        print(
            "Re-run with --yes to spend that."
            if provider == "anthropic"
            else "Re-run with --yes to run it."
        )
        return 1

    def progress(done: int, total: int) -> None:
        if done % (200 if provider == "anthropic" else 25) == 0 or done == total:
            print(f"  {done:,} / {total:,}", flush=True)

    model: Model
    if provider == "anthropic":
        model = ClaudeModel(
            model=model_name,
            effort=plan["effort"],
            web_search=False,
            max_tokens=2000,
            cache_conversation=False,  # one question per call, so nothing after it is reused
        )
    else:
        model = (
            OllamaModel(model_name, max_tokens=300)
            if provider == "ollama"
            else GroqModel(model_name, max_tokens=300)
        )
        try:
            model.check()
        except ModelUnavailableError as error:
            print(error, file=sys.stderr)
            return 1
    deadline = time.monotonic() + args.max_minutes * 60 if args.max_minutes else None
    try:
        results = run_live(
            args.config,
            model,
            model_name=label,
            personas=personas,
            arms=arms,
            cache_path=cache,
            workers=workers,
            progress=progress,
            deadline=deadline,
            prompt=args.prompt,
        )
    except (ModelUnavailableError, LiveRunStoppedError) as error:
        print(
            f"Stopped: {str(error).rstrip('.')}. Answers so far are saved in {cache}; "
            "run the same command again to carry on.",
            file=sys.stderr,
        )
        return 3 if isinstance(error, LiveRunStoppedError) else 2
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"live{suffix}.json").write_text(json.dumps(results, indent=2) + "\n")
    markdown = to_markdown(results, label)
    (out / f"live{suffix}.md").write_text(markdown)
    print(markdown)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="appy", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--db", default=str(DEFAULT_DB), help="database file (env APPY_DB)")
    sub = parser.add_subparsers(dest="command", required=True)

    provider_help = (
        "anthropic (Claude, needs a paid key), ollama (a free open model on this computer) "
        "or groq (a free open model on Groq's servers, needs GROQ_API_KEY)"
    )
    model_help = (
        f"default: {DEFAULT_MODEL} for anthropic, {DEFAULT_OLLAMA_MODEL} for ollama, "
        f"{DEFAULT_GROQ_MODEL} for groq"
    )

    chat = sub.add_parser("chat", help="talk to Appy")
    chat.add_argument("--provider", default="anthropic", choices=PROVIDERS, help=provider_help)
    chat.add_argument("--model", help=model_help)
    chat.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh"])
    chat.set_defaults(func=cmd_chat)

    web = sub.add_parser("web", help="open the app in your browser")
    web.add_argument("--host", default="127.0.0.1", help="0.0.0.0 to use it from your phone")
    web.add_argument("--port", type=int, default=8765)
    web.add_argument("--demo", action="store_true", help="explore with a made-up user")
    web.add_argument("--open", action="store_true", help="open it in your browser")
    web.add_argument("--provider", default="anthropic", choices=PROVIDERS, help=provider_help)
    web.add_argument("--model", help=model_help)
    web.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh"])
    web.add_argument(
        "--hosted",
        action="store_true",
        help="the test server for sharing a link: a made-up user per visitor, "
        "who chats with their own free Groq key (see docs/HOSTING.md)",
    )
    web.set_defaults(func=cmd_web)

    sub.add_parser("brief", help="today's brief").set_defaults(func=cmd_brief)
    sub.add_parser("week", help="weekly review").set_defaults(func=cmd_week)

    memories = sub.add_parser("memories", help="list memories")
    memories.add_argument("--all", action="store_true", help="include replaced and forgotten")
    memories.set_defaults(func=cmd_memories)

    forget = sub.add_parser("forget", help="delete a memory")
    forget.add_argument("id", type=int)
    forget.set_defaults(func=cmd_forget)

    sub.add_parser("approvals", help="pending approvals").set_defaults(func=cmd_approvals)
    approve = sub.add_parser("approve", help="approve and carry out an action")
    approve.add_argument("id", type=int)
    approve.add_argument("--outbox", default=setting("OUTBOX", str(default_outbox())))
    approve.add_argument("--yes", action="store_true", help="skip the send prompt")
    approve.set_defaults(func=cmd_approve)
    reject = sub.add_parser("reject", help="reject an action")
    reject.add_argument("id", type=int)
    reject.set_defaults(func=cmd_reject)

    sub.add_parser("demo", help="load a made-up user").set_defaults(func=cmd_demo)

    sub.add_parser("connections", help="which outside services are on").set_defaults(
        func=cmd_connections
    )
    connect_cmd = sub.add_parser("connect", help="sign in to Google once, for a refresh token")
    connect_cmd.add_argument("provider", choices=["google"])
    connect_cmd.add_argument(
        "--services", default="gmail,calendar,drive", help="comma-separated: gmail,calendar,drive"
    )
    connect_cmd.set_defaults(func=cmd_connect)
    mail_sync = sub.add_parser("mail-sync", help="copy recent mail into Appy")
    mail_sync.add_argument("--query", default="newer_than:14d", help="a Gmail search")
    mail_sync.add_argument("--limit", type=int, default=200)
    mail_sync.set_defaults(func=cmd_mail_sync)
    inbox = sub.add_parser("inbox", help="synced mail, newest first")
    inbox.add_argument("--query", default="")
    inbox.add_argument("--limit", type=int, default=20)
    inbox.set_defaults(func=cmd_inbox)
    cal_sync = sub.add_parser("calendar-sync", help="copy Google Calendar into Appy")
    cal_sync.add_argument("--days", type=int, default=14)
    cal_sync.set_defaults(func=cmd_calendar_sync)
    slots = sub.add_parser("slots", help="suggest meeting times")
    slots.add_argument("minutes", type=int, nargs="?", default=30)
    slots.add_argument("--days", type=int, default=5)
    slots.set_defaults(func=cmd_slots)
    sub.add_parser("commitments", help="what you owe and wait on").set_defaults(
        func=cmd_commitments
    )
    done = sub.add_parser("done", help="close a commitment")
    done.add_argument("id", type=int)
    done.add_argument("--drop", action="store_true", help="it no longer matters")
    done.set_defaults(func=cmd_done)
    remind = sub.add_parser("remind", help="set a reminder")
    remind.add_argument("text")
    remind.add_argument("when", help='"friday 3pm", "tomorrow", or 2026-10-02T09:00')
    remind.set_defaults(func=cmd_remind)
    sub.add_parser("nudges", help="what needs a nudge now").set_defaults(func=cmd_nudges)
    triage_cmd = sub.add_parser("triage", help="sort recent mail by what needs you")
    triage_cmd.add_argument("--label", choices=["urgent", "needs_you", "fyi", "ignore"])
    triage_cmd.add_argument("--days", type=int, default=7)
    triage_cmd.add_argument("--all", action="store_true", help="include ignored mail")
    triage_cmd.add_argument("--set", nargs=2, metavar=("MESSAGE_ID", "LABEL"))
    triage_cmd.add_argument("--sender", action="store_true", help="with --set: the whole sender")
    triage_cmd.set_defaults(func=cmd_triage)
    expenses = sub.add_parser("expenses", help="spending from receipt emails")
    expenses.add_argument("--month", help="YYYY-MM; default this month")
    expenses.add_argument("--scan", action="store_true", help="read new receipts first")
    expenses.add_argument("--days", type=int, default=60, help="with --scan: how far back")
    expenses.add_argument("--limit", type=int, default=20)
    expenses.set_defaults(func=cmd_expenses)
    trips_cmd = sub.add_parser("trips", help="upcoming trips from confirmation emails")
    trips_cmd.add_argument("--scan", action="store_true", help="read new confirmations first")
    trips_cmd.add_argument("--days", type=int, default=90, help="with --scan: how far back")
    trips_cmd.add_argument("--calendar", action="store_true", help="add trip 1 to the calendar")
    trips_cmd.set_defaults(func=cmd_trips)
    edit = sub.add_parser("edit-draft", help="change a draft before approving it")
    edit.add_argument("id", type=int)
    edit.add_argument("--body-file", help="read the new body from this file (- for stdin)")
    edit.add_argument("--subject")
    edit.set_defaults(func=cmd_edit_draft)
    sub.add_parser("style", help="how Appy thinks you write").set_defaults(func=cmd_style)
    sub.add_parser("docs-sync", help="copy your documents into Appy").set_defaults(
        func=cmd_docs_sync
    )
    ask = sub.add_parser("ask", help="search your documents and notes")
    ask.add_argument("question", nargs="+")
    ask.add_argument("-k", type=int, default=3)
    ask.set_defaults(func=cmd_ask)
    chat_sync = sub.add_parser("chat-sync", help="copy recent Slack messages into Appy")
    chat_sync.add_argument("--hours", type=int, default=48)
    chat_sync.set_defaults(func=cmd_chat_sync)
    chats = sub.add_parser("chats", help="synced Slack messages, newest first")
    chats.add_argument("--query", default="")
    chats.add_argument("--limit", type=int, default=20)
    chats.set_defaults(func=cmd_chats)
    scan = sub.add_parser("scan-mail", help="find promises and asks in synced mail")
    scan.add_argument("--days", type=int, default=14)
    scan.set_defaults(func=cmd_scan_mail)
    set_cmd = sub.add_parser("set", help="show or change a preference (work hours...)")
    set_cmd.add_argument("key", nargs="?")
    set_cmd.add_argument("value", nargs="?")
    set_cmd.set_defaults(func=cmd_set)

    config = str(ROOT / "configs" / "eval.toml")
    evaluate = sub.add_parser("eval", help="offline memory benchmark")
    evaluate.add_argument("--split", default="test", choices=["dev", "test"])
    evaluate.add_argument("--config", default=config)
    evaluate.add_argument("--json", help="also write results here")
    evaluate.set_defaults(func=cmd_eval)

    live = sub.add_parser("eval-live", help="end-to-end check with Claude (costs money)")
    live.add_argument("--personas", type=int, help="default: configs/eval.toml [live]")
    live.add_argument("--arms", help="comma-separated; default: configs/eval.toml [live]")
    live.add_argument("--provider", default="anthropic", choices=PROVIDERS, help=provider_help)
    live.add_argument(
        "--model",
        help=f"default: configs/eval.toml [live] for anthropic, {DEFAULT_OLLAMA_MODEL} for "
        f"ollama, {DEFAULT_GROQ_MODEL} for groq",
    )
    live.add_argument(
        "--workers", type=int, help="parallel calls; default 8 for anthropic, otherwise 1"
    )
    live.add_argument(
        "--max-minutes",
        type=float,
        help="stop starting new calls after this long; a rerun carries on from the cache",
    )
    live.add_argument(
        "--prompt",
        default=ANSWER_PROMPT,
        choices=sorted(ANSWER_PROMPTS),
        help=f"answer instructions; default {ANSWER_PROMPT}. Cached answers under another "
        "version are compared for free",
    )
    live.add_argument("--config", default=config)
    live.add_argument("--out", default=str(ROOT / "reports" / "metrics"))
    live.add_argument(
        "--cache",
        help="every answer is saved here, one file per model; a rerun reuses them instead of "
        "paying again (default: reports/live/answers.jsonl, or answers-PROVIDER-MODEL.jsonl)",
    )
    live.add_argument("--yes", action="store_true", help="confirm the API spend")
    live.set_defaults(func=cmd_eval_live)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args))
    except (KeyError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
