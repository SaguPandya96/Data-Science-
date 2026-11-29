"""Tools for sorting the inbox: what is urgent, what waits on the user, what to ignore."""

from __future__ import annotations

from typing import Any

from appy import prefs, triage
from appy.tools.followup_tools import my_addresses
from appy.tools.registry import Tool, ToolContext, ToolError, require_text
from appy.tools.untrusted import untrusted


def vip_senders(ctx: ToolContext) -> list[str]:
    return [v.strip() for v in prefs.get(ctx.conn, "vip_senders").split(",") if v.strip()]


def run_triage(ctx: ToolContext, days: int = 7) -> list[triage.Triaged]:
    return triage.triage(
        ctx.conn, ctx.clock.now(), me=my_addresses(ctx), vips=vip_senders(ctx), days=days
    )


def _inbox_triage(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
    days = max(1, min(int(args.get("days", 7)), 30))
    wanted = args.get("label")
    if wanted is not None and wanted not in triage.LABELS:
        raise ToolError(f"label must be one of {', '.join(triage.LABELS)}")
    items = run_triage(ctx, days)
    shown = [t for t in items if wanted in (None, t.label)][:50]
    result = untrusted("messages", [t.as_dict() for t in shown])
    result["counts"] = triage.counts(items)
    return result


def _triage_set(ctx: ToolContext, args: dict[str, Any]) -> dict[str, str]:
    message_id = require_text(args.get("message_id"), "message_id", limit=200)
    try:
        applied = triage.set_label(
            ctx.conn,
            message_id,
            str(args.get("label")),
            ctx.clock.now(),
            for_sender=bool(args.get("always_for_sender", False)),
        )
    except (KeyError, ValueError) as error:
        raise ToolError(str(error.args[0])) from None
    return {"applied_to": applied}


def triage_tools() -> list[Tool]:
    label = {"type": "string", "enum": list(triage.LABELS)}
    return [
        Tool(
            "inbox_triage",
            "Sort recent mail into urgent, needs_you (waiting on the user's reply), fyi and "
            "ignore, with the reason for each. Lead with urgent and needs_you.",
            {"days": {"type": "integer", "minimum": 1, "maximum": 30}, "label": label},
            (),
            "read",
            _inbox_triage,
        ),
        Tool(
            "triage_set",
            "Change a message's triage label when the user disagrees. With "
            "always_for_sender=true it becomes the rule for everything from that sender; "
            "only do that when the user says so.",
            {
                "message_id": {"type": "string"},
                "label": label,
                "always_for_sender": {"type": "boolean"},
            },
            ("message_id", "label"),
            "write",
            _triage_set,
        ),
    ]
