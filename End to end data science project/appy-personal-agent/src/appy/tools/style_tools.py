"""Tools for editing drafts the way the user asks, and for the style learned from it."""

from __future__ import annotations

from typing import Any

from appy import style
from appy.tools.registry import Tool, ToolContext, ToolError, require_text


def _edit(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
    body = require_text(args.get("body"), "body", limit=20000)
    subject = args.get("subject")
    try:
        changed = style.record_edit(
            ctx.conn,
            int(args["draft_id"]),
            body,
            ctx.clock.now(),
            subject=require_text(subject, "subject", limit=300) if subject else None,
        )
    except (KeyError, ValueError) as error:
        raise ToolError(str(error.args[0])) from None
    return {"draft_id": int(args["draft_id"]), "changed": changed}


def _profile(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
    return style.profile(ctx.conn).as_dict()


def style_tools() -> list[Tool]:
    return [
        Tool(
            "email_draft_edit",
            "Rewrite a draft that hasn't been sent, when the user asks for changes. Edit the "
            "existing draft instead of writing a new one: its approval stays the same, and "
            "Appy learns the user's style from the changes.",
            {
                "draft_id": {"type": "integer"},
                "body": {"type": "string"},
                "subject": {"type": "string"},
            },
            ("draft_id", "body"),
            "write",
            _edit,
        ),
        Tool(
            "writing_style",
            "What Appy has learned about how the user writes (greeting, sign-off, length, "
            "phrases they cut), from their edits to drafts.",
            {},
            (),
            "read",
            _profile,
        ),
    ]
