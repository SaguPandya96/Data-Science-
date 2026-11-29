"""Tools for expenses read from receipt emails."""

from __future__ import annotations

import re
from datetime import date, timedelta
from typing import Any

from appy import receipts
from appy.tools.registry import Tool, ToolContext, ToolError, require_text

_MONTH = re.compile(r"^\d{4}-(0[1-9]|1[0-2])$")


def _month(ctx: ToolContext, value: Any) -> str:
    month = str(value or ctx.clock.now().strftime("%Y-%m"))
    if not _MONTH.match(month):
        raise ToolError("month must look like 2026-10")
    return month


def _scan(ctx: ToolContext, args: dict[str, Any]) -> dict[str, int]:
    days = max(1, min(int(args.get("days", 60)), 400))
    now = ctx.clock.now()
    return {"added": receipts.scan(ctx.conn, now, since=now - timedelta(days=days))}


def _add(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
    merchant = require_text(args.get("merchant"), "merchant", limit=120)
    try:
        cents = receipts.cents_of(str(args.get("amount")))
    except ValueError as error:
        raise ToolError(str(error)) from None
    when = str(args.get("spent_on") or ctx.clock.now().date().isoformat())
    try:
        spent = date.fromisoformat(when)
    except ValueError:
        raise ToolError("spent_on must look like 2026-10-02") from None
    category = str(args.get("category") or receipts.category_for(merchant))
    if category not in receipts.CATEGORIES:
        raise ToolError(f"category must be one of {', '.join(receipts.CATEGORIES)}")
    receipt = receipts.Receipt(
        merchant, cents, str(args.get("currency") or "USD").upper()[:3], spent, category
    )
    return {"id": receipts.save(ctx.conn, receipt, ctx.clock.now(), source="manual")}


def _list(ctx: ToolContext, args: dict[str, Any]) -> list[dict[str, Any]]:
    month = _month(ctx, args.get("month")) if args.get("month") else None
    return receipts.listing(ctx.conn, month, limit=max(1, min(int(args.get("limit", 50)), 200)))


def _summary(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
    return receipts.summary(ctx.conn, _month(ctx, args.get("month")))


def _categorize(ctx: ToolContext, args: dict[str, Any]) -> dict[str, str]:
    try:
        merchant = receipts.set_category(
            ctx.conn, int(args["id"]), str(args.get("category")), ctx.clock.now()
        )
    except (KeyError, ValueError) as error:
        raise ToolError(str(error.args[0])) from None
    return {"merchant": merchant, "category": str(args["category"])}


def expense_tools() -> list[Tool]:
    month = {"type": "string", "description": "YYYY-MM; default this month"}
    category = {"type": "string", "enum": list(receipts.CATEGORIES)}
    return [
        Tool(
            "expenses_scan_mail",
            "Find receipts in synced mail from the last `days` days and record them.",
            {"days": {"type": "integer", "minimum": 1, "maximum": 400}},
            (),
            "write",
            _scan,
        ),
        Tool(
            "expense_add",
            "Record an expense by hand (cash, or a receipt that wasn't emailed).",
            {
                "merchant": {"type": "string"},
                "amount": {"type": "string", "description": "e.g. 12.50; negative for a refund"},
                "currency": {"type": "string", "description": "USD, EUR, INR..."},
                "spent_on": {"type": "string", "description": "YYYY-MM-DD; default today"},
                "category": category,
            },
            ("merchant", "amount"),
            "write",
            _add,
        ),
        Tool(
            "expense_list",
            "Recorded expenses, newest first.",
            {"month": month, "limit": {"type": "integer", "minimum": 1, "maximum": 200}},
            (),
            "read",
            _list,
        ),
        Tool(
            "expense_summary",
            "Spending for a month: totals per currency and category, and top merchants. "
            "Compare it with any budget the user has told you about.",
            {"month": month},
            (),
            "read",
            _summary,
        ),
        Tool(
            "expense_categorize",
            "Change an expense's category; later receipts from that merchant follow it.",
            {"id": {"type": "integer"}, "category": category},
            ("id", "category"),
            "write",
            _categorize,
        ),
    ]
