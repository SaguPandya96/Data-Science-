"""Tools for questions over the user's documents and notes."""

from __future__ import annotations

from typing import Any

from appy import knowledge
from appy.connectors.http import HttpError
from appy.tools.registry import Tool, ToolContext, ToolError, require_text
from appy.tools.untrusted import untrusted


def _sync(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
    if not ctx.services.docs:
        raise ToolError("no documents are connected; appy connections shows how")
    result: dict[str, Any] = {}
    for backend in ctx.services.docs:
        try:
            result[backend.name] = knowledge.sync(ctx.conn, backend, ctx.clock.now())
        except (HttpError, OSError) as error:
            result[backend.name] = {"error": str(error)[:300]}
    return result


def _search(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
    query = require_text(args.get("query"), "query", limit=500)
    k = max(1, min(int(args.get("k", 5)), 10))
    found = knowledge.search(ctx.conn, query, k)
    result = untrusted("passages", [p.as_dict() for p in found])
    if not found:
        result["hint"] = "nothing matched; try other words, or docs_sync if documents changed"
    return result


def docs_tools() -> list[Tool]:
    return [
        Tool(
            "docs_sync",
            "Refresh Appy's copy of the user's connected documents (folder, Notion, Drive).",
            {},
            (),
            "write",
            _sync,
        ),
        Tool(
            "docs_search",
            "Search the user's documents and Appy notes for passages that answer a question. "
            "Answer from the passages and name the document each fact came from; say so "
            "when they don't cover it.",
            {"query": {"type": "string"}, "k": {"type": "integer", "minimum": 1, "maximum": 10}},
            ("query",),
            "read",
            _search,
        ),
    ]
