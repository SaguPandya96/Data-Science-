"""schema.org data that shops, airlines and hotels embed in their emails.

Gmail's own "order" and "flight" cards come from this markup: a JSON-LD block such as
``{"@type": "FlightReservation", ...}`` inside the HTML. When it is there it is far more
reliable than reading the text, so receipts and travel plans try it first.
"""

from __future__ import annotations

import json
import re
from typing import Any

_BLOCK = re.compile(
    r"<script[^>]*type=[\"']application/ld\+json[\"'][^>]*>(.*?)</script>",
    re.IGNORECASE | re.DOTALL,
)
MAX_BLOCK = 200_000


def json_ld(html: str) -> list[dict[str, Any]]:
    """Every schema.org object in the HTML, with ``@graph`` and lists flattened."""
    found: list[dict[str, Any]] = []
    for match in _BLOCK.finditer(html or ""):
        raw = match.group(1).strip()
        if len(raw) > MAX_BLOCK:
            continue
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            continue
        stack = [data]
        while stack:
            item = stack.pop(0)
            if isinstance(item, list):
                stack.extend(item)
            elif isinstance(item, dict):
                if "@graph" in item:
                    stack.extend(item["@graph"] if isinstance(item["@graph"], list) else [])
                else:
                    found.append(item)
    return found


def types(item: dict[str, Any]) -> set[str]:
    kind = item.get("@type", "")
    kinds = kind if isinstance(kind, list) else [kind]
    return {str(k).rsplit("/", 1)[-1] for k in kinds}


def text(value: Any) -> str:
    """A name out of a string or a nested object ({"@type": "Organization", "name": ...})."""
    if isinstance(value, dict):
        return str(value.get("name") or value.get("@id") or "").strip()
    if isinstance(value, list):
        return text(value[0]) if value else ""
    return str(value or "").strip()
