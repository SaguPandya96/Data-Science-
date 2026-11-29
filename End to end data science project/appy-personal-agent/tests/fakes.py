"""Fakes shared by the connector tests: a scripted HTTP client and a full toolbox."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import pytest

from appy.connectors import Services
from appy.connectors.http import Response
from appy.tools.catalog import all_tools
from appy.tools.registry import Toolbox, ToolContext

Route = Callable[[str, str, dict[str, str], bytes | None], Response]


@dataclass
class FakeHttp:
    """Answers requests from ``routes``: (method, url prefix) -> a JSON value or a callable.

    The longest matching prefix wins. Every request is kept in ``calls``.
    """

    routes: dict[tuple[str, str], Any] = field(default_factory=dict)
    calls: list[tuple[str, str, dict[str, str], bytes | None]] = field(default_factory=list)

    def request(
        self,
        method: str,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        body: bytes | None = None,
    ) -> Response:
        headers = headers or {}
        self.calls.append((method, url, headers, body))
        matches = [k for k in self.routes if k[0] == method and url.startswith(k[1])]
        if not matches:
            return Response(404, b'{"error": "no route"}')
        answer = self.routes[max(matches, key=lambda k: len(k[1]))]
        if callable(answer):
            result: Response = answer(method, url, headers, body)
            return result
        if isinstance(answer, Response):
            return answer
        return Response(200, json.dumps(answer).encode())

    def json_bodies(self, method: str, prefix: str) -> list[Any]:
        return [
            json.loads(b or b"null")
            for m, u, _, b in self.calls
            if m == method and u.startswith(prefix)
        ]


def token_route() -> dict[tuple[str, str], Any]:
    return {
        ("POST", "https://oauth2.googleapis.com/token"): {"access_token": "at", "expires_in": 3600}
    }


CONNECTOR_SETTINGS = (
    "GOOGLE_CLIENT_ID",
    "GOOGLE_CLIENT_SECRET",
    "GOOGLE_REFRESH_TOKEN",
    "GMAIL",
    "GMAIL_SEND",
    "MAIL_FAKE",
    "GOOGLE_CALENDAR",
    "CALENDAR_ID",
    "SEARCH",
    "BRAVE_API_KEY",
    "TAVILY_API_KEY",
    "DOCS_FOLDER",
    "NOTION_TOKEN",
    "GOOGLE_DRIVE",
    "SLACK_TOKEN",
    "SLACK_CHANNELS",
    "WHATSAPP_TOKEN",
    "WHATSAPP_PHONE_ID",
    "SLACK_SEND",
    "WHATSAPP_SEND",
    "CHAT_FAKE",
)


def clear_connector_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    """No connector is on unless a test turns it on, whatever the machine's environment."""
    for name in CONNECTOR_SETTINGS:
        monkeypatch.delenv(f"APPY_{name}", raising=False)
        monkeypatch.delenv(f"KEEL_{name}", raising=False)


def full_toolbox(ctx: ToolContext) -> Toolbox:
    box = Toolbox(ctx)
    for tool in all_tools():
        box.register(tool)
    return box


def services_with(**kwargs: Any) -> Services:
    services = Services()
    for key, value in kwargs.items():
        setattr(services, key, value)
    return services
