"""A small HTTP layer for the connectors, so tests can swap the network for a fake.

Only the standard library is used: every real backend talks to a public REST API over
HTTPS, and keeping the client this small means the connectors add no dependencies.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Protocol

TIMEOUT_SECONDS = 30


class HttpError(Exception):
    """A request that came back with an error status."""

    def __init__(self, status: int, url: str, body: str) -> None:
        super().__init__(f"HTTP {status} from {_without_query(url)}: {body[:300]}")
        self.status = status
        self.url = url
        self.body = body


@dataclass(frozen=True)
class Response:
    status: int
    body: bytes
    headers: dict[str, str] = field(default_factory=dict)

    def json(self) -> Any:
        return json.loads(self.body.decode() or "null")


class HttpClient(Protocol):
    def request(
        self,
        method: str,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        body: bytes | None = None,
    ) -> Response: ...


class UrllibClient:
    """The real client. Raises ``HttpError`` for any status of 400 or more."""

    def request(
        self,
        method: str,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        body: bytes | None = None,
    ) -> Response:
        if not url.startswith("https://"):
            raise ValueError(f"connectors only call https URLs, not {url!r}")
        request = urllib.request.Request(url, data=body, method=method, headers=headers or {})
        try:
            with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as reply:
                return Response(reply.status, reply.read(), dict(reply.headers.items()))
        except urllib.error.HTTPError as error:
            raise HttpError(error.code, url, error.read().decode(errors="replace")) from None


def get_json(
    http: HttpClient,
    url: str,
    params: dict[str, Any] | None = None,
    token: str | None = None,
    extra_headers: dict[str, str] | None = None,
) -> Any:
    return send_json(http, "GET", with_query(url, params), None, token, extra_headers)


def get_text(http: HttpClient, url: str, token: str | None = None) -> str:
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    response = http.request("GET", url, headers=headers)
    if response.status >= 400:
        raise HttpError(response.status, url, response.body.decode(errors="replace"))
    return response.body.decode("utf-8", errors="replace")


def send_json(
    http: HttpClient,
    method: str,
    url: str,
    payload: Any,
    token: str | None = None,
    extra_headers: dict[str, str] | None = None,
) -> Any:
    headers = {"Accept": "application/json", **(extra_headers or {})}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    body = None
    if payload is not None:
        headers["Content-Type"] = "application/json"
        body = json.dumps(payload).encode()
    response = http.request(method, url, headers=headers, body=body)
    if response.status >= 400:
        raise HttpError(response.status, url, response.body.decode(errors="replace"))
    return response.json()


def with_query(url: str, params: dict[str, Any] | None) -> str:
    if not params:
        return url
    clean = {k: v for k, v in params.items() if v is not None}
    return f"{url}?{urllib.parse.urlencode(clean, doseq=True)}"


def _without_query(url: str) -> str:
    return url.split("?", 1)[0]
