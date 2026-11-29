"""A small, careful HTTP server for the web app.

It serves the static app and the JSON API from one process, on 127.0.0.1 by default.
The checks, in the order they run:

* **Host header.** Only the names the server was started for are answered, so a web
  page on another site cannot reach the app through DNS rebinding.
* **Access key.** When the server listens beyond this computer (``--host 0.0.0.0``, to
  use it from a phone on the same Wi-Fi), every request needs the key printed at start.
  Opening ``/?key=...`` once sets it as an HttpOnly, SameSite=Strict cookie.
* **Writes.** Every POST must be JSON, come from the app's own origin and carry the
  per-run token that is embedded in the page, so another site cannot submit forms to it.
* **Headers.** A strict Content-Security-Policy (no inline script, nothing off-site),
  no framing, no sniffing, no referrer, and no caching of API answers.

Nothing here talks to the outside world: the API decides what is synced or sent, and
sending still goes through an approval.
"""

from __future__ import annotations

import hmac
import ipaddress
import json
import mimetypes
import secrets
import sys
import threading
from dataclasses import dataclass, field
from http import HTTPStatus
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from typing import Any
from urllib.parse import parse_qs, urlsplit

from appy.web.api import Api

MAX_BODY = 64 * 1024
COOKIE = "appy_key"
STATIC_FILES = {
    "/": "index.html",
    "/index.html": "index.html",
    "/app.css": "app.css",
    "/app.js": "app.js",
    "/theme.js": "theme.js",
    "/icon.svg": "icon.svg",
    "/manifest.webmanifest": "manifest.webmanifest",
}
SECURITY_HEADERS = {
    "Content-Security-Policy": (
        "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
        "connect-src 'self'; manifest-src 'self'; font-src 'self'; base-uri 'none'; "
        "form-action 'self'; frame-ancestors 'none'"
    ),
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Cross-Origin-Opener-Policy": "same-origin",
    "Cross-Origin-Resource-Policy": "same-origin",
    "Permissions-Policy": "camera=(), microphone=(), geolocation=(), payment=()",
}


def _is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _static(name: str) -> bytes:
    return resources.files("appy.web").joinpath("static", name).read_bytes()


@dataclass
class Config:
    """What one run of the server answers to."""

    host: str = "127.0.0.1"
    port: int = 8765
    token: str = field(default_factory=lambda: secrets.token_urlsafe(32))
    access_key: str | None = None
    extra_hosts: tuple[str, ...] = ()

    @property
    def local_only(self) -> bool:
        return _is_loopback(self.host)

    def allowed_host(self, header: str | None) -> bool:
        if not header:
            return False
        name, _, port = header.rpartition(":") if not header.endswith("]") else (header, "", "")
        if not name:  # no port given
            name, port = header, ""
        name = name.strip("[]").lower()
        if port != str(self.port) and not (port == "" and self.port == 80):
            return False
        if self.local_only:
            return _is_loopback(name)
        return True  # reachable on the network: the access key does the work

    def page(self) -> bytes:
        html = _static("index.html").decode()
        return html.replace("__APPY_TOKEN__", self.token).encode()


class Handler(BaseHTTPRequestHandler):
    server_version = "Appy"
    sys_version = ""
    protocol_version = "HTTP/1.1"

    api: Api
    config: Config
    _body_read = True  # a POST answered before its body was read closes the connection

    # --- answers -------------------------------------------------------------------------

    def _send(
        self,
        status: int,
        body: bytes,
        content_type: str,
        *,
        cache: bool = False,
        headers: dict[str, str] | None = None,
    ) -> None:
        self.send_response(status)
        for name, value in SECURITY_HEADERS.items():
            self.send_header(name, value)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "public, max-age=300" if cache else "no-store")
        for name, value in (headers or {}).items():
            self.send_header(name, value)
        if not self._body_read:  # what's left of the body must not be read as a request
            self.send_header("Connection", "close")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, status: int, value: Any) -> None:
        self._send(
            status, json.dumps(value, default=str).encode(), "application/json; charset=utf-8"
        )

    def _error(self, status: int, message: str) -> None:
        self._json(status, {"error": message})

    # --- checks --------------------------------------------------------------------------

    def _key_from_cookie(self) -> str | None:
        raw = self.headers.get("Cookie")
        if not raw:
            return None
        jar = SimpleCookie()
        try:
            jar.load(raw)
        except Exception:
            return None
        morsel = jar.get(COOKIE)
        return morsel.value if morsel else None

    def _checked(self) -> bool:
        """Run the checks that apply to every request; answer and return False on failure."""
        if not self.config.allowed_host(self.headers.get("Host")):
            self._error(HTTPStatus.MISDIRECTED_REQUEST, "this server does not answer that host")
            return False
        key = self.config.access_key
        if key is None:
            return True
        given = self._key_from_cookie() or self.headers.get("X-Appy-Key") or ""
        if hmac.compare_digest(given.encode(), key.encode()):
            return True
        split = urlsplit(self.path)
        offered = parse_qs(split.query).get("key", [""])[0]
        if split.path == "/" and offered and hmac.compare_digest(offered.encode(), key.encode()):
            self._send(
                HTTPStatus.SEE_OTHER,
                b"",
                "text/plain",
                headers={
                    "Location": "/",
                    "Set-Cookie": f"{COOKIE}={key}; HttpOnly; SameSite=Strict; Path=/",
                },
            )
            return False
        self._send(
            HTTPStatus.UNAUTHORIZED,
            b"Open the address that `appy web` printed, with its ?key=... part.",
            "text/plain; charset=utf-8",
        )
        return False

    def _write_allowed(self) -> bool:
        token = self.headers.get("X-Appy-Token") or ""
        if not hmac.compare_digest(token.encode(), self.config.token.encode()):
            self._error(HTTPStatus.FORBIDDEN, "missing or stale page token; reload the page")
            return False
        origin = self.headers.get("Origin")
        if origin and urlsplit(origin).netloc != self.headers.get("Host"):
            self._error(HTTPStatus.FORBIDDEN, "writes are only taken from the app itself")
            return False
        if (self.headers.get("Content-Type") or "").split(";")[0].strip() != "application/json":
            self._error(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "send JSON")
            return False
        return True

    def _body(self) -> dict[str, Any] | None:
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = -1
        if length < 0 or length > MAX_BODY:
            self._error(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "that request is too large")
            return None
        raw = self.rfile.read(length) if length else b"{}"
        self._body_read = True
        try:
            value = json.loads(raw or b"{}")
        except (json.JSONDecodeError, UnicodeDecodeError):
            self._error(HTTPStatus.BAD_REQUEST, "the request body is not JSON")
            return None
        if not isinstance(value, dict):
            self._error(HTTPStatus.BAD_REQUEST, "send a JSON object")
            return None
        return value

    # --- methods -------------------------------------------------------------------------

    def do_GET(self) -> None:
        if not self._checked():
            return
        split = urlsplit(self.path)
        if split.path.startswith("/api/"):
            query = {k: v[0] for k, v in parse_qs(split.query).items()}
            status, value = self.api.handle("GET", split.path, query, None)
            self._json(status, value)
            return
        name = STATIC_FILES.get(split.path)
        if name is None:
            self._send(HTTPStatus.NOT_FOUND, b"Not found", "text/plain; charset=utf-8")
            return
        if name == "index.html":
            self._send(HTTPStatus.OK, self.config.page(), "text/html; charset=utf-8")
            return
        kind = mimetypes.guess_type(name)[0] or "application/octet-stream"
        if name.endswith(".webmanifest"):
            kind = "application/manifest+json"
        if kind.startswith("text/") or kind.endswith(("javascript", "json")):
            kind += "; charset=utf-8"
        self._send(HTTPStatus.OK, _static(name), kind, cache=True)

    do_HEAD = do_GET  # noqa: N815 (the name http.server looks for)

    def do_POST(self) -> None:
        self._body_read = not self.headers.get("Content-Length", "").strip("0 ")
        if not self._checked():
            return
        split = urlsplit(self.path)
        if not split.path.startswith("/api/"):
            self._error(HTTPStatus.METHOD_NOT_ALLOWED, "POST is only for the API")
            return
        if not self._write_allowed():
            return
        body = self._body()
        if body is None:
            return
        status, value = self.api.handle("POST", split.path, {}, body)
        self._json(status, value)

    def _not_allowed(self) -> None:
        if self._checked():
            self._error(HTTPStatus.METHOD_NOT_ALLOWED, f"{self.command} is not allowed")

    do_PUT = do_DELETE = do_PATCH = do_OPTIONS = _not_allowed  # noqa: N815

    def log_message(self, format: str, *args: Any) -> None:  # quieter than the default
        if getattr(self.server, "quiet", False):
            return
        sys.stderr.write(f"{self.command} {urlsplit(self.path).path} {args[1] if args else ''}\n")


def make_server(api: Api, config: Config, *, quiet: bool = False) -> ThreadingHTTPServer:
    """Bind the server (port 0 picks a free one) without starting it."""
    handler = type("AppyHandler", (Handler,), {"api": api, "config": config})
    server = ThreadingHTTPServer((config.host, config.port), handler)
    server.daemon_threads = True
    config.port = server.server_address[1]
    server.quiet = quiet  # type: ignore[attr-defined]
    return server


def serve_in_thread(api: Api, config: Config) -> tuple[ThreadingHTTPServer, threading.Thread]:
    """Start the server on a background thread, for tests."""
    server = make_server(api, config, quiet=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread
