"""``appy connect google``: the one-time browser sign-in that yields a refresh token.

It listens on a random port on 127.0.0.1 for Google's redirect, so the code never leaves
the machine. The refresh token is printed once for the user to store as
``APPY_GOOGLE_REFRESH_TOKEN``; Appy itself never writes it to disk.
"""

from __future__ import annotations

import http.server
import sys
import threading
import urllib.parse
import webbrowser

from appy.connectors.google import authorization_request, exchange_code
from appy.connectors.http import UrllibClient
from appy.settings import setting

WAIT_SECONDS = 300


def sign_in(services: list[str]) -> int:
    client_id = setting("GOOGLE_CLIENT_ID")
    secret = setting("GOOGLE_CLIENT_SECRET")
    if not (client_id and secret):
        print(
            "Set APPY_GOOGLE_CLIENT_ID and APPY_GOOGLE_CLIENT_SECRET first "
            "(docs/CONNECTORS.md shows how to create them).",
            file=sys.stderr,
        )
        return 1
    received: dict[str, str] = {}
    done = threading.Event()

    class Redirect(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            query = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
            received.update({k: v[0] for k, v in query.items()})
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.end_headers()
            self.wfile.write(b"Appy is signed in. You can close this tab.")
            done.set()

        def log_message(self, format: str, *args: object) -> None:
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Redirect)
    redirect_uri = f"http://127.0.0.1:{server.server_port}/"
    request = authorization_request(client_id, redirect_uri, services)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f"Opening Google sign-in. If no browser opens, visit:\n\n{request.url}\n")
    webbrowser.open(request.url)
    finished = done.wait(WAIT_SECONDS)
    server.shutdown()
    if not finished:
        print("No sign-in after 5 minutes; run it again.", file=sys.stderr)
        return 1
    if received.get("state") != request.state or "code" not in received:
        print(
            f"Sign-in failed: {received.get('error', 'the reply did not match')}.", file=sys.stderr
        )
        return 1
    token = exchange_code(UrllibClient(), request, client_id, secret, received["code"])
    print("Signed in. Store this as APPY_GOOGLE_REFRESH_TOKEN (keep it secret):\n")
    print(token)
    return 0
