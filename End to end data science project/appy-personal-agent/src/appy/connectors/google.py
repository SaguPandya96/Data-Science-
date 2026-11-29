"""Google sign-in shared by Gmail, Google Calendar and Google Drive.

Appy uses an OAuth client of type "Desktop app" that the user creates in their own Google
Cloud project, and keeps only a refresh token. ``appy connect google`` runs the one-time
browser sign-in (``authorize``) and prints the token to store in ``APPY_GOOGLE_REFRESH_TOKEN``.
Each run then trades it for a short-lived access token (``GoogleAuth.token``).
"""

from __future__ import annotations

import base64
import hashlib
import secrets
import urllib.parse
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

from appy.connectors.http import HttpClient, HttpError

TOKEN_URL = "https://oauth2.googleapis.com/token"
AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"

SCOPES = {
    "gmail": [
        "https://www.googleapis.com/auth/gmail.readonly",
        "https://www.googleapis.com/auth/gmail.send",
    ],
    "calendar": ["https://www.googleapis.com/auth/calendar"],
    "drive": ["https://www.googleapis.com/auth/drive.readonly"],
}


@dataclass
class GoogleAuth:
    client_id: str
    client_secret: str
    refresh_token: str
    http: HttpClient
    _token: str | None = field(default=None, repr=False)
    _expires: datetime | None = field(default=None, repr=False)

    def token(self) -> str:
        now = datetime.now(UTC)
        if self._token and self._expires and now < self._expires:
            return self._token
        form = {
            "client_id": self.client_id,
            "client_secret": self.client_secret,
            "refresh_token": self.refresh_token,
            "grant_type": "refresh_token",
        }
        reply = _post_form(self.http, form)
        self._token = str(reply["access_token"])
        # A minute early, so a token never expires halfway through a request.
        self._expires = now + timedelta(seconds=int(reply.get("expires_in", 3600)) - 60)
        return self._token


@dataclass(frozen=True)
class AuthorizationRequest:
    url: str
    state: str
    verifier: str
    redirect_uri: str


def authorization_request(
    client_id: str, redirect_uri: str, services: list[str]
) -> AuthorizationRequest:
    """The URL the user opens to sign in, with PKCE and a state value to check."""
    scopes = sorted({scope for name in services for scope in SCOPES[name]})
    verifier = secrets.token_urlsafe(48)
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest())
    state = secrets.token_urlsafe(16)
    params = {
        "client_id": client_id,
        "redirect_uri": redirect_uri,
        "response_type": "code",
        "scope": " ".join(scopes),
        "access_type": "offline",
        "prompt": "consent",
        "state": state,
        "code_challenge": challenge.decode().rstrip("="),
        "code_challenge_method": "S256",
    }
    url = f"{AUTH_URL}?{urllib.parse.urlencode(params)}"
    return AuthorizationRequest(url, state, verifier, redirect_uri)


def exchange_code(
    http: HttpClient,
    request: AuthorizationRequest,
    client_id: str,
    client_secret: str,
    code: str,
) -> str:
    """Trade the code from the sign-in redirect for a refresh token."""
    reply = _post_form(
        http,
        {
            "client_id": client_id,
            "client_secret": client_secret,
            "code": code,
            "code_verifier": request.verifier,
            "grant_type": "authorization_code",
            "redirect_uri": request.redirect_uri,
        },
    )
    token = reply.get("refresh_token")
    if not token:
        raise ValueError("Google sent no refresh token; remove Appy's access and sign in again")
    return str(token)


def _post_form(http: HttpClient, form: dict[str, str]) -> dict[str, Any]:
    response = http.request(
        "POST",
        TOKEN_URL,
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        body=urllib.parse.urlencode(form).encode(),
    )
    if response.status >= 400:
        raise HttpError(response.status, TOKEN_URL, response.body.decode(errors="replace"))
    data = response.json()
    if not isinstance(data, dict):
        raise ValueError("unexpected reply from Google's token endpoint")
    return data
