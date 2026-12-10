"""The test server: one made-up user per visitor, so people can try Appy from a link.

``appy web --hosted`` runs the web app for many testers at once, for a proof of concept
on a free host. Each browser gets its own copy of the demo user, in its own database and
outbox folder, named by a random id kept in a cookie, so testers never see each other's
data. Nothing is connected: no one's mail, calendar or Slack, and approved messages are
written to that tester's outbox folder, never sent.

Chat runs on Groq with the tester's own free key. The page keeps it in the tester's
browser and sends it with each chat message; the server uses it for that one reply and
does not store or log it.

There is a cap on how many testers are kept at once; past it, the copy used least
recently is deleted. A free host also wipes its disk when it restarts or sleeps, so a
tester who comes back later may find a fresh demo user.
"""

from __future__ import annotations

import re
import shutil
import threading
from collections import OrderedDict
from collections.abc import Callable
from pathlib import Path

from appy.clock import Clock, SystemClock
from appy.connectors import Services
from appy.connectors.chat import OutboxChat
from appy.connectors.mail import OutboxMailer
from appy.db import connect
from appy.demo import seed_if_empty
from appy.model import Model
from appy.web.api import Api

TESTER_ID = re.compile(r"^[A-Za-z0-9_-]{32}$")
DEFAULT_LIMIT = 50


def offline_services(outbox: Path) -> Services:
    """Nothing connected; approved email and chat messages go to this outbox folder."""
    return Services(
        mailer=OutboxMailer(outbox),
        chat_senders={p: OutboxChat(outbox, p) for p in ("slack", "whatsapp")},
    )


class Sandboxes:
    """Each tester's own Api, made on first use and kept to ``limit`` at most."""

    def __init__(
        self,
        folder: str | Path,
        *,
        key_model: Callable[[str], Model] | None = None,
        limit: int = DEFAULT_LIMIT,
        clock: Clock | None = None,
    ) -> None:
        self.folder = Path(folder).expanduser()
        self.folder.mkdir(parents=True, exist_ok=True)
        self.key_model = key_model
        self.limit = max(1, limit)
        self.clock = clock or SystemClock()
        self._apis: OrderedDict[str, Api] = OrderedDict()
        self._lock = threading.Lock()

    @staticmethod
    def valid(tester: str | None) -> bool:
        return bool(tester and TESTER_ID.match(tester))

    def __len__(self) -> int:
        return len(self._apis)

    def get(self, tester: str) -> Api:
        """This tester's Api, making their copy of the demo user if there isn't one."""
        if not self.valid(tester):
            raise ValueError("not a tester id")
        evicted: list[tuple[str, Api]] = []
        with self._lock:
            api = self._apis.get(tester)
            if api is not None:
                self._apis.move_to_end(tester)
                return api
            api = self._make(tester)
            self._apis[tester] = api
            while len(self._apis) > self.limit:
                evicted.append(self._apis.popitem(last=False))
        for oldest, old_api in evicted:  # outside the lock: a closing chat can take a while
            self._delete(oldest, old_api)
        return api

    def reset(self, tester: str) -> Api:
        """Throw away this tester's copy and start again from the demo user."""
        if not self.valid(tester):
            raise ValueError("not a tester id")
        with self._lock:
            old = self._apis.pop(tester, None)
        self._delete(tester, old)
        return self.get(tester)

    def _make(self, tester: str) -> Api:
        home = self.folder / tester
        home.mkdir(parents=True, exist_ok=True)
        db = home / "appy.db"
        conn = connect(db)
        try:
            seed_if_empty(conn, self.clock)
        finally:
            conn.close()
        return Api(
            db,
            clock=self.clock,
            services=offline_services(home / "outbox"),
            key_model=self.key_model,
        )

    def _delete(self, tester: str, api: Api | None) -> None:
        if api is not None:
            api.close()
        shutil.rmtree(self.folder / tester, ignore_errors=True)
