"""The outside services Appy can use, chosen from the environment.

Every connector is off until its settings are present, and the defaults keep everything on
the machine: mail is read from nothing and approved email is written to the outbox folder.
``load_services`` reads the settings once; ``connection_status`` reports what is on, for
``appy connections`` and the web app. Each setting is ``APPY_<NAME>`` (the old ``KEEL_<NAME>``
also works); docs/CONNECTORS.md lists them all and how to get each key.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from appy.connectors.calendar import CalendarBackend, GoogleCalendar
from appy.connectors.chat import ChatReader, ChatSender, FakeChat, OutboxChat, Slack, WhatsApp
from appy.connectors.docs import DocsBackend, DriveDocs, FolderDocs, NotionDocs
from appy.connectors.google import GoogleAuth
from appy.connectors.http import HttpClient, UrllibClient
from appy.connectors.mail import (
    FakeMailbox,
    GmailBackend,
    GmailMailer,
    MailBackend,
    Mailer,
    OutboxMailer,
)
from appy.settings import default_outbox, setting


@dataclass(frozen=True)
class Connection:
    name: str
    status: str  # "on", "off" or "fake"
    detail: str


@dataclass
class Services:
    """What the tools and the approval queue may reach. All optional."""

    mail: MailBackend | None = None
    mailer: Mailer = field(default_factory=lambda: OutboxMailer(default_outbox()))
    calendar: CalendarBackend | None = None
    docs: list[DocsBackend] = field(default_factory=list)
    chat: ChatReader | None = None
    # Where approved chat messages go, per platform. The outbox unless sending is on.
    chat_senders: dict[str, ChatSender] = field(
        default_factory=lambda: {
            "slack": OutboxChat(default_outbox(), "slack"),
            "whatsapp": OutboxChat(default_outbox(), "whatsapp"),
        }
    )

    def status(self) -> list[Connection]:
        return [
            _mail_status(self.mail),
            Connection(
                "Sending approved email",
                "on" if self.mailer.name == "gmail" else "off",
                "through Gmail"
                if self.mailer.name == "gmail"
                else f"written to {getattr(self.mailer, 'folder', 'a folder')} as .eml files",
            ),
            Connection(
                "Calendar",
                "on" if self.calendar else "off",
                f"syncing {self.calendar.name} calendar"
                if self.calendar
                else "Appy's own calendar; set APPY_GOOGLE_CALENDAR=1 to sync Google's",
            ),
            Connection(
                "Documents",
                "on" if self.docs else "off",
                ", ".join(d.name.replace("_", " ") for d in self.docs)
                if self.docs
                else "set APPY_DOCS_FOLDER, APPY_NOTION_TOKEN or APPY_GOOGLE_DRIVE=1",
            ),
            Connection(
                "Slack",
                "fake"
                if self.chat and self.chat.name == "fake"
                else ("on" if self.chat else "off"),
                ("reading; " if self.chat else "set APPY_SLACK_TOKEN to read; ")
                + (
                    "approved messages are sent"
                    if self.chat_senders["slack"].name == "slack"
                    else "approved messages go to the outbox"
                ),
            ),
            Connection(
                "WhatsApp",
                "on" if self.chat_senders["whatsapp"].name == "whatsapp" else "off",
                "approved messages are sent through the Cloud API"
                if self.chat_senders["whatsapp"].name == "whatsapp"
                else "approved messages go to the outbox; see docs/CONNECTORS.md to send",
            ),
        ]


def _mail_status(mail: MailBackend | None) -> Connection:
    if mail is None:
        return Connection("Mail", "off", "set APPY_GMAIL=1 and the Google keys to read Gmail")
    if mail.name == "fake":
        return Connection("Mail", "fake", "reading a sample mailbox file")
    return Connection("Mail", "on", "reading Gmail")


def _truthy(value: str) -> bool:
    return value.strip().lower() in ("1", "true", "yes", "on")


def google_auth(http: HttpClient) -> GoogleAuth | None:
    client_id = setting("GOOGLE_CLIENT_ID")
    secret = setting("GOOGLE_CLIENT_SECRET")
    refresh = setting("GOOGLE_REFRESH_TOKEN")
    if not (client_id and secret and refresh):
        return None
    return GoogleAuth(client_id, secret, refresh, http)


def load_services(
    *, outbox: str | Path | None = None, http_factory: Callable[[], HttpClient] = UrllibClient
) -> Services:
    http = http_factory()
    auth = google_auth(http)
    folder = outbox or setting("OUTBOX", str(default_outbox()))
    services = Services(mailer=OutboxMailer(folder))
    services.chat_senders = {p: OutboxChat(folder, p) for p in ("slack", "whatsapp")}
    fake = setting("MAIL_FAKE")
    if fake:
        services.mail = FakeMailbox.from_file(fake)
    elif auth and _truthy(setting("GMAIL")):
        services.mail = GmailBackend(auth, http)
    if auth and _truthy(setting("GMAIL")) and _truthy(setting("GMAIL_SEND")):
        services.mailer = GmailMailer(auth, http)
    if auth and _truthy(setting("GOOGLE_CALENDAR")):
        services.calendar = GoogleCalendar(auth, http, setting("CALENDAR_ID", "primary"))
    if setting("DOCS_FOLDER"):
        services.docs.append(FolderDocs(setting("DOCS_FOLDER")))
    if setting("NOTION_TOKEN"):
        services.docs.append(NotionDocs(setting("NOTION_TOKEN"), http))
    if auth and _truthy(setting("GOOGLE_DRIVE")):
        services.docs.append(DriveDocs(auth, http))
    if setting("CHAT_FAKE"):
        services.chat = FakeChat.from_file(setting("CHAT_FAKE"))
    elif setting("SLACK_TOKEN"):
        slack = Slack(setting("SLACK_TOKEN"), http, setting("SLACK_CHANNELS").split(","))
        services.chat = slack
        if _truthy(setting("SLACK_SEND")):
            services.chat_senders["slack"] = slack
    if (
        setting("WHATSAPP_TOKEN")
        and setting("WHATSAPP_PHONE_ID")
        and _truthy(setting("WHATSAPP_SEND"))
    ):
        services.chat_senders["whatsapp"] = WhatsApp(
            setting("WHATSAPP_TOKEN"), setting("WHATSAPP_PHONE_ID"), http
        )
    return services
