"""Where the user's documents and notes live: a local folder, Notion, or Google Drive.

Each backend lists documents as plain text. ``appy.knowledge`` copies them into the
database in chunks and searches them, so questions are answered from the local copy and
nothing is sent anywhere at question time. Every backend only reads.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from appy.connectors.google import GoogleAuth
from appy.connectors.http import HttpClient, get_json, get_text, send_json
from appy.connectors.mail import html_to_text

NOTION = "https://api.notion.com/v1"
NOTION_VERSION = "2022-06-28"
DRIVE = "https://www.googleapis.com/drive/v3/files"
GOOGLE_DOC = "application/vnd.google-apps.document"
TEXT_SUFFIXES = {".md", ".markdown", ".txt", ".text", ".rst", ".org", ".html", ".htm"}
MAX_DOC_CHARS = 400_000
MAX_DOCS = 500


@dataclass(frozen=True)
class Document:
    id: str
    title: str
    text: str
    url: str
    modified: datetime
    source: str


class DocsBackend(Protocol):
    name: str

    def documents(self) -> Iterator[Document]: ...


class FolderDocs:
    """Text, Markdown and HTML files under a folder (Obsidian vaults work as they are)."""

    name = "folder"

    def __init__(self, folder: str | Path) -> None:
        self.folder = Path(folder).expanduser()

    def documents(self) -> Iterator[Document]:
        if not self.folder.is_dir():
            raise FileNotFoundError(f"docs folder {self.folder} does not exist")
        count = 0
        for path in sorted(self.folder.rglob("*")):
            if count >= MAX_DOCS:
                return
            if path.suffix.lower() not in TEXT_SUFFIXES or not path.is_file():
                continue
            if any(part.startswith(".") for part in path.relative_to(self.folder).parts):
                continue  # .git, .obsidian and other hidden folders
            raw = path.read_text(encoding="utf-8", errors="replace")[:MAX_DOC_CHARS]
            text = html_to_text(raw) if path.suffix.lower() in (".html", ".htm") else raw
            count += 1
            yield Document(
                id=str(path.relative_to(self.folder)),
                title=_title(text) or path.stem.replace("-", " ").replace("_", " "),
                text=text,
                url=path.resolve().as_uri(),
                modified=datetime.fromtimestamp(path.stat().st_mtime),
                source=self.name,
            )


def _title(text: str) -> str:
    for line in text.splitlines()[:5]:
        if line.startswith("# "):
            return line[2:].strip()
    return ""


class NotionDocs:
    """Pages shared with a Notion internal integration (Settings > Connections)."""

    name = "notion"

    def __init__(self, token: str, http: HttpClient) -> None:
        self.token = token
        self.http = http
        self.headers = {"Notion-Version": NOTION_VERSION}

    def _get(self, url: str, params: dict[str, Any] | None = None) -> Any:
        return get_json(self.http, url, params, self.token, self.headers)

    def documents(self) -> Iterator[Document]:
        cursor: str | None = None
        count = 0
        while count < MAX_DOCS:
            payload: dict[str, Any] = {"filter": {"property": "object", "value": "page"}}
            if cursor:
                payload["start_cursor"] = cursor
            reply = send_json(
                self.http, "POST", f"{NOTION}/search", payload, self.token, self.headers
            )
            for page in reply.get("results", []):
                count += 1
                yield Document(
                    id=page["id"],
                    title=_notion_title(page) or "Untitled",
                    text=self._page_text(page["id"]),
                    url=page.get("url", ""),
                    modified=_parse_time(page.get("last_edited_time")),
                    source=self.name,
                )
            if not reply.get("has_more"):
                return
            cursor = reply.get("next_cursor")

    def _page_text(self, page_id: str, depth: int = 0) -> str:
        lines: list[str] = []
        cursor: str | None = None
        while True:
            reply = self._get(
                f"{NOTION}/blocks/{page_id}/children", {"page_size": 100, "start_cursor": cursor}
            )
            for block in reply.get("results", []):
                kind = block.get("type", "")
                rich = (block.get(kind) or {}).get("rich_text") or []
                line = "".join(part.get("plain_text", "") for part in rich)
                if kind.startswith("heading"):
                    line = "#" * int(kind[-1] if kind[-1].isdigit() else 1) + " " + line
                elif kind in ("bulleted_list_item", "numbered_list_item", "to_do"):
                    line = "- " + line
                if line.strip():
                    lines.append(line)
                if block.get("has_children") and depth < 2 and kind != "child_page":
                    lines.append(self._page_text(block["id"], depth + 1))
            if not reply.get("has_more"):
                break
            cursor = reply.get("next_cursor")
        return "\n".join(lines)[:MAX_DOC_CHARS]


def _notion_title(page: dict[str, Any]) -> str:
    for prop in (page.get("properties") or {}).values():
        if prop.get("type") == "title":
            return "".join(t.get("plain_text", "") for t in prop.get("title", []))
    return ""


def _parse_time(value: str | None) -> datetime:
    if not value:
        return datetime.now(UTC).replace(tzinfo=None)
    return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone().replace(tzinfo=None)


class DriveDocs:
    """Google Docs in the user's Drive, exported as plain text (read-only scope)."""

    name = "google_drive"

    def __init__(self, auth: GoogleAuth, http: HttpClient) -> None:
        self.auth = auth
        self.http = http

    def documents(self) -> Iterator[Document]:
        page: str | None = None
        count = 0
        while count < MAX_DOCS:
            reply = get_json(
                self.http,
                DRIVE,
                {
                    "q": f"mimeType='{GOOGLE_DOC}' and trashed=false",
                    "fields": "nextPageToken, files(id, name, modifiedTime, webViewLink)",
                    "orderBy": "modifiedTime desc",
                    "pageSize": 100,
                    "pageToken": page,
                },
                self.auth.token(),
            )
            for item in reply.get("files", []):
                count += 1
                text = get_text(
                    self.http,
                    f"{DRIVE}/{item['id']}/export?mimeType=text%2Fplain",
                    self.auth.token(),
                )
                yield Document(
                    id=item["id"],
                    title=item.get("name", "Untitled"),
                    text=text[:MAX_DOC_CHARS],
                    url=item.get("webViewLink", ""),
                    modified=_parse_time(item.get("modifiedTime")),
                    source=self.name,
                )
            page = reply.get("nextPageToken")
            if not page:
                return
