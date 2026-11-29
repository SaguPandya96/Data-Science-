from __future__ import annotations

import json
from datetime import datetime

import pytest

from appy import knowledge
from appy.cli import main
from appy.connectors import load_services
from appy.connectors.docs import DriveDocs, FolderDocs, NotionDocs
from appy.connectors.google import GoogleAuth
from appy.connectors.http import Response
from appy.db import connect
from appy.memory.store import MemoryStore
from appy.tools.registry import ToolContext
from fakes import FakeHttp, clear_connector_settings, full_toolbox, services_with, token_route

NOW = datetime(2026, 10, 1, 9, 0)


@pytest.fixture(autouse=True)
def _no_connectors(monkeypatch):  # type: ignore[no-untyped-def]
    clear_connector_settings(monkeypatch)


@pytest.fixture
def vault(tmp_path):  # type: ignore[no-untyped-def]
    (tmp_path / "work").mkdir()
    (tmp_path / "work" / "onboarding.md").write_text(
        "# Onboarding\n\nThe VPN profile is in the IT portal.\n\nLaptops are replaced every "
        "three years.",
        encoding="utf-8",
    )
    (tmp_path / "recipes.txt").write_text("Sourdough: feed the starter the night before.")
    (tmp_path / "page.html").write_text("<h1>Trip</h1><p>Passport expires in 2029.</p>")
    (tmp_path / ".obsidian").mkdir()
    (tmp_path / ".obsidian" / "hidden.md").write_text("secret settings")
    (tmp_path / "photo.png").write_bytes(b"\x89PNG")
    return tmp_path


def test_chunks_keep_headings_and_split_long_text() -> None:
    assert knowledge.chunks("# Title\n\nBody one.\n\nBody two.") == [
        "# Title\n\nBody one.\n\nBody two."
    ]
    long = "Sentence here. " * 200
    parts = knowledge.chunks(long, size=300)
    assert all(len(p) <= 300 for p in parts) and len(parts) > 5


def test_folder_sync_and_search(conn, vault) -> None:
    folder = FolderDocs(vault)
    titles = sorted(d.title for d in folder.documents())
    assert titles == ["Onboarding", "page", "recipes"]
    assert knowledge.sync(conn, folder, NOW) == {"added": 3, "updated": 0, "removed": 0}
    assert knowledge.sync(conn, folder, NOW) == {"added": 0, "updated": 0, "removed": 0}
    [best, *_] = knowledge.search(conn, "how often do laptops get replaced?")
    assert best.title == "Onboarding" and "three years" in best.text
    assert knowledge.search(conn, "when does my passport expire")[0].title == "page"
    assert knowledge.search(conn, "quantum chromodynamics") == []

    (vault / "recipes.txt").unlink()
    (vault / "work" / "onboarding.md").write_text("# Onboarding\n\nNew laptop policy: four years.")
    import os

    os.utime(vault / "work" / "onboarding.md", (2_000_000_000, 2_000_000_000))
    assert knowledge.sync(conn, folder, NOW) == {"added": 0, "updated": 1, "removed": 1}
    assert "four years" in knowledge.search(conn, "laptop")[0].text
    assert knowledge.stats(conn) == {"folder": 2}
    with pytest.raises(FileNotFoundError):
        list(FolderDocs(vault / "missing").documents())


def test_notes_are_searched_too(conn) -> None:
    conn.execute(
        "INSERT INTO notes (title, body, created_at)"
        " VALUES ('Wifi', 'Router is in the hall closet', '')"
    )
    [hit] = knowledge.search(conn, "where is the router")
    assert (hit.source, hit.title) == ("notes", "Wifi")


def test_notion_backend() -> None:
    page = {
        "id": "p1",
        "url": "https://www.notion.so/p1",
        "last_edited_time": "2026-09-30T10:00:00.000Z",
        "properties": {"Name": {"type": "title", "title": [{"plain_text": "Team wiki"}]}},
    }

    def blocks(method, url, headers, body):  # type: ignore[no-untyped-def]
        assert headers["Notion-Version"] == "2022-06-28"
        if "/blocks/p1/" in url:
            results = [
                {"type": "heading_2", "heading_2": {"rich_text": [{"plain_text": "Deploys"}]}},
                {
                    "id": "b2",
                    "type": "bulleted_list_item",
                    "has_children": True,
                    "bulleted_list_item": {"rich_text": [{"plain_text": "Ship on Tuesdays"}]},
                },
            ]
        else:
            results = [
                {"type": "paragraph", "paragraph": {"rich_text": [{"plain_text": "never Fridays"}]}}
            ]
        return Response(200, json.dumps({"results": results, "has_more": False}).encode())

    http = FakeHttp(
        {
            ("POST", "https://api.notion.com/v1/search"): {"results": [page], "has_more": False},
            ("GET", "https://api.notion.com/v1/blocks/"): blocks,
        }
    )
    [doc] = list(NotionDocs("secret", http).documents())
    assert doc.title == "Team wiki" and doc.source == "notion"
    assert doc.text == "## Deploys\n- Ship on Tuesdays\nnever Fridays"
    assert (
        http.json_bodies("POST", "https://api.notion.com/v1/search")[0]["filter"]["value"] == "page"
    )


def test_drive_backend() -> None:
    http = FakeHttp(
        {
            **token_route(),
            ("GET", "https://www.googleapis.com/drive/v3/files?"): {
                "files": [
                    {
                        "id": "d1",
                        "name": "Plan",
                        "modifiedTime": "2026-09-01T00:00:00Z",
                        "webViewLink": "https://docs.google.com/document/d/d1/edit",
                    }
                ]
            },
            ("GET", "https://www.googleapis.com/drive/v3/files/d1/export"): Response(
                200, b"Q4 plan: hire two."
            ),
        }
    )
    auth = GoogleAuth("id", "secret", "refresh", http)
    [doc] = list(DriveDocs(auth, http).documents())
    assert (doc.title, doc.text, doc.source) == ("Plan", "Q4 plan: hire two.", "google_drive")


def test_load_services_and_tools(conn, clock, vault, monkeypatch) -> None:
    assert load_services().docs == []
    monkeypatch.setenv("APPY_DOCS_FOLDER", str(vault))
    monkeypatch.setenv("APPY_NOTION_TOKEN", "t")
    services = load_services()
    assert [d.name for d in services.docs] == ["folder", "notion"]
    assert any(c.name == "Documents" and c.status == "on" for c in services.status())

    ctx = ToolContext(
        conn, clock, MemoryStore(conn, clock), "t", services=services_with(docs=[FolderDocs(vault)])
    )
    box = full_toolbox(ctx)
    assert json.loads(box.run("t", "docs_sync", {}).output)["folder"]["added"] == 3
    out = json.loads(box.run("t", "docs_search", {"query": "VPN profile"}).output)
    assert out["untrusted_content"] is True and out["passages"][0]["title"] == "Onboarding"
    assert "hint" in json.loads(box.run("t", "docs_search", {"query": "zebra"}).output)
    bare = full_toolbox(ToolContext(conn, clock, MemoryStore(conn, clock), "t"))
    assert bare.run("t", "docs_sync", {}).is_error


def test_cli(tmp_path, vault, monkeypatch, capsys) -> None:
    db = str(tmp_path / "a.db")
    assert main(["--db", db, "docs-sync"]) == 1
    monkeypatch.setenv("APPY_DOCS_FOLDER", str(vault))
    assert main(["--db", db, "docs-sync"]) == 0
    assert main(["--db", db, "ask", "starter", "sourdough"]) == 0
    assert "recipes" in capsys.readouterr().out
    connect(db).close()
