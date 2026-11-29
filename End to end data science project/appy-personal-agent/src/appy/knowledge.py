"""Questions over the user's own documents and notes.

``sync`` copies documents from the connected backends (a folder, Notion, Google Drive)
into ``doc_chunks``, split on paragraphs into passages of about a screen each. ``search``
ranks those passages, and Appy's own notes, with the same BM25 and synonym expansion that
memory recall uses. The agent answers from the passages and names the document each fact
came from; with no model at all, ``appy ask`` prints the best passages.
"""

from __future__ import annotations

import re
import sqlite3
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime

from appy.connectors.docs import DocsBackend, Document
from appy.memory.retrieval import bm25_scores
from appy.memory.text import expand

CHUNK_CHARS = 1200


@dataclass(frozen=True)
class Passage:
    title: str
    source: str
    url: str
    text: str
    score: float

    def as_dict(self) -> dict[str, str | float]:
        return {
            "title": self.title,
            "source": self.source,
            "url": self.url,
            "text": self.text,
            "score": round(self.score, 2),
        }


def chunks(text: str, size: int = CHUNK_CHARS) -> list[str]:
    """Paragraph-aligned passages; a heading stays with the text under it."""
    parts = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    found: list[str] = []
    current = ""
    for part in parts:
        while len(part) > size:  # one huge paragraph: cut at a sentence end if possible
            cut = part.rfind(". ", 0, size)
            cut = cut + 1 if cut > size // 2 else size
            if current:
                found.append(current)
                current = ""
            found.append(part[:cut].strip())
            part = part[cut:].strip()
        if current and len(current) + len(part) + 2 > size and not current.startswith("#"):
            found.append(current)
            current = part
        else:
            current = f"{current}\n\n{part}" if current else part
    if current:
        found.append(current)
    return found


def sync(conn: sqlite3.Connection, backend: DocsBackend, now: datetime) -> dict[str, int]:
    """Bring the local copy of one backend's documents up to date."""
    seen: set[str] = set()
    added = updated = 0
    docs: Iterable[Document] = backend.documents()
    with conn:
        for doc in docs:
            seen.add(doc.id)
            known = conn.execute(
                "SELECT modified FROM doc_chunks WHERE source = ? AND doc_id = ? LIMIT 1",
                (backend.name, doc.id),
            ).fetchone()
            if known and known["modified"] == doc.modified.isoformat():
                continue
            conn.execute(
                "DELETE FROM doc_chunks WHERE source = ? AND doc_id = ?", (backend.name, doc.id)
            )
            for index, text in enumerate(chunks(doc.text)):
                conn.execute(
                    "INSERT INTO doc_chunks (source, doc_id, title, url, chunk, text, modified,"
                    " synced_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        backend.name,
                        doc.id,
                        doc.title,
                        doc.url,
                        index,
                        text,
                        doc.modified.isoformat(),
                        now.isoformat(),
                    ),
                )
            if known:
                updated += 1
            else:
                added += 1
        gone = [
            row["doc_id"]
            for row in conn.execute(
                "SELECT DISTINCT doc_id FROM doc_chunks WHERE source = ?", (backend.name,)
            )
            if row["doc_id"] not in seen
        ]
        for doc_id in gone:
            conn.execute(
                "DELETE FROM doc_chunks WHERE source = ? AND doc_id = ?", (backend.name, doc_id)
            )
    return {"added": added, "updated": updated, "removed": len(gone)}


def search(conn: sqlite3.Connection, query: str, k: int = 5) -> list[Passage]:
    """The passages that best answer ``query``, from documents and Appy's notes."""
    candidates = [
        Passage(r["title"], r["source"], r["url"], r["text"], 0.0)
        for r in conn.execute("SELECT title, source, url, text FROM doc_chunks")
    ] + [
        Passage(r["title"], "notes", f"appy:note/{r['id']}", r["body"], 0.0)
        for r in conn.execute("SELECT id, title, body FROM notes")
    ]
    if not candidates or not query.strip():
        return []
    scores = bm25_scores([f"{p.title}\n{p.text}" for p in candidates], expand(query))
    ranked = sorted(zip(scores, candidates, strict=True), key=lambda pair: -pair[0])
    return [
        Passage(p.title, p.source, p.url, p.text, score)
        for score, p in ranked[:k]
        if score > 0  # at least one word of the question appears
    ]


def stats(conn: sqlite3.Connection) -> dict[str, int]:
    return {
        row["source"]: row["docs"]
        for row in conn.execute(
            "SELECT source, COUNT(DISTINCT doc_id) AS docs FROM doc_chunks GROUP BY source"
        )
    }
