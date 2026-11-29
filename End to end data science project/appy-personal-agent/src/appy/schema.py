"""Tables for Appy's assistant features (mail, triage, reminders, expenses, trips and more).

Kept apart from ``appy.db``, which holds the tables the memory benchmark reads, so that a
new feature table never touches the benchmark's code. Every statement here must be
``CREATE ... IF NOT EXISTS``: ``appy.db.connect`` runs them on every open, so old databases
gain new tables without a migration step.
"""

from __future__ import annotations

FEATURE_SCHEMA = """
CREATE TABLE IF NOT EXISTS settings (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

-- A local copy of synced mail (appy.connectors.mail). Everything in it is untrusted text.
CREATE TABLE IF NOT EXISTS mail_messages (
    id             TEXT PRIMARY KEY,
    thread_id      TEXT NOT NULL,
    sender         TEXT NOT NULL,
    sender_address TEXT NOT NULL,
    to_addrs       TEXT NOT NULL,
    cc_addrs       TEXT NOT NULL,
    subject        TEXT NOT NULL,
    received_at    TEXT NOT NULL,
    snippet        TEXT NOT NULL,
    body           TEXT NOT NULL,
    html           TEXT NOT NULL,
    labels         TEXT NOT NULL,
    headers        TEXT NOT NULL,
    direction      TEXT NOT NULL,
    synced_at      TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS mail_received ON mail_messages(received_at);

-- Which message a draft replies to, so the reply lands in the same thread.
CREATE TABLE IF NOT EXISTS draft_threads (
    draft_id   INTEGER PRIMARY KEY REFERENCES drafts(id),
    message_id TEXT NOT NULL,
    thread_id  TEXT NOT NULL
);

-- Which local event came from which outside calendar (appy.connectors.calendar).
CREATE TABLE IF NOT EXISTS event_sources (
    event_id    INTEGER PRIMARY KEY REFERENCES events(id),
    provider    TEXT NOT NULL,
    external_id TEXT NOT NULL,
    UNIQUE (provider, external_id)
);
"""
