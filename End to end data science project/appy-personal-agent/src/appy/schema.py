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

-- Promises: what the user owes people (i_owe) and what they are waiting on (owed_to_me).
CREATE TABLE IF NOT EXISTS commitments (
    id                INTEGER PRIMARY KEY,
    direction         TEXT NOT NULL CHECK (direction IN ('i_owe', 'owed_to_me')),
    person            TEXT NOT NULL,
    what              TEXT NOT NULL,
    due               TEXT,
    status            TEXT NOT NULL DEFAULT 'open',
    source_message_id TEXT,
    thread_id         TEXT,
    created_at        TEXT NOT NULL,
    resolved_at       TEXT,
    UNIQUE (source_message_id, what)
);

-- One-off reminders the user (or the agent, on their behalf) set.
CREATE TABLE IF NOT EXISTS reminders (
    id         INTEGER PRIMARY KEY,
    text       TEXT NOT NULL,
    remind_at  TEXT NOT NULL,
    status     TEXT NOT NULL DEFAULT 'pending',
    created_at TEXT NOT NULL,
    done_at    TEXT
);

-- Inbox triage: the user's own calls on one message, and on everything from a sender.
CREATE TABLE IF NOT EXISTS mail_triage (
    message_id TEXT PRIMARY KEY,
    label      TEXT NOT NULL CHECK (label IN ('urgent', 'needs_you', 'fyi', 'ignore')),
    set_at     TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS triage_rules (
    sender  TEXT PRIMARY KEY,
    label   TEXT NOT NULL CHECK (label IN ('urgent', 'needs_you', 'fyi', 'ignore')),
    set_at  TEXT NOT NULL
);

-- Expenses, mostly read from receipt emails. Amounts in cents.
CREATE TABLE IF NOT EXISTS expenses (
    id           INTEGER PRIMARY KEY,
    message_id   TEXT UNIQUE,
    merchant     TEXT NOT NULL,
    amount_cents INTEGER NOT NULL,
    currency     TEXT NOT NULL,
    spent_on     TEXT NOT NULL,
    category     TEXT NOT NULL,
    source       TEXT NOT NULL,
    created_at   TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS expenses_month ON expenses(spent_on);
-- The user's category for a merchant, applied to its later receipts.
CREATE TABLE IF NOT EXISTS expense_categories (
    merchant TEXT PRIMARY KEY,
    category TEXT NOT NULL,
    set_at   TEXT NOT NULL
);

-- Travel bookings read from confirmation emails. Times are local to the place.
CREATE TABLE IF NOT EXISTS bookings (
    id           INTEGER PRIMARY KEY,
    message_id   TEXT,
    kind         TEXT NOT NULL,
    title        TEXT NOT NULL,
    start        TEXT NOT NULL,
    end          TEXT,
    origin       TEXT NOT NULL,
    destination  TEXT NOT NULL,
    place        TEXT NOT NULL,
    confirmation TEXT NOT NULL,
    provider     TEXT NOT NULL,
    created_at   TEXT NOT NULL,
    UNIQUE (message_id, kind, start)
);

-- The user's edits to Appy's drafts, for learning how they write.
CREATE TABLE IF NOT EXISTS draft_edits (
    id            INTEGER PRIMARY KEY,
    draft_id      INTEGER NOT NULL REFERENCES drafts(id),
    original_body TEXT NOT NULL,
    final_body    TEXT NOT NULL,
    edited_at     TEXT NOT NULL
);

-- Passages of the user's documents (a folder, Notion, Google Drive), for questions.
CREATE TABLE IF NOT EXISTS doc_chunks (
    id        INTEGER PRIMARY KEY,
    source    TEXT NOT NULL,
    doc_id    TEXT NOT NULL,
    title     TEXT NOT NULL,
    url       TEXT NOT NULL,
    chunk     INTEGER NOT NULL,
    text      TEXT NOT NULL,
    modified  TEXT NOT NULL,
    synced_at TEXT NOT NULL,
    UNIQUE (source, doc_id, chunk)
);

-- Recent chat messages (Slack) from the channels the user picked.
CREATE TABLE IF NOT EXISTS chat_messages (
    id           TEXT PRIMARY KEY,
    platform     TEXT NOT NULL,
    channel      TEXT NOT NULL,
    channel_name TEXT NOT NULL,
    sender       TEXT NOT NULL,
    text         TEXT NOT NULL,
    sent_at      TEXT NOT NULL,
    thread       TEXT,
    synced_at    TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS chat_sent ON chat_messages(sent_at);
"""
