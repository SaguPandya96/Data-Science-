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
"""
