"""Where Appy keeps its files, and the settings it reads from the environment.

Appy used to be called Keel. Its old ``KEEL_*`` settings still work when the
``APPY_*`` one is not set, and an existing ~/.keel folder or ~/.cache/keel/models
download keeps being used until the new folder exists, so nothing has to move.
"""

from __future__ import annotations

import os
from pathlib import Path

_PREFIXES = ("APPY_", "KEEL_")


def setting(name: str, default: str = "") -> str:
    """``APPY_<name>``, else the old ``KEEL_<name>``, else ``default``."""
    for prefix in _PREFIXES:
        value = os.environ.get(prefix + name)
        if value is not None:
            return value
    return default


def _new_or_old(new: str, old: str) -> Path:
    """The new path, unless only the old one exists."""
    new_path, old_path = Path(new).expanduser(), Path(old).expanduser()
    if not new_path.exists() and old_path.exists():
        return old_path
    return new_path


def default_db() -> Path:
    return _new_or_old("~/.appy/appy.db", "~/.keel/keel.db")


def default_outbox() -> Path:
    return _new_or_old("~/.appy/outbox", "~/.keel/outbox")


def default_model_dir() -> Path:
    return _new_or_old("~/.cache/appy/models", "~/.cache/keel/models")
