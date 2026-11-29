from __future__ import annotations

from datetime import datetime

import pytest

from appy.clock import FixedClock
from appy.db import connect
from appy.memory.store import MemoryStore
from appy.tools.builtin import builtin_tools
from appy.tools.registry import Toolbox, ToolContext

NOW = datetime(2026, 10, 1, 9, 0)


@pytest.fixture(autouse=True)
def _no_model_downloads(tmp_path_factory, monkeypatch):  # type: ignore[no-untyped-def]
    """Tests never download encoders: an empty model folder, and downloads forbidden."""
    monkeypatch.setenv("APPY_MODEL_DIR", str(tmp_path_factory.mktemp("models")))
    monkeypatch.setenv("APPY_OFFLINE", "1")


@pytest.fixture
def clock() -> FixedClock:
    return FixedClock(NOW)


@pytest.fixture
def conn():  # type: ignore[no-untyped-def]
    connection = connect(":memory:")
    yield connection
    connection.close()


@pytest.fixture
def store(conn, clock) -> MemoryStore:  # type: ignore[no-untyped-def]
    return MemoryStore(conn, clock)


@pytest.fixture
def toolbox(conn, clock, store) -> Toolbox:  # type: ignore[no-untyped-def]
    box = Toolbox(ToolContext(conn, clock, store, "test"))
    for tool in builtin_tools():
        box.register(tool)
    return box
