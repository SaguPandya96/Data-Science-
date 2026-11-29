from pathlib import Path

import pytest

from appy import settings


def test_new_setting_wins_and_old_keel_name_still_works(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("APPY_DB", raising=False)
    monkeypatch.delenv("KEEL_DB", raising=False)
    assert settings.setting("DB", "fallback") == "fallback"
    monkeypatch.setenv("KEEL_DB", "/old.db")
    assert settings.setting("DB") == "/old.db"
    monkeypatch.setenv("APPY_DB", "/new.db")
    assert settings.setting("DB") == "/new.db"


def test_an_existing_keel_folder_keeps_being_used(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    assert settings.default_db() == tmp_path / ".appy" / "appy.db"
    (tmp_path / ".keel").mkdir()
    (tmp_path / ".keel" / "keel.db").touch()
    assert settings.default_db() == tmp_path / ".keel" / "keel.db"
    (tmp_path / ".appy").mkdir()
    (tmp_path / ".appy" / "appy.db").touch()
    assert settings.default_db() == tmp_path / ".appy" / "appy.db"
