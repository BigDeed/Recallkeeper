"""Upgrades from the pre-rename install must keep working.

The project shipped as "neuralink-mcp" before the rename. An install that upgrades in place
still has NEURALINK_* settings in its unit files, its database in the old directory, and rows
written by the "neuralink" bot. None of that may silently break, and none of it may make the
store look empty.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from recallkeeper_mcp import config
from recallkeeper_mcp.bots import LEGACY_AUTHOR_ALIASES, author_match_slugs, require_bot
from recallkeeper_mcp.embeddings import EmbeddingService
from recallkeeper_mcp.store import MemoryStore

NO_EMBEDDINGS = EmbeddingService(model_name="disabled", enabled=False, _model=None)


@pytest.fixture(autouse=True)
def _clear_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "DATA_DIR", "TOKEN_FILE", "TOKENS_DIR", "HOST", "PORT", "ALLOWED_HOSTS",
        "ALLOW_NEW_DB", "ENTITY_LEARNING", "MAX_CONTENT_BYTES", "RATE_LIMIT_PER_MINUTE",
    ):
        monkeypatch.delenv(config.ENV_PREFIX + name, raising=False)
        monkeypatch.delenv(config.LEGACY_ENV_PREFIX + name, raising=False)


def test_legacy_env_var_is_read_when_new_one_is_absent(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NEURALINK_PORT", "47900")
    assert config.env("PORT") == "47900"


def test_new_env_var_wins_over_legacy(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NEURALINK_PORT", "47900")
    monkeypatch.setenv("RECALLKEEPER_PORT", "47901")
    assert config.env("PORT") == "47901"


def test_blank_new_value_falls_back_to_legacy(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RECALLKEEPER_PORT", "   ")
    monkeypatch.setenv("NEURALINK_PORT", "47900")
    assert config.env("PORT") == "47900"


def test_env_default_when_neither_is_set() -> None:
    assert config.env("PORT", "47840") == "47840"
    assert config.env("PORT") is None


def test_load_settings_accepts_legacy_names(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NEURALINK_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("NEURALINK_PORT", "47920")
    settings = config.load_settings()
    assert settings.data_dir == tmp_path
    assert settings.port == 47920


def test_existing_legacy_database_is_preferred(tmp_path: Path) -> None:
    (tmp_path / "neuralink.db").write_bytes(b"")
    assert config.existing_db_name(tmp_path) == "neuralink.db"


def test_new_database_name_is_used_for_a_fresh_directory(tmp_path: Path) -> None:
    assert config.existing_db_name(tmp_path) == "recallkeeper.db"


def test_db_path_follows_the_database_that_is_there(tmp_path: Path) -> None:
    (tmp_path / "neuralink.db").write_bytes(b"")
    settings = config.Settings(
        data_dir=tmp_path, token_file=tmp_path / "token", host="127.0.0.1", port=47899,
        max_content_bytes=65536, rate_limit_per_minute=120,
    )
    assert settings.db_path == tmp_path / "neuralink.db"


def test_platform_data_dir_is_used_when_no_legacy_install_exists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(config, "LEGACY_DEFAULT_DATA_DIR", str(tmp_path / "old-nonexistent"))
    monkeypatch.setattr(config, "_platform_data_dir", lambda: tmp_path / "new")
    assert config.default_data_dir() == tmp_path / "new"


def test_legacy_data_dir_is_kept_when_it_holds_a_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    old = tmp_path / "old"
    old.mkdir()
    (old / "neuralink.db").write_bytes(b"")
    monkeypatch.setattr(config, "LEGACY_DEFAULT_DATA_DIR", str(old))
    monkeypatch.setattr(config, "_platform_data_dir", lambda: tmp_path / "new")
    assert config.default_data_dir() == old


def test_new_data_dir_wins_once_it_holds_a_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    old = tmp_path / "old"
    old.mkdir()
    (old / "neuralink.db").write_bytes(b"")
    new = tmp_path / "new"
    new.mkdir()
    (new / ".initialized").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(config, "LEGACY_DEFAULT_DATA_DIR", str(old))
    monkeypatch.setattr(config, "_platform_data_dir", lambda: new)
    assert config.default_data_dir() == new


def test_legacy_bot_name_resolves_to_the_new_slug() -> None:
    assert require_bot("neuralink") == "recallkeeper"
    assert require_bot("Recallkeeper") == "recallkeeper"
    assert require_bot("recallkeeper") == "recallkeeper"


def test_author_match_covers_rows_written_before_the_rename() -> None:
    assert LEGACY_AUTHOR_ALIASES["recallkeeper"] == ("neuralink",)
    assert author_match_slugs("recallkeeper") == ["recallkeeper", "neuralink"]


def test_other_bots_have_no_legacy_aliases() -> None:
    assert author_match_slugs("juno") == ["juno"]


def test_legacy_authored_row_stays_visible_to_its_author(tmp_path: Path) -> None:
    """A medical row written as "neuralink" must still be readable as "recallkeeper"."""
    store = MemoryStore(tmp_path / "t.db", NO_EMBEDDINGS)
    try:
        row_id = store.remember(
            "Owner keeps the spare key with the neighbor", kind="fact",
            source_bot="neuralink", sensitivity="medical",
        )
        seen = store.recall("spare key", viewer="recallkeeper")
        assert [r["id"] for r in seen] == [row_id]
    finally:
        store.close()


def test_legacy_authored_row_is_invisible_to_an_unrelated_bot(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path / "t.db", NO_EMBEDDINGS)
    try:
        store.remember(
            "Owner keeps the spare key with the neighbor", kind="fact",
            source_bot="neuralink", sensitivity="medical",
        )
        assert store.recall("spare key", viewer="pike") == []
    finally:
        store.close()
