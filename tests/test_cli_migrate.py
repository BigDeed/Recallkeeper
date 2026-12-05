from __future__ import annotations

import socket
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from recallkeeper_mcp import cli
from recallkeeper_mcp.embeddings import EmbeddingService
from recallkeeper_mcp.migrations import (
    MIGRATIONS,
    SchemaVersionError,
    rollback_migration,
    schema_status,
)
from recallkeeper_mcp.store import MemoryStore

TOP = max(m[0] for m in MIGRATIONS)


@pytest.fixture(autouse=True)
def _no_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        EmbeddingService,
        "create",
        classmethod(lambda cls, **kw: cls(model_name="x", enabled=False, _model=None)),
    )


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(autouse=True)
def _port(monkeypatch: pytest.MonkeyPatch) -> int:
    port = _free_port()
    monkeypatch.setenv("RECALLKEEPER_PORT", str(port))
    return port


def _run(monkeypatch: pytest.MonkeyPatch, *argv: str) -> int:
    monkeypatch.setattr(sys, "argv", ["recallkeeper", *argv])
    with pytest.raises(SystemExit) as ei:
        cli.main()
    return int(ei.value.code or 0)


def _old_db(data: Path, down_to: int = TOP - 1) -> Path:
    db = data / "recallkeeper.db"
    st = MemoryStore(db, EmbeddingService(model_name="x", enabled=False))
    st.remember("The router is in the hall closet", "fact", "system")
    for v in range(TOP, down_to, -1):
        rollback_migration(st._conn, v, db)
    st.close()
    return db


def _versions(db: Path) -> list[int]:
    return schema_status(db).applied


def _backups(data: Path, prefix: str) -> list[Path]:
    d = data / "backups"
    return sorted(d.glob(f"{prefix}-*.db")) if d.exists() else []


@pytest.fixture
def old(tmp_data: Path) -> Path:
    db = _old_db(tmp_data)
    for f in (tmp_data / "backups").glob("*"):
        f.unlink()
    assert _versions(db) == list(range(1, TOP))
    return db


@pytest.mark.parametrize(
    "argv",
    [("secrets-scan",), ("export",), ("audit",), ("ingest-inbox",)],
)
def test_commands_exit_2_on_old_schema_and_write_nothing(
    monkeypatch: pytest.MonkeyPatch, tmp_data: Path, old: Path, argv: tuple[str, ...],
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert _run(monkeypatch, *argv) == 2
    err = capsys.readouterr().err
    assert f"schema v{TOP - 1}, code expects v{TOP}" in err
    assert "recallkeeper migrate" in err
    assert _versions(old) == list(range(1, TOP))
    assert _backups(tmp_data, "pre-migration") == []


def test_store_migrate_false_raises_before_writing(tmp_data: Path, old: Path) -> None:
    with pytest.raises(SchemaVersionError):
        MemoryStore(old, EmbeddingService(model_name="x", enabled=False), migrate=False)
    assert _versions(old) == list(range(1, TOP))
    assert _backups(tmp_data, "pre-migration") == []


def test_unknown_version_is_reported_and_blocks(
    monkeypatch: pytest.MonkeyPatch, tmp_data: Path
) -> None:
    db = tmp_data / "recallkeeper.db"
    MemoryStore(db, EmbeddingService(model_name="x", enabled=False)).close()
    import sqlite3

    c = sqlite3.connect(db)
    c.execute("INSERT INTO schema_migrations VALUES (?, 'future', 'now')", (TOP + 1,))
    c.commit()
    c.close()
    assert schema_status(db).unknown == [TOP + 1]
    assert _run(monkeypatch, "export") == 2


def test_migrate_applies_and_writes_pre_migration_backup(
    monkeypatch: pytest.MonkeyPatch, tmp_data: Path, old: Path
) -> None:
    assert _run(monkeypatch, "migrate") == 0
    assert _versions(old) == list(range(1, TOP + 1))
    assert len(_backups(tmp_data, "pre-migration")) == 1
    assert _run(monkeypatch, "secrets-scan") == 0  # gate now open


def test_status_lists_applied_and_pending(
    monkeypatch: pytest.MonkeyPatch, old: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _run(monkeypatch, "migrate", "--status") == 0
    out = capsys.readouterr().out
    assert f"pending: v{TOP}" in out
    assert "applied: v1" in out and f"v{TOP - 1}" in out
    assert _versions(old) == list(range(1, TOP))


def test_status_on_missing_db_says_new(
    monkeypatch: pytest.MonkeyPatch, tmp_data: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _run(monkeypatch, "migrate", "--status") == 0
    assert "new" in capsys.readouterr().out
    assert not (tmp_data / "recallkeeper.db").exists()


def test_rollback_needs_yes(monkeypatch: pytest.MonkeyPatch, tmp_data: Path) -> None:
    db = tmp_data / "recallkeeper.db"
    MemoryStore(db, EmbeddingService(model_name="x", enabled=False)).close()
    assert _run(monkeypatch, "migrate", "--rollback", str(TOP - 1)) == 2
    assert _versions(db) == list(range(1, TOP + 1))


class _Health(BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"{}")

    def log_message(self, *a: object) -> None:
        pass


@pytest.fixture
def stub_service(monkeypatch: pytest.MonkeyPatch):
    port = _free_port()
    monkeypatch.setenv("RECALLKEEPER_PORT", str(port))
    srv = HTTPServer(("127.0.0.1", port), _Health)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield port
    srv.shutdown()
    srv.server_close()


def test_rollback_refused_while_service_answers_unless_force(
    monkeypatch: pytest.MonkeyPatch, tmp_data: Path, stub_service: int
) -> None:
    db = tmp_data / "recallkeeper.db"
    st = MemoryStore(db, EmbeddingService(model_name="x", enabled=False))
    st.remember("A row so backups are taken", "fact", "system")
    st.close()
    assert _run(monkeypatch, "migrate", "--rollback", str(TOP - 1), "--yes") == 2
    assert _versions(db) == list(range(1, TOP + 1))
    assert _run(monkeypatch, "migrate", "--rollback", str(TOP - 1), "--yes", "--force") == 0
    assert _versions(db) == list(range(1, TOP))
    assert len(_backups(tmp_data, "pre-rollback")) == 1


def test_migrate_refused_while_service_answers_unless_force(
    monkeypatch: pytest.MonkeyPatch, tmp_data: Path, old: Path, stub_service: int
) -> None:
    assert _run(monkeypatch, "migrate") == 2
    assert _versions(old) == list(range(1, TOP))
    assert _run(monkeypatch, "migrate", "--force") == 0
    assert _versions(old) == list(range(1, TOP + 1))


def test_rollback_several_versions_writes_one_backup_each(
    monkeypatch: pytest.MonkeyPatch, tmp_data: Path
) -> None:
    db = tmp_data / "recallkeeper.db"
    st = MemoryStore(db, EmbeddingService(model_name="x", enabled=False))
    st.remember("A row so backups are taken", "fact", "system")
    st.close()
    assert _run(monkeypatch, "migrate", "--rollback", str(TOP - 2), "--yes") == 0
    assert _versions(db) == list(range(1, TOP - 1))
    assert len(_backups(tmp_data, "pre-rollback")) == 2


def test_fresh_data_dir_still_initializes_for_import_and_ingest(
    monkeypatch: pytest.MonkeyPatch, tmp_data: Path, tmp_path: Path
) -> None:
    f = tmp_path / "notes.md"
    f.write_text("- Always archive newsletters\n")
    assert _run(monkeypatch, "import", str(f)) == 0
    assert _versions(tmp_data / "recallkeeper.db") == list(range(1, TOP + 1))
    (tmp_data / "recallkeeper.db").unlink()
    for side in tmp_data.glob("recallkeeper.db-*"):
        side.unlink()
    # The folder was used (R3-a2 marker), so a lost database is refused, not re-created.
    monkeypatch.delenv("RECALLKEEPER_ALLOW_NEW_DB", raising=False)
    assert _run(monkeypatch, "ingest-inbox") == 2
    assert not (tmp_data / "recallkeeper.db").exists()
    # A truly fresh folder (no marker) still initializes.
    (tmp_data / ".initialized").unlink()
    assert _run(monkeypatch, "ingest-inbox") == 0
    assert _versions(tmp_data / "recallkeeper.db") == list(range(1, TOP + 1))


def test_restore_is_not_blocked_by_the_gate(
    monkeypatch: pytest.MonkeyPatch, tmp_data: Path, old: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = _run(monkeypatch, "restore", "--list")
    assert code != 2 or "schema v" not in capsys.readouterr().err
    assert _versions(old) == list(range(1, TOP))
