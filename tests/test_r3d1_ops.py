"""R3-d1 operations fixes, from the release-candidate review (migration and deploy lens).

 10. `recallkeeper migrate` honors the missing-database guard (it created a new empty database)
 11. `recallkeeper ingest-inbox` exits non-zero when an upkeep job fails (the timer said "ok")
 12. a database schema newer than the code is refused everywhere, the server included
 13. `restore --list` shows pre-rollback copies; runbook, README and instructions are current
"""

from __future__ import annotations

import json
import os
import socket
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from recallkeeper_mcp import cli as cli_mod
from recallkeeper_mcp import dbguard
from recallkeeper_mcp.dbguard import MISSING_SENTENCE
from recallkeeper_mcp.embeddings import EmbeddingService
from recallkeeper_mcp.migrations import MIGRATIONS, SchemaVersionError, apply_migrations
from recallkeeper_mcp.store import MemoryStore

ROOT = Path(__file__).resolve().parent.parent
TOP = max(m[0] for m in MIGRATIONS)


def disabled() -> EmbeddingService:
    return EmbeddingService(model_name="x", enabled=False, _model=None)


@pytest.fixture(autouse=True)
def _env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(dbguard.ALLOW_NEW_DB_ENV, raising=False)
    monkeypatch.delenv("RECALLKEEPER_ENTITY_LEARNING", raising=False)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        monkeypatch.setenv("RECALLKEEPER_PORT", str(sock.getsockname()[1]))
    monkeypatch.setenv("RECALLKEEPER_HOST", "127.0.0.1")
    monkeypatch.setattr(
        EmbeddingService, "create",
        classmethod(lambda cls, **kw: cls(model_name="x", enabled=False, _model=None)),
    )


def _cli(monkeypatch, capsys, *args: str) -> tuple[int, str]:
    monkeypatch.setattr("sys.argv", ["recallkeeper", *args])
    with pytest.raises(SystemExit) as exc:
        cli_mod.main()
    cap = capsys.readouterr()
    return int(exc.value.code or 0), cap.out + cap.err


def _used(data: Path) -> Path:
    db = data / "recallkeeper.db"
    s = MemoryStore(db, disabled())
    s.remember("The router is in the hall closet", "fact", "juno")
    s.close()
    assert dbguard.marker_path(db).exists()
    return db


def _lose(db: Path) -> None:
    for suffix in ("", "-wal", "-shm"):
        p = Path(str(db) + suffix)
        if p.exists():
            p.unlink()


# ------------------------------------------------------------------ 10. migrate and the guard


@pytest.mark.parametrize("extra", [(), ("--force",)])
def test_migrate_refuses_a_lost_database_in_a_used_folder(tmp_data, monkeypatch, capsys, extra) -> None:
    """Review migration F1: migrate created a new empty v8 database, and every guarded command
    passed after that."""
    db = _used(tmp_data)
    _lose(db)
    code, out = _cli(monkeypatch, capsys, "migrate", *extra)
    assert code == 2
    assert MISSING_SENTENCE in out and "--new-database" in out and "Traceback" not in out
    assert not db.exists()
    code, out = _cli(monkeypatch, capsys, "audit")
    assert code == 2 and MISSING_SENTENCE in out


def test_migrate_with_the_flag_or_the_variable_may_create(tmp_data, monkeypatch, capsys) -> None:
    db = _used(tmp_data)
    _lose(db)
    code, out = _cli(monkeypatch, capsys, "migrate", "--new-database")
    assert code == 0, out
    assert db.exists()
    _lose(db)
    monkeypatch.setenv(dbguard.ALLOW_NEW_DB_ENV, "1")
    code, out = _cli(monkeypatch, capsys, "migrate")
    assert code == 0, out
    assert db.exists()


def test_a_fresh_folder_still_migrates_without_the_flag(tmp_data, monkeypatch, capsys) -> None:
    db = tmp_data / "recallkeeper.db"
    assert not dbguard.marker_path(db).exists()
    code, out = _cli(monkeypatch, capsys, "migrate")
    assert code == 0, out
    assert db.exists()


def test_the_whole_story_on_a_scratch_folder(tmp_data, monkeypatch, capsys) -> None:
    """A used folder loses its database: every command refuses, migrate included; restore
    brings the data back; then migrate and the other commands work."""
    db = _used(tmp_data)
    backup = tmp_data.parent / "backup.db"
    con = sqlite3.connect(str(db))
    con.execute(f"VACUUM INTO '{backup}'")
    con.close()
    _lose(db)
    for args in (("migrate",), ("export",), ("upkeep",)):
        code, out = _cli(monkeypatch, capsys, *args)
        assert code == 2 and MISSING_SENTENCE in out, args
    assert not db.exists()
    code, out = _cli(monkeypatch, capsys, "restore", str(backup), "--yes")
    assert code == 0, out
    code, out = _cli(monkeypatch, capsys, "migrate")
    assert code == 0 and "up to date" in out, out
    code, out = _cli(monkeypatch, capsys, "export")
    assert code == 0 and "hall closet" in out


def test_readme_upgrade_steps_name_the_guard() -> None:
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "--new-database" in text


def test_ingest_inbox_exits_1_when_an_upkeep_job_fails(tmp_data, monkeypatch, capsys) -> None:
    """Review migration F2: the nightly timer exited 0 with failed upkeep jobs."""
    import recallkeeper_mcp.autoclose as ac
    import recallkeeper_mcp.summaries as sm

    _used(tmp_data)
    inbox = tmp_data / "inbox"
    inbox.mkdir()
    (inbox / "a.jsonl").write_text(json.dumps(
        {"content": "The spare key is under the blue pot", "source_ref": "j:1", "source_bot": "juno"}) + "\n",
        encoding="utf-8")

    def boom(*a, **k):
        raise RuntimeError("x")

    monkeypatch.setattr(sm, "run_summaries", boom)
    monkeypatch.setattr(ac, "auto_close_cards", boom)
    code, out = _cli(monkeypatch, capsys, "ingest-inbox")
    assert code == 1
    res = json.loads([line for line in out.splitlines() if line.startswith("{")][-1])
    assert res["errors"] == 0 and res["upkeep"]["summaries"] == {"error": "RuntimeError"}
    # The ingest itself was committed before the upkeep ran.
    s = MemoryStore(tmp_data / "recallkeeper.db", disabled())
    try:
        assert s._conn.execute(
            "SELECT COUNT(*) FROM memories WHERE content LIKE '%blue pot%'").fetchone()[0] == 1
    finally:
        s.close()
    code, _ = _cli(monkeypatch, capsys, "upkeep")
    assert code == 1


def test_ingest_inbox_exits_0_when_upkeep_is_fine(tmp_data, monkeypatch, capsys) -> None:
    _used(tmp_data)
    (tmp_data / "inbox").mkdir()
    code, out = _cli(monkeypatch, capsys, "ingest-inbox")
    assert code == 0, out


def _mark_newer(db: Path) -> None:
    con = sqlite3.connect(str(db))
    con.execute("INSERT INTO schema_migrations (version, name, applied_at) VALUES (?, 'future', 'x')", (TOP + 1,))
    con.commit()
    con.close()


def test_store_and_apply_migrations_refuse_a_newer_schema(tmp_data) -> None:
    """Review migration F3: the server path opened, read and wrote a database marked newer than the code."""
    db = _used(tmp_data)
    _mark_newer(db)
    with pytest.raises(SchemaVersionError, match="newer than this code"):
        MemoryStore(db, disabled())
    con = sqlite3.connect(str(db))
    try:
        with pytest.raises(SchemaVersionError):
            apply_migrations(con, db)
    finally:
        con.close()
    con = sqlite3.connect(str(db))
    assert con.execute("SELECT COUNT(*) FROM memories").fetchone()[0] == 1
    con.close()


_RUNNER = """
from recallkeeper_mcp.embeddings import EmbeddingService

def _no_model(local_files_only):
    raise RuntimeError("no embedding model in this test")

EmbeddingService._new_model = staticmethod(_no_model)
from recallkeeper_mcp.server import run_server
run_server()
"""


def test_serve_exits_2_on_a_newer_schema(tmp_path: Path) -> None:
    data = tmp_path / "used"
    data.mkdir()
    (data / "token").write_text("t" * 40 + "\n", encoding="utf-8")
    (data / "token").chmod(0o600)
    db = _used(data)
    _mark_newer(db)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    env = {k: v for k, v in os.environ.items() if k != dbguard.ALLOW_NEW_DB_ENV}
    env.update(RECALLKEEPER_DATA_DIR=str(data), RECALLKEEPER_TOKEN_FILE=str(data / "token"),
               RECALLKEEPER_TOKENS_DIR=str(data / "tokens"), RECALLKEEPER_PORT=str(port),
               RECALLKEEPER_HOST="127.0.0.1")
    proc = subprocess.run([sys.executable, "-c", _RUNNER], env=env, capture_output=True,
                          text=True, timeout=60)
    assert proc.returncode == 2, proc.stderr[-500:]
    last = [line for line in proc.stderr.splitlines() if line.strip()][-1]
    assert last.startswith(f"recallkeeper: schema v{TOP + 1} is newer than this code") and "newer checkout" in last
    assert "Traceback" not in proc.stderr


def test_restore_list_shows_pre_rollback_copies(tmp_data, monkeypatch, capsys) -> None:
    """Review migration F5: the pre-rollback copy, the only copy of v8-only data, was not listed."""
    from recallkeeper_mcp.migrations import rollback_migration

    db = _used(tmp_data)
    con = sqlite3.connect(str(db))
    rollback_migration(con, TOP, db)
    con.close()
    names = [p.name for p in (tmp_data / "backups").glob("pre-rollback-*.db")]
    assert names
    code, out = _cli(monkeypatch, capsys, "restore", "--list")
    assert code == 0 and all(n in out for n in names), out


def test_readme_counts_match_the_code() -> None:
    import re

    from recallkeeper_mcp.server import server_instructions

    text = (ROOT / "README.md").read_text(encoding="utf-8")
    words = len(server_instructions().split())
    m = re.search(r"about (\d+) words", text)
    assert m and abs(int(m.group(1)) - words) <= 10, (m and m.group(1), words)


def test_instructions_say_to_forget_a_wrong_value() -> None:
    """Review autonomy F8: a bot told that a stored value is wrong stored a new note instead."""
    from recallkeeper_mcp.server import server_instructions

    text = server_instructions()
    assert "forget" in text and "rejected" in text
    assert len(text.split()) < 460


def test_readme_tool_table_matches_the_tools(tmp_data) -> None:
    """Review lens 6 F7: the README tool table must list exactly the registered tools."""
    import asyncio
    import re

    from recallkeeper_mcp.config import Settings
    from recallkeeper_mcp.server import create_mcp_server

    store = MemoryStore(tmp_data / "recallkeeper.db", disabled())
    try:
        settings = Settings(data_dir=tmp_data, token_file=tmp_data / "token", host="127.0.0.1", port=47992,
                            max_content_bytes=4096, rate_limit_per_minute=1000)
        tools = {t.name for t in asyncio.run(create_mcp_server(settings, store).list_tools())}
    finally:
        store.close()
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    start = text.index("| `remember`")
    table = text[start:text.index("\n\n", start)]
    names = set(re.findall(r"^\| `([a-z_]+)` \|", table, re.M))
    assert names == tools, (sorted(names ^ tools))
