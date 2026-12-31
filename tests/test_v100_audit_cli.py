"""Regression tests for v1.0.0 GA Wave 1B CLI, repo_sync, and ops fixes."""

from __future__ import annotations

import json
import os
import re
import sqlite3
import sys
from pathlib import Path
from typing import Any

import pytest

from recallkeeper_mcp import cli, dblock, repo_sync, sensitivity
from recallkeeper_mcp.embeddings import EmbeddingService
from recallkeeper_mcp.store import MemoryStore

ROOT = Path(__file__).resolve().parent.parent
STATEFULSET = ROOT / "deploy" / "helm" / "recallkeeper" / "templates" / "statefulset.yaml"
WIN_SCRIPT = ROOT / "scripts" / "install-windows-tasks.ps1"


def _make_store(data_dir: Path) -> MemoryStore:
    data_dir.mkdir(parents=True, exist_ok=True)
    return MemoryStore(
        data_dir / "recallkeeper.db",
        EmbeddingService(model_name="unused", enabled=False),
        migrate=True,
        allow_create=True,
    )


def _run_cli(monkeypatch: pytest.MonkeyPatch, *argv: str) -> int:
    monkeypatch.setattr(sys, "argv", ["recallkeeper", *argv])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert isinstance(exc.value.code, int)
    return exc.value.code


def test_chunk_boundary_secret_blocked_in_single_section_rulebook(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    secret_key = "pass" + "word"
    secret_val = "Super" + "SecretValue12345!"
    (repo / "CLAUDE.md").write_text(
        "a" * 3994 + " " + f"{secret_key}: {secret_val}\n",
        encoding="utf-8",
    )
    store = _make_store(tmp_path / "data")
    try:
        res = repo_sync.sync_repo(store, repo)
        assert res["imported"] == 0
        assert res["secrets_blocked"] >= 1
        assert all(e["reason"] == "secret_blocked" for e in res["errors"])
        rows = store._conn.execute("SELECT content FROM memories").fetchall()
        assert all(secret_val not in str(r[0]) for r in rows)
    finally:
        store.close()


def test_sync_repo_cli_reports_errors_and_exits_nonzero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    data_dir = tmp_path / "data"
    store = _make_store(data_dir)
    store.close()
    monkeypatch.setenv("RECALLKEEPER_DATA_DIR", str(data_dir))

    repo = tmp_path / "repo"
    repo.mkdir()
    secret_key = "pass" + "word"
    secret_val = "Super" + "SecretValue12345!"
    (repo / "CLAUDE.md").write_text(f"API config: {secret_key}: {secret_val}\n", encoding="utf-8")
    (repo / "AGENTS.md").write_text("x" * (repo_sync.MAX_FILE_BYTES + 10), encoding="utf-8")

    code_human = _run_cli(monkeypatch, "sync-repo", str(repo))
    out_human = capsys.readouterr().out
    assert code_human == 1
    assert "errors 2" in out_human
    assert "secrets_blocked 1" in out_human

    code_json = _run_cli(monkeypatch, "sync-repo", str(repo), "--json")
    payload = json.loads(capsys.readouterr().out)
    assert code_json == 1
    assert payload["secrets_blocked"] == 1
    assert len(payload["errors"]) == 2
    assert secret_val not in json.dumps(payload)


def test_bulleted_adr_statuses_parsed_accurately(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    adr_dir = repo / "docs" / "adr"
    adr_dir.mkdir(parents=True)
    for label, expected_status in (
        ("- Accepted", "accepted"),
        ("* **Accepted**", "accepted"),
        ("+ [x] Deprecated", "deprecated"),
        ("1. Rejected", "rejected"),
    ):
        entries = repo_sync._parse_adr(
            "docs/adr/0001-choice.md",
            "0001-choice",
            f"# 0001 Choice\n\n## Status\n{label}\n\n## Decision\nUse X.\n",
            approve_decisions=False,
        )
        assert f"status:{expected_status}" in entries[0].tags
        expected_action = "retire" if expected_status in ("deprecated", "rejected") else "upsert"
        expected_kind = "decision" if expected_status in ("accepted", "deprecated", "rejected") else "note"
        assert entries[0].action == expected_action
        assert entries[0].kind == expected_kind

    store = _make_store(tmp_path / "data")
    try:
        (adr_dir / "0001-db.md").write_text(
            "# 0001 DB\n\n## Status\n- Accepted\n\n## Decision\nUse SQLite.\n",
            encoding="utf-8",
        )
        res1 = repo_sync.sync_repo(store, repo)
        assert res1["imported"] == 1
        row1 = store._conn.execute(
            "SELECT kind, requested_kind, tags, forgotten_at FROM memories "
            "WHERE source_ref = 'repo:docs/adr/0001-db.md'"
        ).fetchone()
        assert row1 is not None and row1["forgotten_at"] is None
        assert "status:accepted" in row1["tags"]
        assert row1["requested_kind"] == "decision" or row1["kind"] == "decision"

        res1_approved = repo_sync.sync_repo(store, repo, approve_decisions=True)
        assert res1_approved["superseded"] == 1
        row1a = store._conn.execute(
            "SELECT kind, provenance, forgotten_at FROM memories "
            "WHERE source_ref = 'repo:docs/adr/0001-db.md' AND superseded_by IS NULL"
        ).fetchone()
        assert row1a is not None and row1a["kind"] == "decision"
        assert row1a["provenance"] == "owner_words" and row1a["forgotten_at"] is None

        (adr_dir / "0001-db.md").write_text(
            "# 0001 DB\n\n## Status\n- Deprecated\n\n## Decision\nUse SQLite.\n",
            encoding="utf-8",
        )
        res2 = repo_sync.sync_repo(store, repo, approve_decisions=True)
        assert res2["retired"] == 1
        row2 = store._conn.execute(
            "SELECT forgotten_at FROM memories "
            "WHERE source_ref = 'repo:docs/adr/0001-db.md' AND superseded_by IS NULL"
        ).fetchone()
        assert row2 is not None and row2["forgotten_at"] is not None
    finally:
        store.close()


def test_repo_sync_reconciles_renamed_deleted_and_held_sections(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    agents = repo / "AGENTS.md"
    agents.write_text("## Old Rule\nAlways use v1.\n\n## Kept Rule\nKeep logs.\n", encoding="utf-8")

    store = _make_store(tmp_path / "data")
    try:
        assert repo_sync.sync_repo(store, repo)["imported"] == 2

        agents.write_text("## New Rule\nAlways use v2.\n\n## Kept Rule\nKeep logs.\n", encoding="utf-8")
        res = repo_sync.sync_repo(store, repo)
        assert res["imported"] == 1
        assert res["retired"] == 1
        active_refs = {
            str(r[0])
            for r in store._conn.execute(
                "SELECT source_ref FROM memories WHERE forgotten_at IS NULL AND superseded_by IS NULL"
            ).fetchall()
        }
        assert active_refs == {"repo:AGENTS.md#new-rule", "repo:AGENTS.md#kept-rule"}

        # A legal hold prevents retiring a removed section.
        kept_id = str(
            store._conn.execute(
                "SELECT id FROM memories WHERE source_ref = 'repo:AGENTS.md#kept-rule' "
                "AND forgotten_at IS NULL AND superseded_by IS NULL"
            ).fetchone()[0]
        )
        store._conn.execute("UPDATE memories SET legal_hold = 1 WHERE id = ?", (kept_id,))
        store._conn.commit()
        agents.write_text("## New Rule\nAlways use v2.\n", encoding="utf-8")
        res_hold = repo_sync.sync_repo(store, repo)
        assert any(e["reason"] == "legal_hold" for e in res_hold["errors"])
        still_active = store._conn.execute(
            "SELECT forgotten_at FROM memories WHERE id = ?", (kept_id,)
        ).fetchone()
        assert still_active is not None and still_active[0] is None

        # A file with a blocked secret must not retire previously synced sections.
        secret_key = "pass" + "word"
        secret_val = "Super" + "SecretValue12345!"
        agents.write_text(f"## New Rule\nAlways use v2.\n\n## Bad\n{secret_key}: {secret_val}\n", encoding="utf-8")
        res_sec = repo_sync.sync_repo(store, repo)
        assert res_sec["secrets_blocked"] == 1
        kept_still = store._conn.execute(
            "SELECT forgotten_at FROM memories WHERE id = ?", (kept_id,)
        ).fetchone()
        assert kept_still is not None and kept_still[0] is None
    finally:
        store.close()


def test_repo_sync_detects_cross_heading_conflicts_and_markdown_edges(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "AGENTS.md").write_text(
        "## Retry policy\nEnable retries with timeout 30 seconds.\n", encoding="utf-8"
    )
    (repo / "CLAUDE.md").write_text(
        "## Retries\nDisable retries with timeout 10 seconds.\n", encoding="utf-8"
    )
    store = _make_store(tmp_path / "data")
    try:
        res = repo_sync.sync_repo(store, repo, check_conflicts=True)
        assert len(res["conflicts"]) == 1
        assert set(res["conflicts"][0]["source_refs"]) == {
            "repo:AGENTS.md#retry-policy",
            "repo:CLAUDE.md#retries",
        }
    finally:
        store.close()

    # BOM frontmatter stripped and status preserved.
    fm, body = repo_sync._strip_frontmatter("\ufeff---\nstatus: accepted\n---\nBody\n")
    assert fm == {"status": "accepted"}
    assert body == "Body\n"

    # 4-backtick fence not closed by inner 3-backtick fence; info-string line does not close fence.
    secs = repo_sync._split_h2_sections(
        "## Example\n````markdown\n```md\n## Fake Heading\n```\n````\n"
    )
    assert len(secs) == 1
    assert secs[0][0] == "Example"
    assert "## Fake Heading" in secs[0][1]

    # O_BINARY passed to os.open when the platform defines it.
    seen_flags: list[int] = []
    real_open = os.open

    def _spy_open(path: str, flags: int, *args: Any, **kwargs: Any) -> int:
        seen_flags.append(flags)
        return real_open(path, flags, *args, **kwargs)

    sample = repo / "sample.md"
    sample.write_text("ok", encoding="utf-8")
    monkeypatch.setattr(repo_sync.os, "open", _spy_open)
    text, err = repo_sync._read_safe_utf8(repo, repo.resolve(), sample)
    assert err is None and text == "ok"
    assert seen_flags
    if hasattr(os, "O_BINARY"):
        assert seen_flags[0] & os.O_BINARY


def test_token_issue_accepts_all_enterprise_sensitivities(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    data_dir = tmp_path / "data"
    store = _make_store(data_dir)
    store.close()
    monkeypatch.setenv("RECALLKEEPER_DATA_DIR", str(data_dir))
    monkeypatch.setenv("RECALLKEEPER_TOKENS_DIR", str(data_dir / "tokens"))

    monkeypatch.setattr(cli, "_request_reload", lambda: None)

    # Verify CLI argparse and token_admin accept every class in sensitivity.RESTRICTED.
    assert set(sensitivity.RESTRICTED) >= {"internal", "confidential", "restricted", "medical", "id"}
    args = [
        "token-issue",
        "enterprise-bot",
        "--bot",
        "otto",
    ]
    for cls in sensitivity.RESTRICTED:
        args.extend(["--sensitivity-read", cls])

    code = _run_cli(monkeypatch, *args)
    err = capsys.readouterr().err
    assert "invalid choice" not in err
    assert code == 0, err
    policy = json.loads((data_dir / "tokens" / "enterprise-bot.policy.json").read_text(encoding="utf-8"))
    assert policy["sensitivity_read"] == list(sensitivity.RESTRICTED)


def test_backup_command_atomic_verified_guarded_and_rotated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    data_dir = tmp_path / "data"
    store = _make_store(data_dir)
    store.remember_detailed("Backup invariant row", "fact", "system", client_id="fleet")
    store.close()
    monkeypatch.setenv("RECALLKEEPER_DATA_DIR", str(data_dir))

    bkp_dir = tmp_path / "backups"
    bkp_dir.mkdir()
    # Unrelated pre-restore file must never be pruned.
    keep_me = bkp_dir / "pre-restore-20200101T000000Z.db"
    keep_me.write_bytes(b"keep")
    # Pre-seed old timestamped backups to verify rotation.
    for stamp in ("20260101T000000Z", "20260102T000000Z", "20260103T000000Z"):
        (bkp_dir / f"recallkeeper-{stamp}.db").write_bytes(b"old")

    code = _run_cli(monkeypatch, "backup", "--dir", str(bkp_dir), "--keep", "2", "--json")
    payload = json.loads(capsys.readouterr().out)
    assert code == 0
    dest = Path(payload["backup"])
    assert dest.is_file()
    assert payload["kept"] == 2
    assert len(payload["pruned"]) == 2
    assert keep_me.exists()
    assert not any(bkp_dir.glob(".recallkeeper-backup-*.tmp"))

    conn = sqlite3.connect(str(dest))
    try:
        assert conn.execute("PRAGMA journal_mode").fetchone()[0].lower() == "delete"
        assert [r[0] for r in conn.execute("PRAGMA integrity_check").fetchall()] == ["ok"]
        count = conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
        assert count == 1
    finally:
        conn.close()

    # Invalid keep rejected with exit 2.
    assert _run_cli(monkeypatch, "backup", "--dir", str(bkp_dir), "--keep", "0") == 2
    monkeypatch.setenv("RECALLKEEPER_BACKUP_KEEP", "notanint")
    assert _run_cli(monkeypatch, "backup", "--dir", str(bkp_dir)) == 2
    monkeypatch.delenv("RECALLKEEPER_BACKUP_KEEP", raising=False)

    # Corrupted backup staging fails integrity_check, exits 1, and leaves no temp file.
    real_connect = sqlite3.connect

    class _BadCheckConn:
        def __init__(self, inner: sqlite3.Connection) -> None:
            self._inner = inner

        def execute(self, sql: str, *args: Any) -> Any:
            if "integrity_check" in sql.lower():
                class _BadCur:
                    def fetchall(self) -> list[tuple[str]]:
                        return [("row corruption",)]
                return _BadCur()
            return self._inner.execute(sql, *args)

        def close(self) -> None:
            self._inner.close()

    def _corrupt_open(target: str, *args: Any, **kwargs: Any) -> Any:
        conn = real_connect(target, *args, **kwargs)
        if ".recallkeeper-backup-" in target:
            return _BadCheckConn(conn)
        return conn

    monkeypatch.setattr(sqlite3, "connect", _corrupt_open)
    assert _run_cli(monkeypatch, "backup", "--dir", str(bkp_dir)) == 1
    assert not any(bkp_dir.glob(".recallkeeper-backup-*.tmp"))
    monkeypatch.setattr(sqlite3, "connect", real_connect)

    # Restore-in-progress lock refuses backup with exit 2.
    def _locked(_path: Path, timeout_s: float = 30.0, poll_s: float = 0.1) -> int:
        raise dblock.RestoreInProgressError("restore in progress")

    monkeypatch.setattr(dblock, "acquire_shared", _locked)
    assert _run_cli(monkeypatch, "backup", "--dir", str(bkp_dir)) == 2

    # Missing DB in a used folder is refused by dbguard before creating any empty DB.
    (data_dir / "recallkeeper.db").unlink()
    assert _run_cli(monkeypatch, "backup", "--dir", str(bkp_dir)) == 2
    assert not (data_dir / "recallkeeper.db").exists()


def test_helm_statefulset_and_windows_tasks_hardening(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sts = STATEFULSET.read_text(encoding="utf-8")
    assert 'hasKey (.Values.env | default dict) "RECALLKEEPER_DATA_DIR"' in sts
    assert 'hasKey (.Values.env | default dict) "RECALLKEEPER_TOKEN_FILE"' in sts
    assert "memoryview(data)" in sts
    assert "while written < len(view):" in sts
    assert "finally:" in sts and "os.close(fd)" in sts

    # Extract and execute the copy-token snippet against a temp src/dst (including short writes).
    m = re.search(r"command:\n\s+- python\n\s+- -c\n\s+- \|-\n((?:              .*\n)+)", sts)
    assert m is not None
    snippet = "\n".join(line[14:] for line in m.group(1).splitlines())
    src = tmp_path / "src"
    src.mkdir()
    token_file = src / "token"
    token_bytes = b"tok-" + (b"x" * 100)
    token_file.write_bytes(token_bytes)
    dst = tmp_path / "dst-token"
    monkeypatch.setenv("TOKEN_KEY", "token")
    monkeypatch.setenv("TOKEN_DST", str(dst))
    patched_snippet = snippet.replace(
        "/var/run/secrets/recallkeeper-src/", src.as_posix() + "/"
    )
    if os.name == "nt":
        patched_snippet = patched_snippet.replace(
            "os.fchmod(fd, 0o600)",
            "getattr(os, 'fchmod', lambda _fd, _mode: None)(fd, 0o600)",
        )
    real_write = os.write

    def _short_write(fd: int, data: Any) -> int:
        return real_write(fd, bytes(data)[:7])

    monkeypatch.setattr(os, "write", _short_write)
    exec(compile(patched_snippet, "copy-token", "exec"), {})
    assert dst.read_bytes() == token_bytes
    if os.name != "nt":
        assert (dst.stat().st_mode & 0o777) == 0o600

    # Windows tasks script invokes recallkeeper backup via entry module and validates HostAddress.
    ps1 = WIN_SCRIPT.read_text(encoding="utf-8")
    assert "-m recallkeeper_mcp.entry backup" in ps1
    assert "sqlite3.connect" not in ps1
    assert r"\A(?:[A-Za-z0-9._-]+|[0-9A-Fa-f:]+|\[[0-9A-Fa-f:%._-]+\])\z" in ps1

    # Also verify no em/en dashes slipped into any touched files.
    for path in (
        STATEFULSET,
        WIN_SCRIPT,
        ROOT / "src" / "recallkeeper_mcp" / "repo_sync.py",
        ROOT / "src" / "recallkeeper_mcp" / "cli.py",
        Path(__file__),
    ):
        txt = path.read_text(encoding="utf-8")
        assert "\u2014" not in txt and "\u2013" not in txt, path


def test_cli_oauth_list_uses_postgres_and_sqlite_only_cmds_refuse_postgres(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    calls: list[tuple[str, Any]] = []

    class _FakeOAuth:
        def __init__(self, dsn: str) -> None:
            calls.append(("init", dsn))

        def list_grants(self) -> list[dict[str, Any]]:
            calls.append(("list", None))
            return [{
                "id": "grant-pg-1",
                "bot_client_id": "otto",
                "oauth_client_id": "client-1",
                "redirect_uri": "http://127.0.0.1:19999/cb",
                "created_at": 1700000000,
                "revoked": False,
            }]

        def close(self) -> None:
            calls.append(("close", None))

    import recallkeeper_mcp.oauth_store as oauth_mod

    monkeypatch.setattr(oauth_mod, "PostgresOAuthStore", _FakeOAuth, raising=False)
    monkeypatch.setenv("RECALLKEEPER_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("RECALLKEEPER_DATABASE_URL", "postgresql://rk:pw@127.0.0.1:5432/rk")

    assert _run_cli(monkeypatch, "oauth-list") == 0
    out = capsys.readouterr().out
    assert "grant-pg-1" in out and "bot=otto" in out and "status=active" in out
    assert calls == [
        ("init", "postgresql://rk:pw@127.0.0.1:5432/rk"),
        ("list", None),
        ("close", None),
    ]

    # Corrupt state in Postgres closes connection and exits 2.
    class _BadOAuth(_FakeOAuth):
        def list_grants(self) -> list[dict[str, Any]]:
            calls.append(("list_bad", None))
            raise ValueError("bad json")

    monkeypatch.setattr(oauth_mod, "PostgresOAuthStore", _BadOAuth, raising=False)
    assert _run_cli(monkeypatch, "oauth-list") == 2
    assert calls[-1] == ("close", None)

    # SQLite-only CLI commands fail cleanly with exit 2 and never open settings.db_path.
    md = tmp_path / "notes.md"
    md.write_text("- note\n", encoding="utf-8")
    for cmd_name, argv in (
        ("import", ("import", str(md))),
        ("secrets-scan", ("secrets-scan",)),
        ("rejected", ("rejected", "list")),
        ("export", ("export",)),
    ):
        assert _run_cli(monkeypatch, *argv) == 2
        err = capsys.readouterr().err
        assert f"{cmd_name} requires SQLite storage" in err
        assert "pw" not in err
    assert not (tmp_path / "recallkeeper.db").exists()
