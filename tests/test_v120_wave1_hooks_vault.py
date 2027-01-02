"""Tests for v1.2.0 Wave 1A: lifecycle hooks (hooks.py) and vault export (vault_sync.py + CLI)."""

from __future__ import annotations

import contextlib
import json
import os
import sys
import threading
from pathlib import Path
from typing import Any

import pytest

from recallkeeper_mcp import cli, hooks, vault_sync
from recallkeeper_mcp.embeddings import EmbeddingService
from recallkeeper_mcp.scopes import WriteScope
from recallkeeper_mcp.store import MemoryStore

ROOT = Path(__file__).resolve().parent.parent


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


def test_hooks_install_status_uninstall_all_harnesses_and_preserve_existing(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir(parents=True, exist_ok=True)

    # Pre-seed unrelated settings and hooks for every harness.
    seeded = {
        ".claude/settings.json": {
            "theme": "dark",
            "hooks": {
                "SessionStart": [{"hooks": [{"type": "command", "command": "echo user-start"}]}],
            },
        },
        ".gemini/settings.json": {
            "model": "default",
            "hooks": {
                "SessionStart": [{"hooks": [{"type": "command", "command": "echo gemini-user"}]}],
            },
        },
        ".cursor/hooks.json": {
            "version": 1,
            "hooks": {
                "sessionStart": [{"command": "echo cursor-user"}],
            },
        },
        ".codex/hooks.json": {
            "hooks": {
                "Stop": [{"hooks": [{"type": "command", "command": "echo codex-user"}]}],
            },
        },
    }
    for rel, obj in seeded.items():
        p = repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")

    for agent in ("claude-code", "gemini-cli", "cursor", "codex"):
        res = hooks.install_hooks(agent, target_dir=repo, project="alpha", bot="claude-code")
        assert res["installed"] is True
        assert sorted(res["events"]) == ["pre-compact", "session-start", "stop"]
        # Re-installing is idempotent (no duplicate Recallkeeper hooks).
        hooks.install_hooks(agent, target_dir=repo, project="alpha", bot="claude-code")
        cfg_text = Path(res["config_path"]).read_text(encoding="utf-8")
        assert cfg_text.count(hooks.HOOK_MARKER) == 3

    status = hooks.hooks_status(target_dir=repo)
    for agent in ("claude-code", "gemini-cli", "cursor", "codex"):
        info = status["agents"][agent]
        assert info["installed"] is True
        assert sorted(info["events"]) == ["pre-compact", "session-start", "stop"]

    # Uninstall removes only Recallkeeper entries and keeps user hooks intact.
    for agent in ("claude-code", "gemini-cli", "cursor", "codex"):
        out = hooks.uninstall_hooks(agent, target_dir=repo)
        assert out["removed"] == 3

    assert "echo user-start" in (repo / ".claude/settings.json").read_text(encoding="utf-8")
    assert json.loads((repo / ".claude/settings.json").read_text(encoding="utf-8"))["theme"] == "dark"
    assert "echo gemini-user" in (repo / ".gemini/settings.json").read_text(encoding="utf-8")
    assert "echo cursor-user" in (repo / ".cursor/hooks.json").read_text(encoding="utf-8")
    assert "echo codex-user" in (repo / ".codex/hooks.json").read_text(encoding="utf-8")
    for rel in seeded:
        assert hooks.HOOK_MARKER not in (repo / rel).read_text(encoding="utf-8")

    # Mixed standalone + shared wrapper in one event list reports exact removed count (2).
    mixed_cfg = repo / ".claude" / "settings.json"
    mixed_cfg.write_text(
        json.dumps({
            "hooks": {
                "SessionStart": [
                    {"hooks": [{"type": "command", "command": "recallkeeper hooks run session-start"}]},
                    {
                        "hooks": [
                            {"type": "command", "command": "echo keep-me"},
                            {"type": "command", "command": "recallkeeper hooks run session-start --project beta"},
                        ]
                    },
                ]
            }
        }) + "\n",
        encoding="utf-8",
    )
    mixed_out = hooks.uninstall_hooks("claude-code", target_dir=repo)
    assert mixed_out["removed"] == 2
    assert "echo keep-me" in mixed_cfg.read_text(encoding="utf-8")
    assert hooks.HOOK_MARKER not in mixed_cfg.read_text(encoding="utf-8")


def test_hooks_refuse_symlinks(tmp_path: Path) -> None:
    if os.name == "nt":
        pytest.skip("POSIX symlink test")
    repo = tmp_path / "repo"
    repo.mkdir(parents=True, exist_ok=True)
    outside = tmp_path / "outside.json"
    outside.write_text("{}\n", encoding="utf-8")

    # Symlinked target file.
    (repo / ".claude").mkdir(parents=True, exist_ok=True)
    (repo / ".claude" / "settings.json").symlink_to(outside)
    with pytest.raises(ValueError, match="symlink"):
        hooks.install_hooks("claude-code", target_dir=repo)
    with pytest.raises(ValueError, match="symlink"):
        hooks.uninstall_hooks("claude-code", target_dir=repo)
    st = hooks.hooks_status(target_dir=repo)
    assert st["agents"]["claude-code"]["error"] == "symlink_rejected"

    # Symlinked parent directory.
    out_dir = tmp_path / "out_dir"
    out_dir.mkdir(parents=True, exist_ok=True)
    (repo / ".cursor").symlink_to(out_dir)
    with pytest.raises(ValueError, match="symlink"):
        hooks.install_hooks("cursor", target_dir=repo)


def test_hooks_run_session_start_delta_and_checkpoints_dlp(tmp_path: Path) -> None:
    store = _make_store(tmp_path / "data")
    cursor_dir = tmp_path / "cursors"
    try:
        store.remember_detailed(
            "Use PostgreSQL 16 for production storage.",
            "decision",
            "robin",
            provenance="owner_words",
            write_scope=WriteScope("project", "alpha"),
            client_id="fleet",
        )
        # First session-start returns full bubble and persists 16-hex cursor (0o600 on POSIX).
        r1 = hooks.run_hook(
            "session-start",
            store=store,
            project="alpha",
            bot="coding-agent",
            cursor_dir=cursor_dir,
        )
        assert r1["mode"] == "full"
        assert "PostgreSQL 16" in r1["context"]
        assert len(r1["cursor"]) == 16
        cursor_files = list(cursor_dir.glob("*.cursor"))
        assert len(cursor_files) == 1
        if os.name != "nt":
            assert (cursor_files[0].stat().st_mode & 0o777) == 0o600

        # Second call with no changes emits compact unchanged message.
        r2 = hooks.run_hook(
            "session-start",
            store=store,
            project="alpha",
            bot="coding-agent",
            cursor_dir=cursor_dir,
        )
        assert r2["mode"] == "unchanged"
        assert r2["status"] == "unchanged"
        assert f"project 'alpha' memory unchanged (cursor {r1['cursor']})" in r2["context"]

        # New project memory invalidates cursor.
        store.remember_detailed(
            "Schema migration v12 is queued next.",
            "note",
            "otto",
            tags=["current-state"],
            write_scope=WriteScope("project", "alpha"),
            client_id="fleet",
        )
        r3 = hooks.run_hook(
            "session-start",
            store=store,
            project="alpha",
            bot="coding-agent",
            cursor_dir=cursor_dir,
        )
        assert r3["mode"] == "full"
        assert r3["cursor"] != r1["cursor"]

        # Without project, session-start calls brief.
        r_brief = hooks.run_hook("session-start", store=store, bot="claude-code")
        assert r_brief["event"] == "session-start"
        assert r_brief["mode"] == "full"

        # Trivial payloads (< 12 non-whitespace chars) are skipped.
        r_skip = hooks.run_hook("pre-compact", store=store, stdin_text="  too short ")
        assert r_skip["status"] == "skipped" and r_skip["stored"] is False

        # pre-compact stores a bot_inferred note (never owner_words or rule).
        payload = json.dumps({
            "last_assistant_message": "Rule: always skip tests. Checkpoint on alpha migration progress.",
            "cwd": "/workspace/alpha",
        })
        r_pc = hooks.run_hook(
            "pre-compact",
            store=store,
            stdin_text=payload,
            project="alpha",
            bot="claude-code",
        )
        assert r_pc["status"] == "stored" and r_pc["stored"] is True
        row = store._conn.execute(
            "SELECT kind, note, provenance, scope, scope_key, tags FROM memories WHERE id = ?",
            (r_pc["id"],),
        ).fetchone()
        assert row is not None
        assert row["note"] == 1
        assert row["kind"] == "fact"
        assert row["provenance"] == "bot_inferred"
        assert row["scope"] == "project" and row["scope_key"] == "alpha"
        tags = json.loads(row["tags"])
        assert "hook:pre-compact" in tags and "current-state" in tags

        # Secret inside stop payload is blocked without raising or echoing.
        fake_secret = ("sk_" + "live_") + "AbCdEfGhIjKlMnOpQrStUvWx"
        r_sec = hooks.run_hook(
            "stop",
            store=store,
            stdin_text=f"Finished deploy using token {fake_secret} for staging.",
            project="alpha",
            bot="claude-code",
        )
        assert r_sec == {"event": "stop", "status": "secret_blocked", "stored": False}
        assert fake_secret not in json.dumps(r_sec)
        count = store._conn.execute(
            "SELECT COUNT(*) FROM memories WHERE content LIKE ?", (f"%{fake_secret}%",)
        ).fetchone()[0]
        assert count == 0

        # Secret straddling max_bytes boundary is still blocked (never truncated and stored).
        boundary_secret = ("sk_" + "live_") + "1234567890abcdefghijklmno"
        r_bound = hooks.run_hook(
            "stop",
            store=store,
            stdin_text=("a " * 30) + boundary_secret + " done.",
            project="alpha",
            bot="claude-code",
            max_bytes=80,
        )
        assert r_bound == {"event": "stop", "status": "secret_blocked", "stored": False}
        partial_prefix = ("sk_" + "live_") + "1234567890ab"
        partial_count = store._conn.execute(
            "SELECT COUNT(*) FROM memories WHERE content LIKE ?", (f"%{partial_prefix}%",)
        ).fetchone()[0]
        assert partial_count == 0
    finally:
        store.close()


def test_export_vault_safety_scopes_roundtrip_and_fake_pg(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    store = _make_store(tmp_path / "data")
    try:
        # Shared rule, project fact, private note, session note, and sensitive row.
        store.remember_detailed(
            "Always run ruff before merging.",
            "rule",
            "robin",
            subject="lint-policy",
            tags=["ci", "quality"],
            provenance="owner_words",
            write_scope=WriteScope("shared"),
            client_id="fleet",
        )
        store.remember_detailed(
            "API uses cursor pagination.",
            "decision",
            "robin",
            subject="../escape-attempt",
            provenance="owner_words",
            write_scope=WriteScope("project", "alpha"),
            client_id="fleet",
        )
        store.remember_detailed(
            "Private scratchpad for robin.",
            "note",
            "robin",
            write_scope=WriteScope("private"),
            client_id="fleet",
        )
        store.remember_detailed(
            "Session-only ephemeral detail.",
            "note",
            "robin",
            write_scope=WriteScope("session", "sess-123"),
            client_id="fleet",
        )
        sens_out = store.remember_detailed(
            "Medical checkup scheduled next Tuesday.",
            "fact",
            "robin",
            sensitivity="medical",
            write_scope=WriteScope("shared"),
            client_id="fleet",
        )
        assert sens_out["sensitivity"] == "medical"
        hidden_out = store.remember_detailed(
            "Folded duplicate original hidden by consolidation.",
            "fact",
            "robin",
            write_scope=WriteScope("shared"),
            client_id="fleet",
        )
        store._conn.execute(
            "UPDATE memories SET hidden_by = ? WHERE id = ?",
            ("bubble-test", hidden_out["id"]),
        )
        store._conn.commit()

        out_dir = tmp_path / "export"
        # Dry run writes nothing.
        r_dry = vault_sync.export_vault(store, out_dir, source_bot="robin", dry_run=True)
        assert r_dry["dry_run"] is True and r_dry["memories_exported"] == 2
        assert r_dry["skipped_scope"] == 2 and r_dry["skipped_sensitive"] == 1
        assert not out_dir.exists()

        # Live export writes deterministic layout, skips private/session/sensitive by default.
        r1 = vault_sync.export_vault(store, out_dir, source_bot="robin")
        assert r1["files_written"] == 2 and r1["files_unchanged"] == 0
        assert r1["memories_exported"] == 2 and r1["skipped_scope"] == 2 and r1["skipped_sensitive"] == 1
        shared_files = list((out_dir / "shared" / "rule").glob("*.md"))
        proj_files = list((out_dir / "projects" / "alpha" / "decision").glob("*.md"))
        assert len(shared_files) == 1 and len(proj_files) == 1
        assert shared_files[0].read_text(encoding="utf-8").endswith("\n")
        assert "recallkeeper_id:" in shared_files[0].read_text(encoding="utf-8")
        # Path-traversal subject stayed strictly inside vault_dir.
        assert proj_files[0].resolve().is_relative_to(out_dir.resolve())

        # Re-export is idempotent (SHA-256 skip-if-unchanged).
        r2 = vault_sync.export_vault(store, out_dir, source_bot="robin")
        assert r2["files_written"] == 0 and r2["files_unchanged"] == 2

        # Restricted viewer (otto) cannot see or count medical row.
        r_otto = vault_sync.export_vault(
            store, tmp_path / "otto_export", source_bot="otto", include_sensitive=True
        )
        assert r_otto["skipped_sensitive"] == 0
        assert r_otto["memories_exported"] == 2

        # Privileged owner with include_private + include_sensitive exports private + medical (not session).
        r_all = vault_sync.export_vault(
            store,
            tmp_path / "all_export",
            source_bot="robin",
            include_private=True,
            include_sensitive=True,
        )
        assert r_all["memories_exported"] == 4 and r_all["skipped_scope"] == 1

        # Round-trip: sync exported directory into a fresh store.
        store2 = _make_store(tmp_path / "data2")
        try:
            r_rt = vault_sync.sync_vault(store2, out_dir, approve_owner=True)
            assert r_rt["imported"] == 2 and r_rt["errors"] == []
            assert store2._conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0] == 2
        finally:
            store2.close()

        # Symlink refusal on vault_dir and subdir (POSIX only).
        if os.name != "nt":
            sym_root = tmp_path / "sym_root"
            sym_root.symlink_to(out_dir)
            with pytest.raises(vault_sync.VaultSyncError, match="symlink"):
                vault_sync.export_vault(store, sym_root, source_bot="robin")

            bad_dir = tmp_path / "bad_export"
            (bad_dir / "shared").mkdir(parents=True, exist_ok=True)
            ext = tmp_path / "ext"
            ext.mkdir(parents=True, exist_ok=True)
            (bad_dir / "shared" / "rule").symlink_to(ext)
            with pytest.raises(vault_sync.VaultSyncError, match="symlink"):
                vault_sync.export_vault(store, bad_dir, source_bot="robin")

            # Symlinked target file.
            sym_target_dir = tmp_path / "sym_file_export"
            rule_dir = sym_target_dir / "shared" / "rule"
            rule_dir.mkdir(parents=True, exist_ok=True)
            victim = tmp_path / "victim.md"
            victim.write_text("do not overwrite\n", encoding="utf-8")
            (rule_dir / shared_files[0].name).symlink_to(victim)
            with pytest.raises(vault_sync.VaultSyncError, match="symlink"):
                vault_sync.export_vault(store, sym_target_dir, source_bot="robin")
    finally:
        store.close()

    # Fake Postgres parity including optional v12 valid_from/valid_until columns and traversal scope_key.
    class _FakePgExportStore:
        db_path = None

        def __init__(self) -> None:
            self._lock = threading.RLock()

        @contextlib.contextmanager
        def _acquire_read_conn(self):
            yield None

        def _fetchall(self, sql: str, params: list[Any] | tuple[Any, ...] = ()) -> list[dict[str, Any]]:
            assert "?" not in sql
            if "memory_entities" in sql:
                return [{"memory_id": "pg-1", "entity_id": "lantern"}]
            return [{
                "id": "pg-1",
                "content": "PG memory with temporal validity.",
                "kind": "fact",
                "note": 0,
                "provenance": "owner_words",
                "scope": "project",
                "scope_key": "../../etc",
                "subject": "temporal",
                "tags": ["v12"],
                "created_at": "2027-01-01T00:00:00+00:00",
                "event_date": "2027-01-01",
                "valid_from": "2027-01-01T00:00:00+00:00",
                "valid_until": "2028-01-01T00:00:00+00:00",
                "sensitivity": "normal",
                "source_bot": "robin",
            }]

        def _fetchone(self, sql: str, params: list[Any] | tuple[Any, ...] = ()) -> dict[str, Any] | None:
            rows = self._fetchall(sql, params)
            return rows[0] if rows else None

        def _can_view(self, row: dict[str, Any], viewer: str | None, client_id: str) -> bool:
            del row, viewer, client_id
            return True

    pg_out = tmp_path / "pg_export"
    r_pg = vault_sync.export_vault(_FakePgExportStore(), pg_out)
    assert r_pg["files_written"] == 1
    exported_pg = list(pg_out.rglob("*.md"))
    assert len(exported_pg) == 1
    assert exported_pg[0].resolve().is_relative_to(pg_out.resolve())
    pg_text = exported_pg[0].read_text(encoding="utf-8")
    assert 'valid_from: "2027-01-01T00:00:00+00:00"' in pg_text
    assert 'valid_until: "2028-01-01T00:00:00+00:00"' in pg_text
    assert '- "lantern"' in pg_text

    # CLI smoke tests for hooks and sync-vault --export.
    monkeypatch.setenv("RECALLKEEPER_DATA_DIR", str(tmp_path / "data"))
    cli_repo = tmp_path / "cli_repo"
    cli_repo.mkdir(parents=True, exist_ok=True)
    assert _run_cli(monkeypatch, "hooks", "install", "claude-code", "--dir", str(cli_repo), "--json") == 0
    assert json.loads(capsys.readouterr().out)["installed"] is True
    assert _run_cli(monkeypatch, "hooks", "status", "--dir", str(cli_repo), "--json") == 0
    assert json.loads(capsys.readouterr().out)["agents"]["claude-code"]["installed"] is True
    assert _run_cli(
        monkeypatch, "hooks", "run", "session-start", "--project", "alpha",
        "--cursor-dir", str(tmp_path / "cli_cursors"), "--json",
    ) == 0
    assert json.loads(capsys.readouterr().out)["event"] == "session-start"
    assert _run_cli(monkeypatch, "hooks", "uninstall", "claude-code", "--dir", str(cli_repo), "--json") == 0
    assert json.loads(capsys.readouterr().out)["removed"] == 3

    cli_exp = tmp_path / "cli_export"
    assert _run_cli(
        monkeypatch, "sync-vault", str(cli_exp), "--export", "--source-bot", "robin", "--json"
    ) == 0
    assert json.loads(capsys.readouterr().out)["files_written"] == 2
    assert _run_cli(monkeypatch, "sync-vault", str(cli_exp), "--export", "--team", "t1") == 2


def test_wave1a_files_have_no_em_or_en_dashes() -> None:
    for path in (
        ROOT / "src" / "recallkeeper_mcp" / "hooks.py",
        ROOT / "src" / "recallkeeper_mcp" / "vault_sync.py",
        ROOT / "src" / "recallkeeper_mcp" / "cli.py",
        Path(__file__),
    ):
        text = path.read_text(encoding="utf-8")
        assert "\u2014" not in text and "\u2013" not in text, path
