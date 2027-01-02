"""Tests for v1.1.0 Track A: local Markdown / Obsidian vault sync (vault_sync.py + CLI)."""

from __future__ import annotations

import contextlib
import json
import os
import sys
import threading
from pathlib import Path
from typing import Any

import pytest

from recallkeeper_mcp import cli, sensitivity, vault_sync
from recallkeeper_mcp.embeddings import EmbeddingService
from recallkeeper_mcp.scopes import WriteScope
from recallkeeper_mcp.store import MemoryStore, content_hash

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


def test_frontmatter_comments_tags_and_validation(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    proj = vault / "Projects"
    proj.mkdir(parents=True, exist_ok=True)
    (vault / ".obsidian").mkdir(parents=True, exist_ok=True)
    (vault / ".obsidian" / "ignored.md").write_text("# Ignored\nSecret config.\n", encoding="utf-8")
    (vault / "node_modules").mkdir(parents=True, exist_ok=True)
    (vault / "node_modules" / "pkg.md").write_text("# Pkg\nIgnored.\n", encoding="utf-8")

    (proj / "alpha.md").write_text(
        "\ufeff---  \n"
        "title: Alpha Guide\n"
        "kind: decision\n"
        "status: accepted\n"
        "date: 2026-04-15\n"
        "sensitivity: internal\n"
        "subject: alpha-guide\n"
        "tags:\n"
        "  - Ops\n"
        "  - \"#Platform\"\n"
        "aliases: [ag, alpha]\n"
        "---\n"
        "# Alpha Guide\n\n"
        "Use weekly releases. %% private note here\n"
        "multi-line secret comment %% Public detail #Backend #project/alpha #fff #123 `#code-tag`.\n"
        "```md\n"
        "%% keep literal in fence %%\n"
        "#fenced-tag\n"
        "```\n",
        encoding="utf-8",
    )
    (proj / "bad-kind.md").write_text("---\nkind: bogus\n---\nText.\n", encoding="utf-8")
    (proj / "bad-date.md").write_text("---\ndate: 2026-99-99\n---\nText.\n", encoding="utf-8")
    (proj / "bad-sens.md").write_text("---\nsensitivity: topsecret\n---\nText.\n", encoding="utf-8")

    store = _make_store(tmp_path / "data")
    try:
        res = vault_sync.sync_vault(store, vault, approve_owner=True)
        assert res["files_scanned"] == 4
        assert res["imported"] == 1
        reasons = {e["reason"] for e in res["errors"]}
        assert "invalid_kind:bogus" in reasons
        assert "invalid_date:2026-99-99" in reasons
        assert "invalid_sensitivity:topsecret" in reasons

        row = store._conn.execute(
            "SELECT source_ref, kind, provenance, sensitivity, event_date, tags, content "
            "FROM memories WHERE forgotten_at IS NULL"
        ).fetchone()
        assert row is not None
        assert row["source_ref"] == "vault:Projects/alpha.md"
        assert row["kind"] == "decision"
        assert row["provenance"] == "owner_words"
        assert row["sensitivity"] == "internal"
        assert row["event_date"] == "2026-04-15"
        assert "private note here" not in row["content"]
        assert "keep literal in fence" in row["content"]
        tags = json.loads(row["tags"])
        assert tags[0] == "vault-sync"
        assert {"ops", "platform", "backend", "project/alpha"} <= set(tags)
        assert "fff" not in tags and "123" not in tags and "code-tag" not in tags and "fenced-tag" not in tags

        # Re-sync is completely idempotent (zero writes).
        res2 = vault_sync.sync_vault(store, vault, approve_owner=True)
        assert res2["imported"] == 0 and res2["superseded"] == 0 and res2["skipped"] == 1
    finally:
        store.close()


def test_whole_note_vs_chunking_rechunk_and_sensitivity_elevation(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    vault.mkdir(parents=True, exist_ok=True)
    note = vault / "runbook.md"
    note.write_text("# Runbook\nShort note body.\n", encoding="utf-8")

    store = _make_store(tmp_path / "data")
    try:
        r1 = vault_sync.sync_vault(store, vault)
        assert r1["imported"] == 1
        refs1 = {
            r[0]
            for r in store._conn.execute(
                "SELECT source_ref FROM memories WHERE forgotten_at IS NULL AND superseded_by IS NULL"
            ).fetchall()
        }
        assert refs1 == {"vault:runbook.md"}

        # Elevate sensitivity without changing content.
        note.write_text(
            "---\nsensitivity: confidential\n---\n# Runbook\nShort note body.\n",
            encoding="utf-8",
        )
        r_sens = vault_sync.sync_vault(store, vault)
        assert r_sens["superseded"] == 1
        row_sens = store._conn.execute(
            "SELECT sensitivity FROM memories WHERE source_ref = 'vault:runbook.md' "
            "AND forgotten_at IS NULL AND superseded_by IS NULL"
        ).fetchone()
        assert row_sens is not None and row_sens[0] == "confidential"

        # Grow > 4000 chars with H2 sections -> splits into #slug chunks and retires whole-note ref.
        big = "Detail sentence. " * 260
        note.write_text(
            f"# Runbook\n\n## Alpha Section\n{big}\n\n## Beta Section\nShort beta.\n",
            encoding="utf-8",
        )
        r2 = vault_sync.sync_vault(store, vault)
        assert r2["imported"] >= 2 and r2["retired"] == 1
        refs2 = {
            r[0]
            for r in store._conn.execute(
                "SELECT source_ref FROM memories WHERE forgotten_at IS NULL AND superseded_by IS NULL"
            ).fetchall()
        }
        assert "vault:runbook.md" not in refs2
        assert "vault:runbook.md#alpha-section" in refs2
        assert "vault:runbook.md#beta-section" in refs2

        # Shrink back <= 4000 chars -> returns to whole-note ref and retires all H2 chunks.
        note.write_text("# Runbook\nConcise summary.\n", encoding="utf-8")
        r3 = vault_sync.sync_vault(store, vault)
        assert r3["imported"] == 1 and r3["retired"] == len(refs2)
        refs3 = {
            r[0]
            for r in store._conn.execute(
                "SELECT source_ref FROM memories WHERE forgotten_at IS NULL AND superseded_by IS NULL"
            ).fetchall()
        }
        assert refs3 == {"vault:runbook.md"}
    finally:
        store.close()


def test_opt_out_archived_legal_hold_secrets_and_scoped_pruning(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    (vault / "Projects").mkdir(parents=True, exist_ok=True)
    (vault / "Journal").mkdir(parents=True, exist_ok=True)
    p_note = vault / "Projects" / "plan.md"
    j_note = vault / "Journal" / "daily.md"
    t_note = vault / "Projects" / "draft.template.md"
    p_note.write_text("# Plan\nShip phase one.\n", encoding="utf-8")
    j_note.write_text("# Daily\nLog entry.\n", encoding="utf-8")
    t_note.write_text("# Template\nIgnore me.\n", encoding="utf-8")

    store = _make_store(tmp_path / "data")
    try:
        # Sync all notes except *.template.md.
        assert vault_sync.sync_vault(store, vault, exclude=("*.template.md",))["imported"] == 2

        # Scoped include="Projects" must NOT prune Journal/daily.md.
        r_scoped = vault_sync.sync_vault(store, vault, include=("Projects",), exclude=("*.template.md",))
        assert r_scoped["retired"] == 0 and r_scoped["skipped"] == 1 and r_scoped["superseded"] == 0
        journal_row = store._conn.execute(
            "SELECT forgotten_at FROM memories WHERE source_ref = 'vault:Journal/daily.md'"
        ).fetchone()
        assert journal_row is not None and journal_row["forgotten_at"] is None

        # Secret inside Obsidian comment still blocks file and preserves prior valid row.
        secret_key = "sk_" + "live_"
        secret_val = secret_key + "AbCdEfGhIjKlMnOpQrStUvWx"
        p_note.write_text(f"# Plan\nShip phase two. %% token={secret_val} %%\n", encoding="utf-8")
        r_sec = vault_sync.sync_vault(store, vault, dry_run=True)
        assert r_sec["secrets_blocked"] == 1
        assert secret_val not in json.dumps(r_sec)

        r_sec_live = vault_sync.sync_vault(store, vault)
        assert r_sec_live["secrets_blocked"] == 1 and r_sec_live["retired"] == 0
        prior = store._conn.execute(
            "SELECT content, forgotten_at FROM memories WHERE source_ref = 'vault:Projects/plan.md'"
        ).fetchone()
        assert prior is not None and prior["forgotten_at"] is None and "phase one" in prior["content"]

        # Opt-out respects legal_hold.
        plan_id = store._conn.execute(
            "SELECT id FROM memories WHERE source_ref = 'vault:Projects/plan.md'"
        ).fetchone()[0]
        store._conn.execute("UPDATE memories SET legal_hold = 1 WHERE id = ?", (plan_id,))
        store._conn.commit()
        p_note.write_text("---\nsync: false\n---\n# Plan\nHidden.\n", encoding="utf-8")
        r_hold = vault_sync.sync_vault(store, vault)
        assert any(e["reason"] == "legal_hold" for e in r_hold["errors"])
        assert store._conn.execute(
            "SELECT forgotten_at FROM memories WHERE id = ?", (plan_id,)
        ).fetchone()[0] is None

        # Clear legal hold and archive -> retires cleanly.
        store._conn.execute("UPDATE memories SET legal_hold = 0 WHERE id = ?", (plan_id,))
        store._conn.commit()
        p_note.write_text("---\nstatus: archived\n---\n# Plan\nDone.\n", encoding="utf-8")
        assert vault_sync.sync_vault(store, vault)["retired"] == 1

        # Deleting Journal/daily.md prunes it when in scope.
        j_note.unlink()
        assert vault_sync.sync_vault(store, vault)["retired"] == 1
    finally:
        store.close()


def test_max_files_symlinks_watch_and_unapproved_idempotency(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    vault = tmp_path / "vault"
    vault.mkdir(parents=True, exist_ok=True)
    for idx in range(3):
        (vault / f"n{idx}.md").write_text(
            f"---\nkind: decision\n---\n# Note {idx}\nBody {idx}.\n",
            encoding="utf-8",
        )
    store = _make_store(tmp_path / "data")
    try:
        with pytest.raises(ValueError, match="max_files"):
            vault_sync.sync_vault(store, vault, max_files=2)

        # Unapproved kind=decision stored as imported fact stays idempotent on re-sync.
        assert vault_sync.sync_vault(store, vault)["imported"] == 3
        r2 = vault_sync.sync_vault(store, vault)
        assert r2["skipped"] == 3 and r2["superseded"] == 0

        if os.name != "nt":
            outside = tmp_path / "outside.md"
            outside.write_text("# Escape\nNo.\n", encoding="utf-8")
            (vault / "link.md").symlink_to(outside)
            out_dir = tmp_path / "out_dir"
            out_dir.mkdir(parents=True, exist_ok=True)
            (vault / "linked_dir").symlink_to(out_dir)
            r_sym = vault_sync.sync_vault(store, vault)
            sym_errs = [e for e in r_sym["errors"] if e["reason"] == "symlink_rejected"]
            assert len(sym_errs) == 2

        # watch_vault runs cycle 0, skips unchanged poll, syncs after modification.
        events: list[dict[str, Any]] = []
        sleeps = 0

        def _fake_sleep(_s: float) -> None:
            nonlocal sleeps
            sleeps += 1
            if sleeps == 2:
                target = vault / "n0.md"
                target.write_text("# Note 0\nUpdated body 0!\n", encoding="utf-8")

        monkeypatch.setattr(vault_sync.time, "sleep", _fake_sleep)
        runs = vault_sync.watch_vault(
            store, vault, interval_s=0.5, max_cycles=3, on_cycle=events.append
        )
        assert runs == 2
        assert len(events) == 2
        assert events[1]["superseded"] == 1
    finally:
        store.close()


def test_fake_postgres_parity_and_cli_sync_vault(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    class _FakePgVaultStore:
        db_path = None

        def __init__(self) -> None:
            self._lock = threading.RLock()
            self.rows: list[dict[str, Any]] = []
            self.next_id = 1

        @contextlib.contextmanager
        def _acquire_read_conn(self):
            yield None

        def _fetchall(self, sql: str, params: list[Any] | tuple[Any, ...] = ()) -> list[dict[str, Any]]:
            assert "?" not in sql
            plist = list(params)
            if "source_ref = %s AND" in sql:
                ref, scope, skey = plist
                return [
                    r for r in self.rows
                    if r["source_ref"] == ref
                    and r["forgotten_at"] is None
                    and r["superseded_by"] is None
                    and r["scope"] == scope
                    and (r["scope_key"] or "") == skey
                ][:1]
            if "LIKE %s ESCAPE" in sql:
                prefix, escaped, scope, skey = plist
                raw_pref = escaped[:-1].replace(r"\_", "_").replace(r"\%", "%").replace(r"\\", "\\")
                return [
                    r for r in self.rows
                    if (r["source_ref"] == prefix or r["source_ref"].startswith(raw_pref))
                    and r["forgotten_at"] is None
                    and r["superseded_by"] is None
                    and r["scope"] == scope
                    and (r["scope_key"] or "") == skey
                ]
            scope, skey = plist
            return [
                r for r in self.rows
                if r["source_ref"].startswith("vault:")
                and r["forgotten_at"] is None
                and r["superseded_by"] is None
                and r["scope"] == scope
                and (r["scope_key"] or "") == skey
            ]

        def _fetchone(self, sql: str, params: list[Any] | tuple[Any, ...] = ()) -> dict[str, Any] | None:
            rows = self._fetchall(sql, params)
            return rows[0] if rows else None

        def remember_detailed(
            self, content: str, kind: str, source_bot: str, **kw: Any
        ) -> dict[str, Any]:
            del source_bot
            mid = f"pg-{self.next_id}"
            self.next_id += 1
            sc = kw.get("write_scope") or WriteScope("shared")
            self.rows.append({
                "id": mid,
                "content": content,
                "kind": "fact" if kind == "note" else kind,
                "note": 1 if kind == "note" else 0,
                "requested_kind": None if kind == "note" else kind,
                "content_hash": content_hash(content),
                "provenance": kw.get("provenance") or "imported",
                "sensitivity": kw.get("sensitivity") or "normal",
                "legal_hold": 0,
                "forgotten_at": None,
                "superseded_by": None,
                "source_ref": kw.get("source_ref"),
                "scope": sc.scope,
                "scope_key": sc.key,
            })
            return {"id": mid, "duplicate": False}

        def supersede_detailed(
            self, old_id: str, content: str, source_bot: str, **kw: Any
        ) -> dict[str, Any]:
            del source_bot
            old = next(r for r in self.rows if r["id"] == old_id)
            mid = f"pg-{self.next_id}"
            self.next_id += 1
            old["superseded_by"] = mid
            use_kind = kw.get("kind") or ("note" if old["note"] else old["kind"])
            self.rows.append({
                "id": mid,
                "content": content,
                "kind": "fact" if use_kind == "note" else use_kind,
                "note": 1 if use_kind == "note" else 0,
                "requested_kind": None if use_kind == "note" else use_kind,
                "content_hash": content_hash(content),
                "provenance": kw.get("provenance") or old["provenance"],
                "sensitivity": old["sensitivity"],
                "legal_hold": 0,
                "forgotten_at": None,
                "superseded_by": None,
                "source_ref": kw.get("source_ref") or old["source_ref"],
                "scope": old["scope"],
                "scope_key": old["scope_key"],
            })
            return {"id": mid}

        def set_sensitivity(
            self, memory_id: str, new_sens: str, as_bot: str | None = None, **kw: Any
        ) -> dict[str, Any]:
            del as_bot, kw
            row = next(r for r in self.rows if r["id"] == memory_id)
            row["sensitivity"] = new_sens
            return {"id": memory_id, "sensitivity": new_sens}

        def forget(self, memory_id: str, *a: Any, **kw: Any) -> dict[str, bool]:
            del a, kw
            row = next(r for r in self.rows if r["id"] == memory_id)
            row["forgotten_at"] = "2027-01-01T00:00:00+00:00"
            return {"ok": True, "rejected": False}

    vault = tmp_path / "vault"
    vault.mkdir(parents=True, exist_ok=True)
    note = vault / "spec.md"
    note.write_text("# Spec\nInitial PG spec.\n", encoding="utf-8")
    pg = _FakePgVaultStore()
    r1 = vault_sync.sync_vault(pg, vault, project="alpha")
    assert r1["imported"] == 1
    assert vault_sync.sync_vault(pg, vault, project="alpha")["skipped"] == 1
    note.write_text("---\nsensitivity: restricted\n---\n# Spec\nUpdated PG spec.\n", encoding="utf-8")
    r2 = vault_sync.sync_vault(pg, vault, project="alpha")
    assert r2["superseded"] == 1
    active = next(r for r in pg.rows if r["superseded_by"] is None)
    assert sensitivity.rank(active["sensitivity"]) == sensitivity.rank("restricted")
    note.unlink()
    assert vault_sync.sync_vault(pg, vault, project="alpha")["retired"] == 1

    # CLI sync-vault E2E (SQLite + validation exit codes).
    data_dir = tmp_path / "cli_data"
    store = _make_store(data_dir)
    store.close()
    monkeypatch.setenv("RECALLKEEPER_DATA_DIR", str(data_dir))
    (vault / "ok.md").write_text("# Ok\nCLI vault note.\n", encoding="utf-8")
    assert _run_cli(monkeypatch, "sync-vault", str(vault), "--dry-run", "--json") == 0
    dry_out = json.loads(capsys.readouterr().out)
    assert dry_out["imported"] == 1 and dry_out["dry_run"] is True

    assert _run_cli(monkeypatch, "sync-vault", str(vault), "--watch", "0.1") == 2
    assert _run_cli(monkeypatch, "sync-vault", str(vault), "--watch", "1.0", "--dry-run") == 2
    assert _run_cli(monkeypatch, "sync-vault", str(vault), "--project", "a", "--team", "b") == 2
    _ = capsys.readouterr()

    assert _run_cli(monkeypatch, "sync-vault", str(vault), "--approve-decisions", "--json") == 0
    live_out = json.loads(capsys.readouterr().out)
    assert live_out["imported"] == 1 and live_out["errors"] == []


def test_hash_filename_secret_block_does_not_prune(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    sub = vault / "Notes" / "Sub"
    sub.mkdir(parents=True, exist_ok=True)
    note = sub / "C# Guide.md"
    note.write_text("# C# Guide\nSafe initial note.\n", encoding="utf-8")

    # Helper handles whole-note, chunked (#slug), uppercase .MD#, and legacy refs.
    assert vault_sync._rel_from_vault_ref("vault:Notes/Sub/C# Guide.md") == "Notes/Sub/C# Guide.md"
    assert vault_sync._rel_from_vault_ref("vault:Notes/Sub/C# Guide.md#intro") == "Notes/Sub/C# Guide.md"
    assert vault_sync._rel_from_vault_ref("vault:Notes/Sub/C# Guide.MD#sec-2") == "Notes/Sub/C# Guide.MD"
    assert vault_sync._rel_from_vault_ref("vault:legacy#sec") == "legacy"

    store = _make_store(tmp_path / "data")
    try:
        assert vault_sync.sync_vault(store, vault)["imported"] == 1
        secret_key = "sk_" + "live_"
        secret_val = secret_key + "AbCdEfGhIjKlMnOpQrStUvWx"
        note.write_text(f"# C# Guide\nOops {secret_val}\n", encoding="utf-8")
        res = vault_sync.sync_vault(store, vault)
        assert res["secrets_blocked"] == 1 and res["retired"] == 0
        row = store._conn.execute(
            "SELECT content, forgotten_at FROM memories WHERE source_ref = ?",
            ("vault:Notes/Sub/C# Guide.md",),
        ).fetchone()
        assert row is not None and row["forgotten_at"] is None and "Safe initial note" in row["content"]
    finally:
        store.close()


def test_vault_sync_files_have_no_em_or_en_dashes() -> None:
    for path in (
        ROOT / "src" / "recallkeeper_mcp" / "vault_sync.py",
        ROOT / "src" / "recallkeeper_mcp" / "cli.py",
        Path(__file__),
    ):
        text = path.read_text(encoding="utf-8")
        assert "\u2014" not in text and "\u2013" not in text, path
