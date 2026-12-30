"""Tests for v0.5.0 git/ADR/rulebook repo sync connector."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from recallkeeper_mcp import cli
from recallkeeper_mcp.embeddings import EmbeddingService
from recallkeeper_mcp.repo_sync import MAX_FILE_BYTES, sync_repo
from recallkeeper_mcp.store import MemoryStore


def _run_cli(monkeypatch: pytest.MonkeyPatch, *argv: str) -> int:
    monkeypatch.setattr(sys, "argv", ["recallkeeper", *argv])
    with pytest.raises(SystemExit) as ei:
        cli.main()
    return int(ei.value.code or 0)


def _open_store(db: Path) -> MemoryStore:
    return MemoryStore(db, EmbeddingService(model_name="unused", enabled=False))


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def test_adr_statuses_idempotency_supersede_and_retire(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _write(
        repo / "docs" / "adr" / "0001-database.md",
        "# ADR-0001: Primary Database\n\n"
        "## Status\nAccepted\n\n"
        "## Decision\nUse PostgreSQL 16 for transactional storage.\n",
    )
    _write(
        repo / "docs" / "decisions" / "0002-cache.md",
        "---\nstatus: proposed\ntitle: Add Redis Cache\n---\nEvaluate Redis for read caching.\n",
    )
    _write(
        repo / "adr" / "0003-legacy.md",
        "# ADR-0003: Legacy Queue\n\nStatus: Deprecated\n\nOld polling worker.\n",
    )

    st = _open_store(tmp_path / "recallkeeper.db")
    try:
        r1 = sync_repo(st, repo, project="alpha", approve_decisions=True)
        assert r1["files_scanned"] == 3
        assert r1["imported"] == 2
        assert r1["superseded"] == 0
        assert r1["retired"] == 0
        assert r1["skipped"] == 1
        assert r1["errors"] == []

        rows = {
            r["source_ref"]: dict(r)
            for r in st._conn.execute(
                "SELECT id, source_ref, kind, note, provenance, scope, scope_key, content "
                "FROM memories WHERE forgotten_at IS NULL AND superseded_by IS NULL"
            ).fetchall()
        }
        assert rows["repo:docs/adr/0001-database.md"]["kind"] == "decision"
        assert rows["repo:docs/adr/0001-database.md"]["provenance"] == "owner_words"
        assert rows["repo:docs/adr/0001-database.md"]["scope"] == "project"
        assert rows["repo:docs/adr/0001-database.md"]["scope_key"] == "alpha"
        assert rows["repo:docs/decisions/0002-cache.md"]["note"] == 1
        assert rows["repo:docs/decisions/0002-cache.md"]["provenance"] == "imported"

        # Re-sync without changes is strictly idempotent.
        r2 = sync_repo(st, repo, project="alpha", approve_decisions=True)
        assert r2["imported"] == 0 and r2["superseded"] == 0 and r2["retired"] == 0
        assert r2["skipped"] == 3

        # Modify ADR-0001 -> supersedes old row.
        _write(
            repo / "docs" / "adr" / "0001-database.md",
            "# ADR-0001: Primary Database\n\n"
            "## Status\nAccepted\n\n"
            "## Decision\nUse PostgreSQL 17 for transactional storage.\n",
        )
        r3 = sync_repo(st, repo, project="alpha", approve_decisions=True)
        assert r3["superseded"] == 1 and r3["imported"] == 0 and r3["skipped"] == 2

        # Mark ADR-0001 Superseded -> forgets active row.
        _write(
            repo / "docs" / "adr" / "0001-database.md",
            "# ADR-0001: Primary Database\n\n"
            "## Status\nSuperseded by ADR-0004\n\n"
            "## Decision\nUse PostgreSQL 17 for transactional storage.\n",
        )
        r4 = sync_repo(st, repo, project="alpha", approve_decisions=True)
        assert r4["retired"] == 1 and r4["skipped"] == 2
        active_0001 = st._conn.execute(
            "SELECT COUNT(*) FROM memories WHERE source_ref = ? AND forgotten_at IS NULL AND superseded_by IS NULL",
            ("repo:docs/adr/0001-database.md",),
        ).fetchone()[0]
        assert active_0001 == 0
    finally:
        st.close()


def test_rules_files_frontmatter_and_team_scope(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _write(
        repo / "AGENTS.md",
        "# Agents\n\n## Testing\nAlways run pytest before finishing.\n\n"
        "## Formatting\n```md\n## Not a Heading\n```\nKeep lines short.\n",
    )
    _write(repo / "CLAUDE.md", "Prefer small targeted diffs.\n")
    _write(
        repo / ".cursor" / "rules" / "style.mdc",
        "---\ndescription: Python style\nglobs: '*.py'\n---\nUse type hints on public functions.\n",
    )

    st = _open_store(tmp_path / "recallkeeper.db")
    try:
        res = sync_repo(st, repo, team="platform", approve_decisions=False)
        assert res["scope"] == "team" and res["scope_key"] == "platform"
        assert res["files_scanned"] == 3
        assert res["imported"] == 4
        assert res["errors"] == []

        refs = {
            r[0]
            for r in st._conn.execute(
                "SELECT source_ref FROM memories WHERE scope = 'team' AND scope_key = 'platform'"
            ).fetchall()
        }
        assert refs == {
            "repo:AGENTS.md#testing",
            "repo:AGENTS.md#formatting",
            "repo:CLAUDE.md",
            "repo:.cursor/rules/style.mdc",
        }
        mdc_text = st._conn.execute(
            "SELECT content FROM memories WHERE source_ref = ?",
            ("repo:.cursor/rules/style.mdc",),
        ).fetchone()[0]
        assert "globs:" not in mdc_text
        assert "Use type hints on public functions." in mdc_text

        # Second run with identical options is idempotent even when approve_decisions=False.
        res2 = sync_repo(st, repo, team="platform", approve_decisions=False)
        assert res2["imported"] == 0 and res2["superseded"] == 0 and res2["skipped"] == 4
    finally:
        st.close()


def test_security_symlinks_oversized_and_secret_blocking(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    outside = _write(tmp_path / "outside.md", "# Secret ADR\n\nStatus: Accepted\nOutside data.\n")
    _write(repo / "docs" / "adr" / "0001-huge.md", "# Huge\n\n" + ("a" * (MAX_FILE_BYTES + 16)))
    fake_secret = "sk_" + "live_" + "abcdefghijklmnopqrstuvwx123456"
    _write(
        repo / "CLAUDE.md",
        f"## Safe Rule\nKeep logs clean.\n\n## Bad Rule\nUse API key {fake_secret}.\n",
    )

    symlink_checked = False
    try:
        (repo / "docs" / "adr" / "0002-link.md").symlink_to(outside)
        symlink_checked = True
    except OSError:
        pass

    st = _open_store(tmp_path / "recallkeeper.db")
    try:
        res = sync_repo(st, repo, approve_decisions=True)
        assert res["imported"] == 1
        assert res["secrets_blocked"] == 1
        reasons = {e["reason"] for e in res["errors"]}
        assert "secret_blocked" in reasons
        assert any(r.startswith("file_too_large:") for r in reasons)
        if symlink_checked:
            assert "symlink_rejected" in reasons
        assert fake_secret not in json.dumps(res)
        all_rows = [r[0] for r in st._conn.execute("SELECT content FROM memories").fetchall()]
        assert all(fake_secret not in c for c in all_rows)
        assert all("Outside data." not in c for c in all_rows)
    finally:
        st.close()


def test_dry_run_and_cli_check_conflicts_exit_codes(
    monkeypatch: pytest.MonkeyPatch, tmp_data: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(
        EmbeddingService,
        "create",
        classmethod(lambda cls, **kw: cls(model_name="unused", enabled=False, _model=None)),
    )
    repo = tmp_path / "repo"
    _write(
        repo / "docs" / "adr" / "0001-a.md",
        "# ADR-0001: Timeout\n\n## Status\nAccepted\n\n## Decision\nEnable retries with timeout 30 seconds.\n",
    )
    _write(
        repo / "adr" / "0001-b.md",
        "# ADR-0001: Timeout\n\n## Status\nAccepted\n\n## Decision\nDisable retries with timeout 10 seconds.\n",
    )
    _open_store(tmp_data / "recallkeeper.db").close()

    # Dry run makes zero DB writes yet still detects the conflict and exits 1.
    code = _run_cli(
        monkeypatch, "sync-repo", str(repo), "--project", "beta", "--approve-decisions",
        "--dry-run", "--check-conflicts", "--json",
    )
    assert code == 1
    dry = json.loads(capsys.readouterr().out)
    assert dry["dry_run"] is True and dry["imported"] == 2 and len(dry["conflicts"]) == 1

    st = _open_store(tmp_data / "recallkeeper.db")
    try:
        assert st._conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0] == 0
    finally:
        st.close()

    # Live sync detects same conflict and exits 1.
    code2 = _run_cli(
        monkeypatch, "sync-repo", str(repo), "--project", "beta", "--approve-decisions",
        "--check-conflicts", "--json",
    )
    assert code2 == 1
    live = json.loads(capsys.readouterr().out)
    assert live["dry_run"] is False and live["imported"] == 2 and len(live["conflicts"]) == 1

    # Mutually exclusive project/team and missing directory return exit 2.
    assert _run_cli(monkeypatch, "sync-repo", str(repo), "--project", "a", "--team", "b") == 2
    assert _run_cli(monkeypatch, "sync-repo", str(tmp_path / "missing")) == 2


def test_secret_keyword_in_title_does_not_mask_secret_in_body(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    secret_val = "Super" + "SecretValue123!"
    secret_line = "pass" + "word: " + secret_val
    _write(
        repo / "docs" / "adr" / "0003-bad-secret.md",
        f"# ADR 0003: Bad secret\n\n## Status\nAccepted\n\n## Decision\n{secret_line}\n",
    )
    _write(
        repo / "AGENTS.md",
        f"## Rotation secret\n{secret_line}\n",
    )
    st = _open_store(tmp_path / "recallkeeper.db")
    try:
        res = sync_repo(st, repo, approve_decisions=True)
        assert res["imported"] == 0
        assert res["secrets_blocked"] == 2
        assert all(e["reason"] == "secret_blocked" for e in res["errors"])
        assert secret_val not in json.dumps(res)
        assert st._conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0] == 0
    finally:
        st.close()
