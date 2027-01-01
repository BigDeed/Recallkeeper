"""Regression tests for v1.0.1 Wave 2 CLI and repo_sync fixes (M01, M07, M10)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

from recallkeeper_mcp import cli, repo_sync

ROOT = Path(__file__).resolve().parent.parent


def _run_cli(monkeypatch: pytest.MonkeyPatch, *argv: str) -> int:
    monkeypatch.setattr(sys, "argv", ["recallkeeper", *argv])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert isinstance(exc.value.code, int)
    return exc.value.code


def test_m01_cmd_token_revoke_passes_database_url(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_dir = tmp_path / "rk_data"
    data_dir.mkdir(parents=True, exist_ok=True)
    db_url = "postgresql://rk:pw@127.0.0.1:5432/rk"
    monkeypatch.setenv("RECALLKEEPER_DATA_DIR", str(data_dir))
    monkeypatch.setenv("RECALLKEEPER_DATABASE_URL", db_url)
    monkeypatch.setattr(cli, "_request_reload", lambda: None)

    captured: dict[str, Any] = {}

    def _fake_revoke(
        name: str,
        *,
        tokens_dir: Path | None = None,
        data_dir: Path | None = None,
        database_url: str | None = None,
    ) -> dict[str, Any]:
        captured["name"] = name
        captured["tokens_dir"] = tokens_dir
        captured["data_dir"] = data_dir
        captured["database_url"] = database_url
        return {"files": [], "moved_to": str(tmp_path / "revoked")}

    import recallkeeper_mcp.token_admin as token_admin

    monkeypatch.setattr(token_admin, "revoke_token", _fake_revoke)
    assert _run_cli(monkeypatch, "token-revoke", "demo-client") == 0
    assert captured["name"] == "demo-client"
    assert captured["database_url"] == db_url


def test_m07_cmd_ingest_and_ingest_inbox_delegate_on_postgres(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    data_dir = tmp_path / "pg_data"
    data_dir.mkdir(parents=True, exist_ok=True)
    inbox = tmp_path / "inbox"
    inbox.mkdir(parents=True, exist_ok=True)
    note_file = tmp_path / "otto__notes.md"
    note_file.write_text("- Decision: switch deploy cadence to weekly\n", encoding="utf-8")
    (inbox / "otto__inbox.md").write_text("- Decision: keep retries enabled\n", encoding="utf-8")

    monkeypatch.setenv("RECALLKEEPER_DATA_DIR", str(data_dir))
    monkeypatch.setenv("RECALLKEEPER_DATABASE_URL", "postgresql://rk:pw@127.0.0.1:5432/rk")

    calls: list[tuple[str, Any]] = []

    class _FakePgStore:
        db_path = None

        def ingest(
            self,
            items: list[dict[str, Any]],
            *,
            default_bot: str | None = None,
            dry_run: bool = False,
            client_id: str = "fleet",
        ) -> dict[str, Any]:
            calls.append(("ingest", (len(items), default_bot, dry_run, client_id)))
            return {
                "imported": len(items),
                "duplicate": 0,
                "near_duplicate": 0,
                "already_ingested": 0,
                "rejected": 0,
                "error": 0,
                "dry_run": dry_run,
                "results": [
                    {"index": i, "source_ref": it.get("source_ref"), "outcome": "imported"}
                    for i, it in enumerate(items)
                ],
            }

        def count_expired_due(self) -> int:
            return 0

        def expire_due(self) -> int:
            return 0

        def close(self) -> None:
            calls.append(("close", None))

    import recallkeeper_mcp.storage_backend as storage_backend

    monkeypatch.setattr(storage_backend, "open_storage_backend", lambda *a, **kw: _FakePgStore())

    rc1 = _run_cli(monkeypatch, "ingest", str(note_file), "--source-bot", "otto")
    out1 = json.loads(capsys.readouterr().out)
    assert rc1 == 0, out1
    assert out1["imported"] == 1 and out1["error"] == 0

    rc2 = _run_cli(monkeypatch, "ingest-inbox", "--dir", str(inbox), "--no-upkeep")
    out2 = json.loads(capsys.readouterr().out)
    assert rc2 == 0, out2
    assert out2["files"] == 1 and out2["imported"] == 1 and out2["errors"] == 0
    assert any(kind == "ingest" for kind, _ in calls)
    assert calls[-1] == ("close", None)


def test_m10_adr_compound_retirement_markers() -> None:
    for raw_status, expected_status, expected_action in (
        ("Accepted (deprecated)", "deprecated", "retire"),
        ("Accepted - superseded by ADR-0004", "superseded", "retire"),
        ("Accepted, obsolete", "obsolete", "retire"),
        ("Accepted; withdrawn", "withdrawn", "retire"),
        ("Accepted - rejected", "rejected", "retire"),
        ("Accepted - retired", "retired", "retire"),
        ("Accepted - supersedes ADR-0001", "accepted", "upsert"),
        ("Accepted - not deprecated", "accepted", "upsert"),
        ("Proposed", "proposed", "upsert"),
    ):
        entries = repo_sync._parse_adr(
            "docs/adr/0009-compound.md",
            "0009-compound",
            f"# 0009 Compound\n\n## Status\n{raw_status}\n\n## Decision\nUse X.\n",
            approve_decisions=True,
        )
        assert entries[0].status == expected_status, raw_status
        assert entries[0].action == expected_action, raw_status
        assert f"status:{expected_status}" in entries[0].tags, raw_status


def test_wave2_cli_files_have_no_em_or_en_dashes() -> None:
    for path in (
        ROOT / "src" / "recallkeeper_mcp" / "cli.py",
        ROOT / "src" / "recallkeeper_mcp" / "repo_sync.py",
        Path(__file__),
    ):
        text = path.read_text(encoding="utf-8")
        assert "\u2014" not in text and "\u2013" not in text, path
