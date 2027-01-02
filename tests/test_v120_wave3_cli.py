"""Tests for v1.2.0 Wave 3E CLI commands: playbook, branch-promote, dream, graph, benchmark."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

from recallkeeper_mcp import cli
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


def test_playbook_branch_promote_dream_and_graph_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    data_dir = tmp_path / "cli_data"
    store = _make_store(data_dir)
    try:
        # Seed branch memory for branch-promote.
        store.remember_detailed(
            "OAuth PKCE flow implemented on feature branch.",
            "note",
            "robin",
            tags=["current-state", "branch:feat-oauth"],
            write_scope=WriteScope("project", "alpha"),
            client_id="fleet",
        )
        # Seed near-duplicate bot_inferred notes for dream.
        store.remember_detailed(
            "Restart API gateway worker pool after TLS certificate rotation completes cleanly.",
            "note",
            "otto",
            provenance="bot_inferred",
            write_scope=WriteScope("project", "alpha"),
            client_id="fleet",
        )
        store.remember_detailed(
            "Restart API gateway worker pool after TLS certificate rotation completes.",
            "note",
            "otto",
            provenance="bot_inferred",
            write_scope=WriteScope("project", "alpha"),
            client_id="fleet",
        )
        # Seed bi-temporal entity relation for graph neighbors.
        e1 = store.add_entity("service-a", "thing", viewer="robin", client_id="fleet")
        e2 = store.add_entity("service-b", "thing", viewer="robin", client_id="fleet")
        backing = store.remember_detailed(
            "service-a and service-b share auth state.",
            "fact",
            "robin",
            created_at="2026-01-01T00:00:00+00:00",
            entities=[e1["id"], e2["id"]],
            provenance="owner_words",
            write_scope=WriteScope("shared"),
            client_id="fleet",
        )
        store.add_entity_relation(
            e1["id"],
            "depends_on",
            e2["id"],
            memory_id=backing["id"],
            valid_from="2026-01-01",
            valid_until="2026-12-31",
            viewer="robin",
            client_id="fleet",
        )
    finally:
        store.close()

    monkeypatch.setenv("RECALLKEEPER_DATA_DIR", str(data_dir))

    # playbook add / list / match
    assert (
        _run_cli(
            monkeypatch,
            "playbook",
            "add",
            "--slug",
            "tls-rotate",
            "--title",
            "Rotate TLS Certs",
            "--trigger",
            "tls certificate rotation",
            "--step",
            "Issue replacement certificate",
            "--step",
            "Reload gateway workers",
            "--verification",
            "Check health endpoint",
            "--project",
            "alpha",
            "--bot",
            "robin",
            "--json",
        )
        == 0
    )
    add_out = json.loads(capsys.readouterr().out)
    assert add_out.get("id")

    assert _run_cli(monkeypatch, "playbook", "list", "--project", "alpha", "--json") == 0
    listed = json.loads(capsys.readouterr().out)
    assert any(item.get("slug") == "tls-rotate" for item in listed)

    assert (
        _run_cli(
            monkeypatch,
            "playbook",
            "match",
            "tls certificate rotation",
            "--project",
            "alpha",
            "--limit",
            "5",
            "--json",
        )
        == 0
    )
    matched = json.loads(capsys.readouterr().out)
    assert len(matched) >= 1 and matched[0].get("slug") == "tls-rotate"

    # branch-promote dry-run and live
    assert (
        _run_cli(
            monkeypatch,
            "branch-promote",
            "--project",
            "alpha",
            "--branch",
            "feat-oauth",
            "--bot",
            "robin",
            "--dry-run",
            "--json",
        )
        == 0
    )
    bp_dry = json.loads(capsys.readouterr().out)
    assert isinstance(bp_dry, dict)

    assert (
        _run_cli(
            monkeypatch,
            "branch-promote",
            "--project",
            "alpha",
            "--branch",
            "feat-oauth",
            "--bot",
            "robin",
            "--json",
        )
        == 0
    )
    bp_live = json.loads(capsys.readouterr().out)
    assert isinstance(bp_live, dict)

    # dream dry-run, live, and invalid max-proposals
    assert _run_cli(monkeypatch, "dream", "--max-proposals", "0") == 2
    assert (
        _run_cli(monkeypatch, "dream", "--project", "alpha", "--dry-run", "--json") == 0
    )
    dream_dry = json.loads(capsys.readouterr().out)
    assert dream_dry["dry_run"] is True

    assert _run_cli(monkeypatch, "dream", "--project", "alpha", "--json") == 0
    dream_live = json.loads(capsys.readouterr().out)
    assert dream_live["dry_run"] is False
    assert dream_live["duplicates_flagged"] >= 1

    # graph neighbors with --hops and --as-of
    assert (
        _run_cli(
            monkeypatch,
            "graph",
            "neighbors",
            "service-a",
            "--hops",
            "2",
            "--as-of",
            "2026-06-15",
            "--json",
        )
        == 0
    )
    nb_in = json.loads(capsys.readouterr().out)
    assert len(nb_in) >= 1 and nb_in[0]["entity"] == "service-b"

    # Plain-text graph neighbors renders entity id cleanly.
    assert (
        _run_cli(
            monkeypatch,
            "graph",
            "neighbors",
            "service-a",
            "--hops",
            "2",
            "--as-of",
            "2026-06-15",
        )
        == 0
    )
    assert "service-b (depends_on)" in capsys.readouterr().out

    assert (
        _run_cli(
            monkeypatch,
            "graph",
            "neighbors",
            "service-a",
            "--hops",
            "1",
            "--as-of",
            "2027-06-15",
            "--json",
        )
        == 0
    )
    nb_out = json.loads(capsys.readouterr().out)
    assert nb_out == []


def test_benchmark_cli_quick_json_and_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    out_file = tmp_path / "bench" / "report.json"
    assert (
        _run_cli(
            monkeypatch,
            "benchmark",
            "--quick",
            "--json",
            "--output",
            str(out_file),
        )
        == 0
    )
    stdout_report = json.loads(capsys.readouterr().out)
    file_report = json.loads(out_file.read_text(encoding="utf-8"))
    assert stdout_report["summary"]["passed"] is True
    assert file_report["summary"]["passed"] is True
    assert stdout_report["mode"] == "quick"

    if os.name != "nt":
        sym = tmp_path / "sym.json"
        sym.symlink_to(out_file)
        assert _run_cli(monkeypatch, "benchmark", "--quick", "--output", str(sym)) == 2


def test_wave3e_files_have_no_em_or_en_dashes() -> None:
    for path in (
        ROOT / "src" / "recallkeeper_mcp" / "cli.py",
        Path(__file__),
    ):
        text = path.read_text(encoding="utf-8")
        assert "\u2014" not in text and "\u2013" not in text, path
