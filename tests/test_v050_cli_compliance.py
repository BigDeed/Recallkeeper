"""Tests for v0.5.0 CLI compliance and tenancy subcommands."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pytest

from recallkeeper_mcp import cli
from recallkeeper_mcp.embeddings import EmbeddingService
from recallkeeper_mcp.store import MemoryStore


def _run_cli(monkeypatch: pytest.MonkeyPatch, *argv: str) -> int:
    monkeypatch.setattr(sys, "argv", ["recallkeeper", *argv])
    with pytest.raises(SystemExit) as ei:
        cli.main()
    return int(ei.value.code or 0)


def _install_fake_compliance(monkeypatch: pytest.MonkeyPatch, module: types.ModuleType) -> None:
    monkeypatch.setitem(sys.modules, "recallkeeper_mcp.compliance", module)


def _ensure_real_or_fake_compliance(monkeypatch: pytest.MonkeyPatch, tmp_data: Path) -> bool:
    """Use the real compliance module when Wave 2 peers have landed it and v11 schema exists."""
    db = tmp_data / "recallkeeper.db"
    st = MemoryStore(db, EmbeddingService(model_name="unused", enabled=False))
    try:
        tables = {r[0] for r in st._conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    finally:
        st.close()
    try:
        import recallkeeper_mcp.compliance  # noqa: F401
    except ImportError:
        return False
    return "access_audit_log" in tables


def test_token_issue_forwards_principal_teams_and_role(
    monkeypatch: pytest.MonkeyPatch, tmp_data: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import recallkeeper_mcp.token_admin as token_admin

    captured: dict[str, object] = {}

    def fake_issue_token(name: str, **kwargs: object) -> dict[str, object]:
        captured["name"] = name
        captured.update(kwargs)
        return {
            "client": name,
            "token_file": tmp_data / "tokens" / name,
            "policy_file": tmp_data / "tokens" / f"{name}.policy.json",
        }

    monkeypatch.setattr(token_admin, "issue_token", fake_issue_token)
    monkeypatch.setattr(cli, "_request_reload", lambda: None)

    code = _run_cli(
        monkeypatch,
        "token-issue",
        "ops-bot",
        "--bot",
        "otto",
        "--principal",
        "alice",
        "--team",
        "platform",
        "--team",
        "security",
        "--role",
        "approver",
    )
    assert code == 0
    assert captured["name"] == "ops-bot"
    assert captured["principal"] == "alice"
    assert captured["teams"] == ["platform", "security"]
    assert captured["role"] == "approver"
    assert "ops-bot" in capsys.readouterr().out

    with pytest.raises(SystemExit) as bad:
        monkeypatch.setattr(sys, "argv", ["recallkeeper", "token-issue", "ops-bot", "--role", "superuser"])
        cli.main()
    assert bad.value.code == 2


def test_audit_log_list_and_verify(
    monkeypatch: pytest.MonkeyPatch, tmp_data: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    if _ensure_real_or_fake_compliance(monkeypatch, tmp_data):
        from recallkeeper_mcp.compliance import record_audit_event

        st = MemoryStore(tmp_data / "recallkeeper.db", EmbeddingService(model_name="unused", enabled=False))
        try:
            record_audit_event(
                st,
                action="remember",
                tool="remember",
                client_id="svc-a",
                principal="alice",
                target_ids=("m1",),
            )
        finally:
            st.close()

        assert _run_cli(monkeypatch, "audit-log", "--limit", "10", "--action", "remember", "--client-id", "svc-a", "--json") == 0
        payload = json.loads(capsys.readouterr().out)
        assert len(payload["events"]) == 1
        assert payload["events"][0]["action"] == "remember"

        assert _run_cli(monkeypatch, "audit-log", "--verify", "--json") == 0
        ok = json.loads(capsys.readouterr().out)
        assert ok["ok"] is True

        st = MemoryStore(tmp_data / "recallkeeper.db", EmbeddingService(model_name="unused", enabled=False))
        try:
            st._conn.execute("UPDATE access_audit_log SET action = 'tampered' WHERE seq = 1")
            st._conn.commit()
        finally:
            st.close()

        assert _run_cli(monkeypatch, "audit-log", "--verify", "--json") == 1
        bad = json.loads(capsys.readouterr().out)
        assert bad["ok"] is False
        assert bad["broken_at_seq"] == 1
        return

    # Fallback when running before peer Wave 2 files land.
    calls: list[tuple[str, dict[str, object]]] = []
    mod = types.ModuleType("recallkeeper_mcp.compliance")

    def list_audit_events(_store, *, limit=100, action=None, client_id=None):
        calls.append(("list", {"limit": limit, "action": action, "client_id": client_id}))
        return [{"seq": 1, "ts": "2026-01-01T00:00:00Z", "action": "remember", "tool": "remember", "client_id": "svc-a", "principal": "alice"}]

    verify_state = {"ok": True}

    def verify_audit_chain(_store):
        if verify_state["ok"]:
            return {"ok": True, "entries": 1, "head_hash": "a" * 64, "broken_at_seq": None, "reason": None}
        return {"ok": False, "entries": 1, "head_hash": "a" * 64, "broken_at_seq": 1, "reason": "hash mismatch"}

    mod.list_audit_events = list_audit_events  # type: ignore[attr-defined]
    mod.verify_audit_chain = verify_audit_chain  # type: ignore[attr-defined]
    _install_fake_compliance(monkeypatch, mod)

    assert _run_cli(monkeypatch, "audit-log", "--limit", "5", "--action", "remember", "--client-id", "svc-a", "--json") == 0
    assert json.loads(capsys.readouterr().out)["events"][0]["action"] == "remember"
    assert calls[-1] == ("list", {"limit": 5, "action": "remember", "client_id": "svc-a"})
    assert _run_cli(monkeypatch, "audit-log", "--verify") == 0
    assert "OK" in capsys.readouterr().out
    verify_state["ok"] = False
    assert _run_cli(monkeypatch, "audit-log", "--verify") == 1
    assert "BROKEN" in capsys.readouterr().err


def test_legal_hold_set_clear_and_missing(
    monkeypatch: pytest.MonkeyPatch, tmp_data: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    if _ensure_real_or_fake_compliance(monkeypatch, tmp_data):
        st = MemoryStore(tmp_data / "recallkeeper.db", EmbeddingService(model_name="unused", enabled=False))
        try:
            mid = st.remember("Retain invoice 1004", "fact", "robin")
        finally:
            st.close()

        assert _run_cli(monkeypatch, "legal-hold", mid, "--reason", "audit", "--json") == 0
        out = json.loads(capsys.readouterr().out)
        assert out["id"] == mid and out["legal_hold"] is True

        assert _run_cli(monkeypatch, "legal-hold", mid, "--clear", "--reason", "closed", "--json") == 0
        out = json.loads(capsys.readouterr().out)
        assert out["id"] == mid and out["legal_hold"] is False

        assert _run_cli(monkeypatch, "legal-hold", "does-not-exist") == 2
        assert "not found" in capsys.readouterr().err.lower()
        return

    mod = types.ModuleType("recallkeeper_mcp.compliance")

    def set_legal_hold(_store, memory_id, *, hold=True, reason="", client_id="fleet", actor_bot="system"):
        if memory_id == "does-not-exist":
            raise ValueError(f"Memory not found: {memory_id}")
        return {"id": memory_id, "legal_hold": bool(hold), "reason": reason}

    mod.set_legal_hold = set_legal_hold  # type: ignore[attr-defined]
    _install_fake_compliance(monkeypatch, mod)

    assert _run_cli(monkeypatch, "legal-hold", "m1", "--reason", "audit", "--json") == 0
    assert json.loads(capsys.readouterr().out) == {"id": "m1", "legal_hold": True, "reason": "audit"}
    assert _run_cli(monkeypatch, "legal-hold", "m1", "--clear", "--json") == 0
    assert json.loads(capsys.readouterr().out) == {"id": "m1", "legal_hold": False, "reason": ""}
    assert _run_cli(monkeypatch, "legal-hold", "does-not-exist") == 2
    assert "not found" in capsys.readouterr().err.lower()


def test_purge_subject_dry_run_legal_hold_and_live(
    monkeypatch: pytest.MonkeyPatch, tmp_data: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Mutually exclusive required flags.
    with pytest.raises(SystemExit) as missing:
        monkeypatch.setattr(sys, "argv", ["recallkeeper", "purge-subject"])
        cli.main()
    assert missing.value.code == 2
    with pytest.raises(SystemExit) as both:
        monkeypatch.setattr(sys, "argv", ["recallkeeper", "purge-subject", "--entity", "a", "--principal", "b"])
        cli.main()
    assert both.value.code == 2

    if _ensure_real_or_fake_compliance(monkeypatch, tmp_data):
        from recallkeeper_mcp.compliance import set_legal_hold

        st = MemoryStore(tmp_data / "recallkeeper.db", EmbeddingService(model_name="unused", enabled=False))
        try:
            mid = st.remember("Principal Alice memo", "fact", "robin", principal="alice")
        finally:
            st.close()

        assert _run_cli(monkeypatch, "purge-subject", "--principal", "alice", "--json") == 0
        dry = json.loads(capsys.readouterr().out)
        assert dry["dry_run"] is True

        st = MemoryStore(tmp_data / "recallkeeper.db", EmbeddingService(model_name="unused", enabled=False))
        try:
            assert st._conn.execute("SELECT COUNT(*) FROM memories WHERE id = ?", (mid,)).fetchone()[0] == 1
            set_legal_hold(st, mid, hold=True, reason="case-1")
        finally:
            st.close()

        assert _run_cli(monkeypatch, "purge-subject", "--principal", "alice", "--yes") == 2
        assert "hold" in capsys.readouterr().err.lower()

        st = MemoryStore(tmp_data / "recallkeeper.db", EmbeddingService(model_name="unused", enabled=False))
        try:
            set_legal_hold(st, mid, hold=False, reason="closed")
        finally:
            st.close()

        assert _run_cli(monkeypatch, "purge-subject", "--principal", "alice", "--yes", "--json") == 0
        live = json.loads(capsys.readouterr().out)
        assert live["dry_run"] is False

        st = MemoryStore(tmp_data / "recallkeeper.db", EmbeddingService(model_name="unused", enabled=False))
        try:
            assert st._conn.execute("SELECT COUNT(*) FROM memories WHERE id = ?", (mid,)).fetchone()[0] == 0
        finally:
            st.close()
        return

    mod = types.ModuleType("recallkeeper_mcp.compliance")

    def purge_subject(_store, *, entity=None, principal=None, dry_run=True, client_id="fleet"):
        if principal == "held":
            raise ValueError("Cannot purge subject: 1 matching memory is under legal hold")
        return {"dry_run": dry_run, "entity": entity, "principal": principal, "memories": 1}

    mod.purge_subject = purge_subject  # type: ignore[attr-defined]
    _install_fake_compliance(monkeypatch, mod)

    assert _run_cli(monkeypatch, "purge-subject", "--principal", "alice", "--json") == 0
    assert json.loads(capsys.readouterr().out)["dry_run"] is True
    assert _run_cli(monkeypatch, "purge-subject", "--principal", "held", "--yes") == 2
    assert "legal hold" in capsys.readouterr().err.lower()
    assert _run_cli(monkeypatch, "purge-subject", "--entity", "acme", "--yes", "--json") == 0
    assert json.loads(capsys.readouterr().out)["dry_run"] is False
