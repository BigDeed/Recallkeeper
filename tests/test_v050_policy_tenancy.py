"""Tests for v0.5.0 Wave 2 principal/teams/role policies, audit wiring, and deferred SIGHUP."""

from __future__ import annotations

import asyncio
import json
import os
import signal
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from recallkeeper_mcp import site_profile
from recallkeeper_mcp.auth import FileTokenVerifier, generate_token
from recallkeeper_mcp.client_policy import (
    ClientPolicy,
    install_policies,
    load_policy_json,
    may_replace_owner_rules,
    owner_level,
    policy_for_token_file,
)
from recallkeeper_mcp.config import Settings
from recallkeeper_mcp.embeddings import EmbeddingService
from recallkeeper_mcp.policy_enforcement import (
    enforce_team_access,
    policy_test_override,
    resolve_project,
    strip_owner_words_if_needed,
)
from recallkeeper_mcp.secrets_guard import SecretFound
from recallkeeper_mcp.server import (
    consume_pending_profile_reload,
    create_mcp_server,
    install_sighup_reload,
    request_profile_reload,
)
from recallkeeper_mcp.store import MemoryStore
from recallkeeper_mcp.token_admin import TokenError, issue_token


def _disabled_embeddings() -> EmbeddingService:
    return EmbeddingService(model_name="disabled", enabled=False, _model=None)


def _write_token(path: Path, value: str) -> None:
    path.write_text(value + "\n", encoding="utf-8")
    os.chmod(path, 0o600)


def test_client_policy_parses_principal_teams_role_and_overlay(tmp_path: Path) -> None:
    primary = tmp_path / "token"
    _write_token(primary, generate_token())
    tokens = tmp_path / "tokens"
    tokens.mkdir(mode=0o700)
    _write_token(tokens / "juno", generate_token())
    pol_path = tokens / "juno.policy.json"
    pol_path.write_text(
        json.dumps(
            {
                "allowed_bots": ["juno"],
                "owner_words": False,
                "write": True,
                "principal": "alice",
                "teams": ["eng", "ops"],
                "role": "approver",
            }
        ),
        encoding="utf-8",
    )
    pol = policy_for_token_file(tokens / "juno", primary, tokens)
    assert pol.principal == "alice"
    assert pol.teams == frozenset({"eng", "ops"})
    assert pol.role == "approver"

    for idx, bad in enumerate(
        [
            {"allowed_bots": ["juno"], "role": "superuser"},
            {"allowed_bots": ["juno"], "principal": "   "},
            {"allowed_bots": ["juno"], "principal": "bad\nline"},
            {"allowed_bots": ["juno"], "teams": [""]},
            {"allowed_bots": ["juno"], "teams": "eng"},
            {"allowed_bots": ["juno"], "teams": ["team:"]},
        ]
    ):
        p = tmp_path / f"bad-{idx}.policy.json"
        p.write_text(json.dumps(bad), encoding="utf-8")
        with pytest.raises(ValueError):
            load_policy_json(p, f"bad-{idx}")


def test_issue_token_principal_teams_role(tmp_path: Path) -> None:
    tokens = tmp_path / "tokens"
    out = issue_token(
        "alice-tok",
        tokens_dir=tokens,
        bots=["juno"],
        principal="alice",
        teams=["ops", "eng"],
        role="admin",
    )
    data = json.loads(out["policy_file"].read_text(encoding="utf-8"))
    assert data["principal"] == "alice"
    assert data["teams"] == ["eng", "ops"]
    assert data["role"] == "admin"

    # Default policy omits tenancy keys when not specified.
    plain = issue_token("plain-tok", tokens_dir=tokens, bots=["juno"])
    plain_data = json.loads(plain["policy_file"].read_text(encoding="utf-8"))
    for key in ("principal", "teams", "role"):
        assert key not in plain_data

    with pytest.raises(TokenError, match="role"):
        issue_token("bad-role", tokens_dir=tokens, bots=["juno"], role="owner")
    with pytest.raises(TokenError, match="--principal"):
        issue_token("bad-princ", tokens_dir=tokens, bots=["juno"], principal="  ")
    with pytest.raises(TokenError, match="--team"):
        issue_token("bad-team", tokens_dir=tokens, bots=["juno"], teams=[])


def test_role_authority_and_team_access_enforcement() -> None:
    admin = ClientPolicy(
        client_id="c-admin",
        allowed_bots=frozenset({"juno"}),
        owner_words=False,
        sensitivity_read=frozenset(),
        write=True,
        tools_denied=frozenset(),
        principal="alice",
        teams=frozenset({"eng"}),
        projects=frozenset({"alpha"}),
        role="admin",
    )
    approver = ClientPolicy(
        client_id="c-approver",
        allowed_bots=frozenset({"juno"}),
        owner_words=False,
        sensitivity_read=frozenset(),
        write=True,
        tools_denied=frozenset(),
        principal="bob",
        teams=frozenset({"eng"}),
        projects=frozenset(),
        role="approver",
    )
    ro_admin = ClientPolicy(
        client_id="c-ro-admin",
        allowed_bots=frozenset({"juno"}),
        owner_words=False,
        sensitivity_read=frozenset(),
        write=False,
        tools_denied=frozenset(),
        role="admin",
    )
    member = ClientPolicy(
        client_id="c-member",
        allowed_bots=frozenset({"juno"}),
        owner_words=False,
        sensitivity_read=frozenset(),
        write=True,
        tools_denied=frozenset(),
        teams=frozenset({"eng"}),
        projects=frozenset({"alpha"}),
        role="member",
    )
    install_policies({p.client_id: p for p in (admin, approver, ro_admin, member)})

    assert owner_level("c-admin") is True
    assert may_replace_owner_rules("c-admin") is True
    assert owner_level("c-approver") is True
    assert may_replace_owner_rules("c-approver") is True
    assert owner_level("c-ro-admin") is False
    assert owner_level("c-member") is False
    assert may_replace_owner_rules("c-member") is False

    assert strip_owner_words_if_needed(admin, "owner_words", "juno") == "owner_words"
    assert strip_owner_words_if_needed(approver, "owner_words", "juno") == "owner_words"
    assert strip_owner_words_if_needed(ro_admin, "owner_words", "juno") == "bot_inferred"
    assert strip_owner_words_if_needed(member, "owner_words", "juno") == "bot_inferred"

    # team:<slug> checks policy.teams instead of policy.projects.
    assert resolve_project(approver, "team:eng") == "team:eng"
    with pytest.raises(ValueError, match="may not use team"):
        resolve_project(approver, "team:sec")
    with pytest.raises(ValueError, match="may not use project"):
        resolve_project(approver, "alpha")
    assert enforce_team_access(approver, "eng") == "eng"
    assert enforce_team_access(approver, "team:eng") == "eng"
    with pytest.raises(ValueError, match="may not use team"):
        enforce_team_access(approver, "sec")


def test_server_audit_wiring_principal_and_team_scope(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tok_file = tmp_path / "token"
    _write_token(tok_file, generate_token())
    store = MemoryStore(tmp_path / "recallkeeper.db", _disabled_embeddings(), allow_create=True)
    events: list[dict[str, object]] = []

    def fake_record(_store, **kwargs):
        events.append(kwargs)
        return {"seq": len(events)}

    fake_compliance = type("FakeCompliance", (), {"record_audit_event": staticmethod(fake_record)})()
    cfg = Settings(
        data_dir=tmp_path,
        token_file=tok_file,
        tokens_dir=tmp_path / "tokens",
        host="127.0.0.1",
        port=47970,
        max_content_bytes=65536,
        rate_limit_per_minute=100,
        toolsets="all",
    )
    pol = ClientPolicy(
        client_id="alice-client",
        allowed_bots=frozenset({"juno"}),
        owner_words=False,
        sensitivity_read=frozenset(),
        write=True,
        tools_denied=frozenset({"stats"}),
        projects=frozenset(),
        teams=frozenset({"eng"}),
        principal="alice",
        role="approver",
    )
    install_policies({"alice-client": pol})
    mcp = create_mcp_server(cfg, store)

    try:
        monkeypatch.delenv("RECALLKEEPER_AUDIT_READS", raising=False)
        monkeypatch.delenv("NEURALINK_AUDIT_READS", raising=False)
        with (
            patch.dict("sys.modules", {"recallkeeper_mcp.compliance": fake_compliance}),
            patch.object(
                store,
                "remember_detailed",
                return_value={"id": "mem-1", "scope": "team", "sensitivity": "normal", "warnings": []},
            ) as mock_rem,
            patch.object(
                store,
                "supersede_detailed",
                return_value={"id": "mem-2", "scope": "team", "sensitivity": "normal", "warnings": []},
            ) as mock_sup,
            patch.object(store, "recall", return_value=[{"id": "mem-1"}]),
            policy_test_override(pol),
        ):
            # scope="team", project="eng" checks policy.teams (not empty policy.projects) and passes principal.
            asyncio.run(
                mcp.call_tool(
                    "remember",
                    {
                        "content": "Team rule",
                        "kind": "rule",
                        "source_bot": "juno",
                        "provenance": "owner_words",
                        "scope": "team",
                        "project": "eng",
                    },
                )
            )
            assert mock_rem.call_args.kwargs["principal"] == "alice"
            assert mock_rem.call_args.kwargs["provenance"] == "owner_words"
            assert mock_rem.call_args.kwargs["write_scope"].scope == "team"
            assert mock_rem.call_args.kwargs["write_scope"].key == "eng"

            asyncio.run(
                mcp.call_tool(
                    "supersede",
                    {"old_id": "mem-1", "new_content": "Team rule v2", "source_bot": "juno"},
                )
            )
            assert mock_sup.call_args.kwargs["principal"] == "alice"

            # Unauthorized team rejected and audited as policy_denied.
            with pytest.raises(Exception, match="may not use team"):
                asyncio.run(
                    mcp.call_tool(
                        "remember",
                        {
                            "content": "Wrong team",
                            "kind": "fact",
                            "source_bot": "juno",
                            "scope": "team",
                            "project": "sec",
                        },
                    )
                )

            # Denied tool audited as policy_denied.
            with pytest.raises(Exception, match="may not call tool"):
                asyncio.run(mcp.call_tool("stats", {}))

            # SecretFound audited without leaking secret text.
            with patch.object(store, "remember_detailed", side_effect=SecretFound("Rejected: secret")):
                with pytest.raises(Exception):
                    asyncio.run(
                        mcp.call_tool(
                            "remember",
                            {"content": "sk_" + "live_" + "a" * 24, "kind": "fact", "source_bot": "juno"},
                        )
                    )

            # Default reads are NOT audited.
            before_read = len(events)
            asyncio.run(mcp.call_tool("recall", {"query": "rule"}))
            assert len(events) == before_read

            # Opt-in AUDIT_READS=1 logs read events.
            monkeypatch.setenv("RECALLKEEPER_AUDIT_READS", "1")
            asyncio.run(mcp.call_tool("recall", {"query": "rule"}))
            assert len(events) == before_read + 1
            assert events[-1]["action"] == "read"
            assert events[-1]["principal"] == "alice"
            assert events[-1]["target_ids"] == ["mem-1"]

        actions = [e["action"] for e in events]
        assert actions.count("mutate") == 2
        assert actions.count("policy_denied") == 2
        assert actions.count("secret_blocked") == 1
        assert all("sk_" + "live_" not in str(e) for e in events)
    finally:
        store.close()


def test_sighup_defers_profile_reload_outside_signal_handler(tmp_path: Path) -> None:
    if not hasattr(signal, "SIGHUP"):
        pytest.skip("SIGHUP unavailable on this platform")
    tok_file = tmp_path / "token"
    _write_token(tok_file, generate_token())
    verifier = FileTokenVerifier(tok_file, tmp_path / "tokens")
    captured: dict[str, object] = {}

    def fake_signal(_sig: int, handler: object) -> None:
        captured["handler"] = handler

    reload_mock = MagicMock()
    with (
        patch("recallkeeper_mcp.server.signal.signal", side_effect=fake_signal),
        patch.object(site_profile, "reload_profile", reload_mock, create=True),
    ):
        assert install_sighup_reload(verifier) is True
        handler = captured["handler"]
        assert callable(handler)
        handler(signal.SIGHUP, None)
        # Signal handler must NOT call reload_profile synchronously.
        reload_mock.assert_not_called()
        assert verifier._force is True
        assert consume_pending_profile_reload() is True
        reload_mock.assert_called_once_with(force=True)
        # Subsequent poll is a no-op.
        assert consume_pending_profile_reload() is False
        reload_mock.assert_called_once_with(force=True)

    # Bad profile during deferred reload is caught cleanly.
    request_profile_reload()
    with patch.object(site_profile, "reload_profile", side_effect=ValueError("bad toml"), create=True):
        assert consume_pending_profile_reload() is False


def test_server_end_to_end_real_compliance_and_principal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from recallkeeper_mcp.compliance import list_audit_events, verify_audit_chain

    tok_file = tmp_path / "token"
    _write_token(tok_file, generate_token())
    store = MemoryStore(tmp_path / "recallkeeper.db", _disabled_embeddings(), allow_create=True)
    cfg = Settings(
        data_dir=tmp_path,
        token_file=tok_file,
        tokens_dir=tmp_path / "tokens",
        host="127.0.0.1",
        port=47971,
        max_content_bytes=65536,
        rate_limit_per_minute=100,
        toolsets="all",
    )
    pol = ClientPolicy(
        client_id="bob-client",
        allowed_bots=frozenset({"juno"}),
        owner_words=False,
        sensitivity_read=frozenset(),
        write=True,
        tools_denied=frozenset({"stats"}),
        projects=frozenset(),
        teams=frozenset({"ops"}),
        principal="bob",
        role="approver",
    )
    install_policies({"bob-client": pol})
    mcp = create_mcp_server(cfg, store)

    try:
        monkeypatch.delenv("RECALLKEEPER_AUDIT_READS", raising=False)
        monkeypatch.delenv("NEURALINK_AUDIT_READS", raising=False)
        with policy_test_override(pol):
            res = asyncio.run(
                mcp.call_tool(
                    "remember",
                    {
                        "content": "Ops runbook decision",
                        "kind": "decision",
                        "source_bot": "juno",
                        "provenance": "owner_words",
                        "scope": "team",
                        "project": "ops",
                    },
                )
            )
            mem = res[1] if isinstance(res, tuple) else res
            assert isinstance(mem, dict)
            row = store._conn.execute(
                "SELECT principal, scope, scope_key, provenance, kind FROM memories WHERE id = ?",
                (mem["id"],),
            ).fetchone()
            assert tuple(row) == ("bob", "team", "ops", "owner_words", "decision")

            # Scope mismatch: scope='project' with team:<slug> rejected.
            with pytest.raises(Exception, match="Use scope 'team'"):
                asyncio.run(
                    mcp.call_tool(
                        "remember",
                        {
                            "content": "Bad scope",
                            "kind": "fact",
                            "source_bot": "juno",
                            "scope": "project",
                            "project": "team:ops",
                        },
                    )
                )

            # Denied tool + SecretFound + opt-in read.
            with pytest.raises(Exception, match="may not call tool"):
                asyncio.run(mcp.call_tool("stats", {}))
            with pytest.raises(Exception):
                asyncio.run(
                    mcp.call_tool(
                        "remember",
                        {"content": "sk_" + "live_" + "b" * 24, "kind": "fact", "source_bot": "juno"},
                    )
                )
            before = list_audit_events(store)
            asyncio.run(mcp.call_tool("recall", {"query": "runbook", "project": "team:ops"}))
            assert len(list_audit_events(store)) == len(before)

            monkeypatch.setenv("RECALLKEEPER_AUDIT_READS", "1")
            asyncio.run(mcp.call_tool("recall", {"query": "runbook", "project": "team:ops"}))

        chain = verify_audit_chain(store)
        assert chain["ok"] is True
        events = list_audit_events(store)
        actions = [e["action"] for e in events]
        assert actions.count("mutate") == 1
        assert actions.count("policy_denied") == 1
        assert actions.count("secret_blocked") == 1
        assert actions.count("read") == 1
        assert all("sk_" + "live_" not in json.dumps(e) for e in events)
    finally:
        store.close()
