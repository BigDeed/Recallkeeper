from __future__ import annotations

import asyncio

import json
from pathlib import Path

import pytest

from recallkeeper_mcp.auth import FileTokenVerifier, read_tokens
from recallkeeper_mcp.client_policy import (
    ClientPolicy,
    FLEET_DEFAULT,
    install_policies,
    load_policy_json,
)
from recallkeeper_mcp.policy_enforcement import (
    enforce_allowed_bot,
    enforce_write,
    policy_test_override,
    resolve_as_bot,
    strip_owner_words_if_needed,
)
from recallkeeper_mcp.server import build_app
from recallkeeper_mcp.store import MemoryStore


def _write_token(path: Path, value: str, mode: int = 0o600) -> None:
    path.write_text(value + "\n", encoding="utf-8")
    path.chmod(mode)


def _claude_policy() -> ClientPolicy:
    return ClientPolicy(
        client_id="claude-code",
        allowed_bots=frozenset({"claude-code"}),
        owner_words=False,
        sensitivity_read=frozenset(),
        write=True,
        tools_denied=frozenset(),
    )


def test_fleet_visible_clause_unchanged(store: MemoryStore) -> None:
    """A non-privileged as_bot on the fleet token sees normal rows plus its own."""
    clause, params = store._visible_clause("pike", "fleet")
    assert "?" in clause
    assert "pike" in params
    # The behaviour is what matters, not the exact SQL text: normal rows are readable.
    assert store._can_view(
        store._conn.execute(
            "SELECT * FROM memories WHERE id = ?",
            (store.remember("plain probe", "fact", "juno"),),
        ).fetchone(),
        "pike",
        "fleet",
    )


def test_restricted_client_cannot_as_bot_juno(store: MemoryStore) -> None:
    policy = _claude_policy()
    with pytest.raises(ValueError, match="may not use as_bot"):
        enforce_allowed_bot(policy, "juno", "as_bot")


def test_restricted_recall_hides_medical(store: MemoryStore) -> None:
    med = store.remember("Jonah pediatrician is Meadowlark", "fact", "juno")
    plain = store.remember("Jonah likes soccer", "fact", "claude-code")
    install_policies({"fleet": FLEET_DEFAULT, "claude-code": _claude_policy()})
    got = {r["id"] for r in store.recall("Jonah", limit=20, viewer="claude-code", client_id="claude-code")}
    assert plain in got and med not in got


def test_owner_words_stripped_for_restricted_client() -> None:
    policy = _claude_policy()
    assert strip_owner_words_if_needed(policy, "owner_words") == "bot_inferred"
    assert strip_owner_words_if_needed(policy, "bot_inferred") == "bot_inferred"


def test_owner_words_downgrades_rule(store: MemoryStore) -> None:
    install_policies({"fleet": FLEET_DEFAULT, "claude-code": _claude_policy()})
    out = store.remember_detailed(
        "Robin rule: always use backups",
        "rule",
        "claude-code",
        provenance="bot_inferred",
        source_ref="chat:1",
    )
    assert out["kind"] == "note"
    assert out.get("downgraded_from") == "rule"


def test_read_only_blocks_mutator() -> None:
    ro = ClientPolicy(
        client_id="ro",
        allowed_bots=frozenset({"claude-code"}),
        owner_words=False,
        sensitivity_read=frozenset(),
        write=False,
        tools_denied=frozenset(),
    )
    with pytest.raises(ValueError, match="read-only"):
        enforce_write(ro, "remember")


def test_default_as_bot_on_recall(store: MemoryStore) -> None:
    own = store.remember("Outlook saw Medicare marketing mail", "fact", "outlook")
    policy = _claude_policy()
    assert resolve_as_bot(policy, None) == "claude-code"
    install_policies({"fleet": FLEET_DEFAULT, "claude-code": policy})
    got = {r["id"] for r in store.recall("Medicare", viewer="claude-code", client_id="claude-code")}
    assert own not in got


def test_unknown_policy_field_rejected(tmp_path: Path) -> None:
    path = tmp_path / "x.policy.json"
    path.write_text(json.dumps({"allowed_bots": ["claude-code"], "extra": 1}), encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown policy fields"):
        load_policy_json(path, "claude-code")


@pytest.mark.asyncio
async def test_bad_extra_client_denied_but_fleet_and_good_extra_work(tmp_path: Path) -> None:
    primary = tmp_path / "token"
    tokens_dir = tmp_path / "tokens"
    tokens_dir.mkdir(mode=0o700)
    _write_token(primary, "primary-token-value-000000000000")
    _write_token(tokens_dir / "claude-code", "claude-token-value-0000000000001")
    _write_token(tokens_dir / "foo", "foo-token-value-00000000000000")
    verifier = FileTokenVerifier(primary, tokens_dir)

    assert await verifier.verify_token("primary-token-value-000000000000") is not None
    good = await verifier.verify_token("claude-token-value-0000000000001")
    assert good is not None and good.client_id == "claude-code"
    assert await verifier.verify_token("foo-token-value-00000000000000") is None


@pytest.mark.asyncio
async def test_malformed_policy_denies_that_client_only(tmp_path: Path) -> None:
    primary = tmp_path / "token"
    tokens_dir = tmp_path / "tokens"
    tokens_dir.mkdir(mode=0o700)
    _write_token(primary, "primary-token-value-000000000000")
    _write_token(tokens_dir / "claude-code", "claude-token-value-0000000000001")
    _write_token(tokens_dir / "broken", "broken-token-value-00000000000002")
    (tokens_dir / "broken.policy.json").write_text(
        json.dumps({"allowed_bots": ["claude-code"], "extra_field": 1}),
        encoding="utf-8",
    )
    verifier = FileTokenVerifier(primary, tokens_dir)

    assert await verifier.verify_token("primary-token-value-000000000000") is not None
    assert await verifier.verify_token("claude-token-value-0000000000001") is not None
    assert await verifier.verify_token("broken-token-value-00000000000002") is None
    assert "claude-code" in verifier.policies
    assert "broken" not in verifier.policies


def test_verifier_client_ids(tmp_path: Path) -> None:
    primary = tmp_path / "token"
    tokens_dir = tmp_path / "tokens"
    tokens_dir.mkdir(mode=0o700)
    _write_token(primary, "primary-token-value-000000000000")
    _write_token(tokens_dir / "claude-code", "claude-token-value-0000000000001")
    verifier = FileTokenVerifier(primary, tokens_dir)
    install_policies(verifier.policies)

    async def _check() -> None:
        primary_tok = await verifier.verify_token("primary-token-value-000000000000")
        extra = await verifier.verify_token("claude-token-value-0000000000001")
        assert primary_tok is not None and primary_tok.client_id == "fleet"
        assert extra is not None and extra.client_id == "claude-code"

    import asyncio

    asyncio.run(_check())


def test_policy_json_sidecar_overrides_bot_defaults(tmp_path: Path) -> None:
    tokens_dir = tmp_path / "tokens"
    tokens_dir.mkdir(mode=0o700)
    primary = tmp_path / "token"
    _write_token(primary, "primary-token-value-000000000000")
    _write_token(tokens_dir / "claude-code", "claude-token-value-0000000000001")
    policy_file = tokens_dir / "claude-code.policy.json"
    policy_file.write_text(
        json.dumps(
            {
                "allowed_bots": ["claude-code", "pike"],
                "owner_words": False,
                "write": True,
                "sensitivity_read": [],
                "tools_denied": [],
            }
        ),
        encoding="utf-8",
    )
    verifier = FileTokenVerifier(primary, tokens_dir)
    assert "pike" in verifier.policies["claude-code"].allowed_bots


def test_server_tool_policy_guard(store: MemoryStore, tmp_data: Path) -> None:
    settings = __import__("recallkeeper_mcp.config", fromlist=["Settings"]).Settings(
        data_dir=tmp_data,
        token_file=tmp_data / "token",
        host="127.0.0.1",
        port=0,
        max_content_bytes=65536,
        rate_limit_per_minute=1000,
    )
    mcp, _ = build_app(settings)
    remember = mcp._tool_manager._tools["remember"].fn
    policy = _claude_policy()
    with policy_test_override(policy):
        with pytest.raises(ValueError, match="read-only"):
            policy_ro = ClientPolicy(
                client_id="claude-code",
                allowed_bots=frozenset({"claude-code"}),
                owner_words=False,
                sensitivity_read=frozenset(),
                write=False,
                tools_denied=frozenset(),
            )
            with policy_test_override(policy_ro):
                asyncio.run(remember(content="x", kind="fact", source_bot="claude-code"))


def test_token_paths_skip_policy_json(tmp_path: Path) -> None:
    from recallkeeper_mcp.auth import token_file_paths

    primary = tmp_path / "token"
    tokens_dir = tmp_path / "tokens"
    tokens_dir.mkdir(mode=0o700)
    _write_token(primary, "primary-token-value-000000000000")
    _write_token(tokens_dir / "claude-code", "claude-token-value-0000000000001")
    (tokens_dir / "claude-code.policy.json").write_text("{}", encoding="utf-8")
    names = [p.name for p in token_file_paths(primary, tokens_dir)]
    assert "claude-code.policy.json" not in names
    assert read_tokens(primary, tokens_dir) == (
        "primary-token-value-000000000000",
        "claude-token-value-0000000000001",
    )