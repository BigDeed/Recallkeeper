"""Strict policy parsing, fail-closed token loading and owner_words default provenance."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from recallkeeper_mcp.auth import FileTokenVerifier
from recallkeeper_mcp.client_policy import FLEET_DEFAULT, KNOWN_TOOLS, ClientPolicy
from recallkeeper_mcp.policy_enforcement import get_current_policy, strip_owner_words_if_needed

PRIMARY = "primary-token-value-000000000000"
GOOD = "claude-token-value-0000000000001"
BAD = "broken-token-value-00000000000002"


def _write_token(path: Path, value: str) -> None:
    path.write_text(value + "\n", encoding="utf-8")
    path.chmod(0o600)


def _setup(tmp_path: Path) -> tuple[Path, Path]:
    primary = tmp_path / "token"
    tokens_dir = tmp_path / "tokens"
    tokens_dir.mkdir(mode=0o700)
    _write_token(primary, PRIMARY)
    _write_token(tokens_dir / "claude-code", GOOD)
    return primary, tokens_dir


def _policy(**over: object) -> dict:
    body: dict = {"allowed_bots": ["claude-code"], "owner_words": False, "write": True}
    body.update(over)
    return body


BAD_BODIES = {
    "string_bool_write": _policy(write="false"),
    "string_bool_owner_words": _policy(owner_words="false"),
    "int_bool": _policy(write=0),
    "string_not_list_bots": _policy(allowed_bots="claude-code"),
    "string_not_list_tools": _policy(tools_denied="remember"),
    "string_not_list_sens": _policy(sensitivity_read="medical"),
    "unknown_tool": _policy(tools_denied=["rememberr"]),
    "unknown_bot": _policy(allowed_bots=["claude-code", "nobody"]),
    "invalid_sensitivity": _policy(sensitivity_read=["secret"]),
    "non_string_item": _policy(allowed_bots=[1]),
    "empty_bots": _policy(allowed_bots=[]),
}


@pytest.mark.asyncio
@pytest.mark.parametrize("name", sorted(BAD_BODIES))
async def test_bad_extra_sidecar_denies_only_that_token(tmp_path: Path, name: str) -> None:
    primary, tokens_dir = _setup(tmp_path)
    _write_token(tokens_dir / "broken", BAD)
    (tokens_dir / "broken.policy.json").write_text(json.dumps(BAD_BODIES[name]), encoding="utf-8")
    verifier = FileTokenVerifier(primary, tokens_dir)
    assert await verifier.verify_token(BAD) is None
    assert await verifier.verify_token(PRIMARY) is not None
    assert await verifier.verify_token(GOOD) is not None


@pytest.mark.asyncio
async def test_bad_json_sidecar_denies_only_that_token(tmp_path: Path) -> None:
    primary, tokens_dir = _setup(tmp_path)
    _write_token(tokens_dir / "broken", BAD)
    (tokens_dir / "broken.policy.json").write_text("{not json", encoding="utf-8")
    verifier = FileTokenVerifier(primary, tokens_dir)
    assert await verifier.verify_token(BAD) is None
    assert await verifier.verify_token(GOOD) is not None
    assert await verifier.verify_token(PRIMARY) is not None


FLEET_BAD = {
    "narrows_sensitivity": {"sensitivity_read": []},
    "narrows_sensitivity_partial": {"sensitivity_read": ["medical"]},
    "string_bool": {"write": "false"},
    "string_list": {"allowed_bots": "juno"},
    "unknown_tool": {"tools_denied": ["nope"]},
    "unknown_bot": {"allowed_bots": ["nobody"]},
    "invalid_sensitivity": {"sensitivity_read": ["medical", "bogus"]},
}


@pytest.mark.asyncio
@pytest.mark.parametrize("name", sorted(FLEET_BAD))
async def test_invalid_fleet_sidecar_denies_primary_only(tmp_path: Path, name: str) -> None:
    primary, tokens_dir = _setup(tmp_path)
    (tmp_path / "token.policy.json").write_text(json.dumps(FLEET_BAD[name]), encoding="utf-8")
    verifier = FileTokenVerifier(primary, tokens_dir)
    assert await verifier.verify_token(PRIMARY) is None
    assert await verifier.verify_token(GOOD) is not None
    assert "fleet" not in verifier.policies


@pytest.mark.asyncio
async def test_invalid_json_fleet_sidecar_denies_primary(tmp_path: Path) -> None:
    primary, tokens_dir = _setup(tmp_path)
    (tmp_path / "token.policy.json").write_text("][", encoding="utf-8")
    verifier = FileTokenVerifier(primary, tokens_dir)
    assert await verifier.verify_token(PRIMARY) is None
    assert await verifier.verify_token(GOOD) is not None


@pytest.mark.asyncio
async def test_valid_fleet_sidecar_applies(tmp_path: Path) -> None:
    primary, tokens_dir = _setup(tmp_path)
    (tmp_path / "token.policy.json").write_text(
        json.dumps({"write": False, "tools_denied": ["forget"]}), encoding="utf-8"
    )
    verifier = FileTokenVerifier(primary, tokens_dir)
    got = await verifier.verify_token(PRIMARY)
    assert got is not None and got.client_id == "fleet"
    assert verifier.policies["fleet"].write is False
    assert verifier.policies["fleet"].tools_denied == frozenset({"forget"})
    assert verifier.policies["fleet"].sensitivity_read == FLEET_DEFAULT.sensitivity_read


@pytest.mark.asyncio
async def test_tokens_fleet_file_is_denied(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    primary, tokens_dir = _setup(tmp_path)
    _write_token(tokens_dir / "fleet", "impostor-token-value-000000000003")
    (tokens_dir / "fleet.policy.json").write_text(
        json.dumps({"allowed_bots": ["juno"]}), encoding="utf-8"
    )
    verifier = FileTokenVerifier(primary, tokens_dir)
    assert await verifier.verify_token("impostor-token-value-000000000003") is None
    got = await verifier.verify_token(PRIMARY)
    assert got is not None and got.client_id == "fleet"
    assert verifier.policies["fleet"] == FLEET_DEFAULT
    assert "impostor-token-value" not in caplog.text


@pytest.mark.asyncio
async def test_duplicate_token_value_does_not_remap(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    primary, tokens_dir = _setup(tmp_path)
    _write_token(tokens_dir / "pike", PRIMARY)
    verifier = FileTokenVerifier(primary, tokens_dir)
    got = await verifier.verify_token(PRIMARY)
    assert got is not None and got.client_id == "fleet"
    assert "pike" not in verifier.policies
    assert PRIMARY not in caplog.text


@pytest.mark.asyncio
async def test_duplicate_between_extras_first_sorted_wins(tmp_path: Path) -> None:
    primary, tokens_dir = _setup(tmp_path)
    _write_token(tokens_dir / "pike", GOOD)
    verifier = FileTokenVerifier(primary, tokens_dir)
    got = await verifier.verify_token(GOOD)
    assert got is not None and got.client_id == "claude-code"
    assert "pike" not in verifier.policies


@pytest.mark.asyncio
async def test_invalid_duplicate_sidecar_does_not_deny_primary(tmp_path: Path) -> None:
    primary, tokens_dir = _setup(tmp_path)
    _write_token(tokens_dir / "pike", PRIMARY)
    (tokens_dir / "pike.policy.json").write_text("{bad", encoding="utf-8")
    verifier = FileTokenVerifier(primary, tokens_dir)
    assert await verifier.verify_token(PRIMARY) is not None


def test_known_tools_match_server(store, tmp_data: Path) -> None:
    from recallkeeper_mcp.config import Settings
    from recallkeeper_mcp.server import create_mcp_server

    settings = Settings(
        data_dir=tmp_data, token_file=tmp_data / "token", host="127.0.0.1", port=0,
        max_content_bytes=65536, rate_limit_per_minute=1000,
    )
    mcp = create_mcp_server(settings, store)
    assert set(mcp._tool_manager._tools) == set(KNOWN_TOOLS)


def test_no_token_context_raises() -> None:
    with pytest.raises(PermissionError):
        get_current_policy()


def _policy_obj(owner_words: bool) -> ClientPolicy:
    return ClientPolicy(
        client_id="claude-code",
        allowed_bots=frozenset({"claude-code", "robin"}),
        owner_words=owner_words,
        sensitivity_read=frozenset(),
        write=True,
        tools_denied=frozenset(),
    )


@pytest.mark.parametrize("bot", ["robin", "Robin", "milo", "owner", "Mr Robin"])
def test_omitted_provenance_owner_downgraded(bot: str) -> None:
    assert strip_owner_words_if_needed(_policy_obj(False), None, bot) == "bot_inferred"
    assert strip_owner_words_if_needed(_policy_obj(False), "", bot) == "bot_inferred"


@pytest.mark.parametrize("bot", ["robin", "milo"])
def test_omitted_provenance_owner_allowed_with_owner_words(bot: str) -> None:
    assert strip_owner_words_if_needed(_policy_obj(True), None, bot) is None


def test_omitted_provenance_other_bots_unchanged() -> None:
    assert strip_owner_words_if_needed(_policy_obj(False), None, "claude-code") is None
    assert strip_owner_words_if_needed(_policy_obj(False), None) is None


def test_omitted_provenance_unknown_bot_rejected() -> None:
    with pytest.raises(ValueError):
        strip_owner_words_if_needed(_policy_obj(False), None, "nobody")


def test_explicit_provenance_unchanged() -> None:
    p = _policy_obj(False)
    assert strip_owner_words_if_needed(p, "owner_words", "claude-code") == "bot_inferred"
    assert strip_owner_words_if_needed(p, "bot_inferred", "robin") == "bot_inferred"
    assert strip_owner_words_if_needed(p, "imported", "robin") == "imported"
    assert strip_owner_words_if_needed(_policy_obj(True), "owner_words", "robin") == "owner_words"


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX bash script test")
def test_issue_token_refuses_fleet(tmp_path: Path) -> None:
    script = Path(__file__).resolve().parent.parent / "scripts" / "issue-token.sh"
    env = {"PATH": "/usr/bin:/bin", "HOME": str(tmp_path), "RECALLKEEPER_DATA_DIR": str(tmp_path / "d")}
    res = subprocess.run(["bash", str(script), "fleet"], env=env, capture_output=True, text=True)
    assert res.returncode != 0
    assert "reserved" in res.stderr
    assert not (tmp_path / "d").exists()
