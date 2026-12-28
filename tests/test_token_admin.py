"""token-issue / token-revoke: the portable replacement for the bash helper scripts.

These commands exist so client-token management works on every platform. The scripts are now
thin wrappers over them, and tests/test_token_scripts.py still covers those wrappers.
"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path

import pytest

from recallkeeper_mcp.auth import FileTokenVerifier
from recallkeeper_mcp.token_admin import TokenError, issue_token, revoke_token


def _mode(path: Path) -> int:
    return path.stat().st_mode & 0o777


def test_issue_writes_token_and_policy_privately(tmp_path: Path) -> None:
    out = issue_token("claude-code", tokens_dir=tmp_path / "tokens")
    token = out["token_file"]
    policy = out["policy_file"]
    assert token.exists() and policy.exists()
    if os.name != "nt":
        assert _mode(token) == 0o600 and _mode(policy) == 0o600
        assert _mode(tmp_path / "tokens") == 0o700
    body = json.loads(policy.read_text())
    assert body["allowed_bots"] == ["claude-code"]
    assert body["write"] is True
    assert body["sensitivity_read"] == []


def test_issued_token_authenticates_with_its_policy(tmp_path: Path) -> None:
    data = tmp_path / "data"
    data.mkdir(exist_ok=True)
    primary = data / "token"
    primary.write_text("fleet-token-aaaaaaaaaaaaaaaaaaaa\n", encoding="utf-8")
    primary.chmod(0o600)
    out = issue_token("pike", tokens_dir=data / "tokens", read_only=True)

    verifier = FileTokenVerifier(primary, data / "tokens")
    access = asyncio.run(verifier.verify_token(out["token_file"].read_text().strip()))
    assert access is not None and access.client_id == "pike"
    assert verifier.policies["pike"].write is False


def test_the_token_value_is_never_returned(tmp_path: Path) -> None:
    out = issue_token("juno", tokens_dir=tmp_path / "tokens")
    value = out["token_file"].read_text().strip()
    assert value and value not in json.dumps({k: str(v) for k, v in out.items()})


def test_read_only_and_sensitivity_flags_reach_the_policy(tmp_path: Path) -> None:
    out = issue_token(
        "ci", tokens_dir=tmp_path / "tokens", bots=["pike"],
        read_only=True, sensitivity_read=["medical"], owner_words=True,
    )
    body = json.loads(out["policy_file"].read_text())
    assert body["write"] is False
    assert body["sensitivity_read"] == ["medical"]
    assert body["owner_words"] is True


def test_existing_token_is_never_overwritten(tmp_path: Path) -> None:
    out = issue_token("juno", tokens_dir=tmp_path / "tokens")
    before = out["token_file"].read_text()
    with pytest.raises(TokenError, match="Refusing to overwrite"):
        issue_token("juno", tokens_dir=tmp_path / "tokens")
    assert out["token_file"].read_text() == before


def test_an_invalid_bot_writes_nothing_at_all(tmp_path: Path) -> None:
    with pytest.raises(TokenError, match="not a registered bot id"):
        issue_token("juno", tokens_dir=tmp_path / "tokens", bots=["no-such-bot"])
    assert not (tmp_path / "tokens").exists()


def test_reserved_and_malformed_names_are_refused(tmp_path: Path) -> None:
    for bad in ("fleet", "token", "Bad Name", "-leading", "x" * 41):
        with pytest.raises(TokenError):
            issue_token(bad, tokens_dir=tmp_path / "tokens")


def test_a_name_that_is_not_a_bot_needs_an_explicit_bot(tmp_path: Path) -> None:
    with pytest.raises(TokenError, match="pass at least one bot"):
        issue_token("my-agent", tokens_dir=tmp_path / "tokens")
    out = issue_token("my-agent", tokens_dir=tmp_path / "tokens", bots=["pike"])
    assert json.loads(out["policy_file"].read_text())["allowed_bots"] == ["pike"]


def test_revoke_moves_and_keeps_both_files(tmp_path: Path) -> None:
    tokens = tmp_path / "tokens"
    out = issue_token("juno", tokens_dir=tokens)
    result = revoke_token("juno", tokens_dir=tokens)
    assert not out["token_file"].exists() and not out["policy_file"].exists()
    kept = sorted(p.name for p in result["moved_to"].iterdir())
    assert kept == ["juno", "juno.policy.json"]
    if os.name != "nt":
        assert _mode(result["moved_to"]) == 0o700


def test_revoke_refuses_reserved_and_missing(tmp_path: Path) -> None:
    tokens = tmp_path / "tokens"
    tokens.mkdir()
    for bad in ("fleet", "token"):
        with pytest.raises(TokenError, match="reserved"):
            revoke_token(bad, tokens_dir=tokens)
    with pytest.raises(TokenError, match="No token or policy"):
        revoke_token("absent", tokens_dir=tokens)


def test_a_revoked_token_no_longer_authenticates(tmp_path: Path) -> None:
    data = tmp_path / "data"
    data.mkdir(exist_ok=True)
    primary = data / "token"
    primary.write_text("fleet-token-aaaaaaaaaaaaaaaaaaaa\n", encoding="utf-8")
    primary.chmod(0o600)
    out = issue_token("pike", tokens_dir=data / "tokens")
    value = out["token_file"].read_text().strip()
    revoke_token("pike", tokens_dir=data / "tokens")

    verifier = FileTokenVerifier(primary, data / "tokens")
    assert asyncio.run(verifier.verify_token(value)) is None


def test_chmod_failure_does_not_break_issue(tmp_path: Path, monkeypatch) -> None:
    """Windows has no POSIX mode bits; a chmod failure must not abort the command."""
    def no_chmod(self, mode, *a, **k):  # noqa: ANN001
        raise OSError(22, "Invalid argument")

    monkeypatch.setattr(Path, "chmod", no_chmod)
    out = issue_token("juno", tokens_dir=tmp_path / "tokens")
    assert out["token_file"].exists() and out["policy_file"].exists()
