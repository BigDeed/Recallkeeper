from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from recallkeeper_mcp.auth import FileTokenVerifier, read_token_file, read_tokens
from recallkeeper_mcp.client_policy import fleet_policy_marker_path
from recallkeeper_mcp.sensitivity import RESTRICTED as SENS_RESTRICTED
from tests.test_token_reload import Clock


def _write_token(path: Path, value: str, mode: int = 0o600) -> None:
    path.write_text(value + "\n", encoding="utf-8")
    path.chmod(mode)


@pytest.mark.skipif(os.name == "nt", reason="POSIX file mode enforcement disabled on Windows")
def test_read_token_file_rejects_group_readable(tmp_path: Path) -> None:
    path = tmp_path / "token"
    _write_token(path, "abc", mode=0o640)
    with pytest.raises(ValueError, match="mode 600"):
        read_token_file(path)


def test_read_tokens_primary_only(tmp_path: Path) -> None:
    primary = tmp_path / "token"
    _write_token(primary, "primary-token-value-000000000000")
    assert read_tokens(primary, tmp_path / "tokens") == ("primary-token-value-000000000000",)


@pytest.mark.asyncio
async def test_verifier_accepts_primary_and_extra(tmp_path: Path) -> None:
    primary = tmp_path / "token"
    tokens_dir = tmp_path / "tokens"
    tokens_dir.mkdir(mode=0o700)
    tokens_dir.chmod(0o700)
    _write_token(primary, "primary-token-value-000000000000")
    _write_token(tokens_dir / "claude-code", "claude-token-value-0000000000001")
    verifier = FileTokenVerifier(primary, tokens_dir)

    ok_primary = await verifier.verify_token("primary-token-value-000000000000")
    ok_extra = await verifier.verify_token("claude-token-value-0000000000001")
    rejected = await verifier.verify_token("wrong-token-value-00000000000000")
    assert ok_primary is not None and ok_primary.client_id == "fleet"
    assert ok_extra is not None and ok_extra.client_id == "claude-code"
    assert rejected is None


@pytest.mark.skipif(os.name == "nt", reason="POSIX file mode enforcement disabled on Windows")
def test_tokens_dir_must_be_mode_700(tmp_path: Path) -> None:
    primary = tmp_path / "token"
    tokens_dir = tmp_path / "tokens"
    tokens_dir.mkdir(mode=0o755)
    tokens_dir.chmod(0o755)
    _write_token(primary, "primary-token-value-000000000000")
    _write_token(tokens_dir / "claude-code", "claude-token-value-0000000000001")
    with pytest.raises(ValueError, match="mode 700"):
        read_tokens(primary, tokens_dir)


@pytest.mark.skipif(os.name == "nt", reason="POSIX file mode enforcement disabled on Windows")
def test_extra_token_file_must_be_mode_600(tmp_path: Path) -> None:
    primary = tmp_path / "token"
    tokens_dir = tmp_path / "tokens"
    tokens_dir.mkdir(mode=0o700)
    tokens_dir.chmod(0o700)
    _write_token(primary, "primary-token-value-000000000000")
    _write_token(tokens_dir / "claude-code", "claude-token-value-0000000000001", mode=0o644)
    with pytest.raises(ValueError, match="mode 600"):
        read_tokens(primary, tokens_dir)


@pytest.mark.skipif(os.name == "nt", reason="POSIX file mode enforcement disabled on Windows")
def test_verifier_construction_never_raises_on_bad_files(tmp_path: Path) -> None:
    primary = tmp_path / "token"
    tokens_dir = tmp_path / "tokens"
    tokens_dir.mkdir()
    tokens_dir.chmod(0o755)
    _write_token(primary, "primary-token-value-000000000000", mode=0o644)
    verifier = FileTokenVerifier(primary, tokens_dir)
    assert verifier.healthy is False
    assert verifier.policies == {}


# --------------------------------------------------- fleet policy sidecar removal


def _fleet_install(tmp_path: Path) -> tuple[Path, Path]:
    primary = tmp_path / "token"
    tdir = tmp_path / "tokens"
    tdir.mkdir()
    tdir.chmod(0o700)
    primary.write_text("fleet-token-aaaaaaaaaaaaaaaaaaaa\n", encoding="utf-8")
    primary.chmod(0o600)
    return primary, tdir


RESTRICTED = {
    "allowed_bots": ["claude-code"],
    "owner_words": False,
    "sensitivity_read": list(SENS_RESTRICTED),  # fleet may not narrow these
    "write": False,
    "tools_denied": ["undo"],
}


def test_fresh_install_without_a_sidecar_gets_the_fleet_default(tmp_path: Path) -> None:
    primary, tdir = _fleet_install(tmp_path)
    v = FileTokenVerifier(primary, tdir)
    assert "fleet" in v.policies
    assert v.policies["fleet"].write is True
    assert v.healthy is True


def test_deleting_a_configured_fleet_sidecar_denies_the_token(tmp_path: Path) -> None:
    """Removing the policy must not hand out MORE access than the policy allowed."""
    primary, tdir = _fleet_install(tmp_path)
    sidecar = tmp_path / "token.policy.json"
    sidecar.write_text(json.dumps(RESTRICTED), encoding="utf-8")

    restricted = FileTokenVerifier(primary, tdir)
    assert restricted.policies["fleet"].write is False
    assert fleet_policy_marker_path(primary).exists()

    sidecar.unlink()
    after = FileTokenVerifier(primary, tdir)
    assert "fleet" not in after.policies
    assert after.healthy is False


def test_removing_the_marker_is_an_explicit_opt_out(tmp_path: Path) -> None:
    primary, tdir = _fleet_install(tmp_path)
    sidecar = tmp_path / "token.policy.json"
    sidecar.write_text(json.dumps(RESTRICTED), encoding="utf-8")
    FileTokenVerifier(primary, tdir)
    sidecar.unlink()
    fleet_policy_marker_path(primary).unlink()

    restored = FileTokenVerifier(primary, tdir)
    assert restored.policies["fleet"].write is True


def test_a_restored_sidecar_works_again(tmp_path: Path) -> None:
    primary, tdir = _fleet_install(tmp_path)
    sidecar = tmp_path / "token.policy.json"
    body = json.dumps(RESTRICTED)
    sidecar.write_text(body, encoding="utf-8")
    FileTokenVerifier(primary, tdir)
    sidecar.unlink()
    assert "fleet" not in FileTokenVerifier(primary, tdir).policies

    sidecar.write_text(body, encoding="utf-8")
    assert FileTokenVerifier(primary, tdir).policies["fleet"].write is False


def test_deleting_the_sidecar_is_picked_up_while_running(tmp_path: Path, monkeypatch) -> None:
    """The reload signature includes the marker, so a deletion at runtime is noticed."""
    import asyncio

    from recallkeeper_mcp import auth as auth_mod

    clock = Clock()
    monkeypatch.setattr(auth_mod, "_now", clock)
    primary, tdir = _fleet_install(tmp_path)
    sidecar = tmp_path / "token.policy.json"
    sidecar.write_text(json.dumps(RESTRICTED), encoding="utf-8")
    fleet_value = primary.read_text(encoding="utf-8").strip()

    v = FileTokenVerifier(primary, tdir)
    assert v.policies["fleet"].write is False

    sidecar.unlink()
    clock.advance()
    # A request is what triggers the reload; verify_token is the production path.
    access = asyncio.run(v.verify_token(fleet_value))
    assert access is None
    assert "fleet" not in v.policies
    assert v.healthy is False
