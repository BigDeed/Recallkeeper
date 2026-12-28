"""Token and policy files are re-read while the server runs (no restart needed)."""

from __future__ import annotations

import json
import logging
import os
import signal
from pathlib import Path

import pytest
from starlette.testclient import TestClient

from recallkeeper_mcp import __version__, auth
from recallkeeper_mcp.auth import FileTokenVerifier
from recallkeeper_mcp.client_policy import get_policy, install_policies
from recallkeeper_mcp.config import Settings
from recallkeeper_mcp.embeddings import EmbeddingService
from recallkeeper_mcp.server import create_mcp_server, install_sighup_reload
from recallkeeper_mcp.store import MemoryStore

FLEET = "fleet-token-value-000000000000000"
CLAUDE = "claude-token-value-0000000000001"
PIKE = "pike-token-value-000000000002"


class Clock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t

    def advance(self, seconds: float = 6.0) -> None:
        self.t += seconds


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> Clock:
    c = Clock()
    monkeypatch.setattr(auth, "_now", c)
    return c


def _tok(path: Path, value: str, mode: int = 0o600) -> None:
    path.write_text(value + "\n", encoding="utf-8")
    path.chmod(mode)


def _pol(path: Path, body: dict) -> None:
    path.write_text(json.dumps(body), encoding="utf-8")


@pytest.fixture
def layout(tmp_path: Path) -> tuple[Path, Path]:
    primary = tmp_path / "token"
    tdir = tmp_path / "tokens"
    tdir.mkdir()
    tdir.chmod(0o700)
    _tok(primary, FLEET)
    _tok(tdir / "claude-code", CLAUDE)
    return primary, tdir


async def _client(v: FileTokenVerifier, token: str) -> str | None:
    got = await v.verify_token(token)
    return None if got is None else got.client_id


@pytest.mark.asyncio
async def test_token_added_after_start_is_accepted(layout, clock) -> None:
    primary, tdir = layout
    v = FileTokenVerifier(primary, tdir)
    assert await _client(v, PIKE) is None
    _tok(tdir / "pike", PIKE)
    clock.advance(1)  # inside the 5 s window: not looked at yet
    assert await _client(v, PIKE) is None
    clock.advance(6)
    assert await _client(v, PIKE) == "pike"
    assert get_policy("pike").client_id == "pike"  # registry was refreshed too


@pytest.mark.asyncio
async def test_deleted_token_is_rejected(layout, clock) -> None:
    primary, tdir = layout
    v = FileTokenVerifier(primary, tdir)
    assert await _client(v, CLAUDE) == "claude-code"
    (tdir / "claude-code").unlink()
    clock.advance()
    assert await _client(v, CLAUDE) is None
    assert await _client(v, FLEET) == "fleet"


@pytest.mark.asyncio
async def test_policy_change_to_read_only_takes_effect(layout, clock) -> None:
    primary, tdir = layout
    v = FileTokenVerifier(primary, tdir)
    install_policies(v.policies)
    assert get_policy("claude-code").write is True
    _pol(tdir / "claude-code.policy.json", {"allowed_bots": ["claude-code"], "write": False})
    clock.advance()
    assert await _client(v, CLAUDE) == "claude-code"
    assert get_policy("claude-code").write is False


@pytest.mark.asyncio
async def test_token_before_policy_denied_then_accepted(layout, clock) -> None:
    primary, tdir = layout
    v = FileTokenVerifier(primary, tdir)
    _tok(tdir / "helper", "helper-token-value-00000000003")  # not a bot id: needs a sidecar
    clock.advance()
    assert await _client(v, "helper-token-value-00000000003") is None
    _pol(tdir / "helper.policy.json", {"allowed_bots": ["juno"]})
    clock.advance()
    assert await _client(v, "helper-token-value-00000000003") == "helper"


@pytest.mark.asyncio
async def test_unchanged_files_are_not_reloaded(layout, clock, monkeypatch) -> None:
    primary, tdir = layout
    v = FileTokenVerifier(primary, tdir)
    calls = []
    orig = v._load
    monkeypatch.setattr(v, "_load", lambda: calls.append(1) or orig())
    clock.advance()
    await _client(v, FLEET)
    assert calls == []


@pytest.mark.skipif(os.name == "nt", reason="POSIX file mode enforcement disabled on Windows")
@pytest.mark.asyncio
async def test_tokens_dir_755_ignores_extras_not_fleet(layout, clock, caplog) -> None:
    primary, tdir = layout
    tdir.chmod(0o755)
    with caplog.at_level(logging.ERROR):
        v = FileTokenVerifier(primary, tdir)  # must not raise
    assert "Ignoring ALL extra tokens" in caplog.text
    assert await _client(v, FLEET) == "fleet"
    assert await _client(v, CLAUDE) is None
    assert v.healthy is True
    # Fixing the mode brings the extras back without a restart.
    tdir.chmod(0o700)
    clock.advance()
    assert await _client(v, CLAUDE) == "claude-code"


@pytest.mark.skipif(os.name == "nt", reason="POSIX file mode enforcement disabled on Windows")
@pytest.mark.asyncio
async def test_tokens_dir_made_open_after_start_ignores_extras(layout, clock) -> None:
    primary, tdir = layout
    v = FileTokenVerifier(primary, tdir)
    assert await _client(v, CLAUDE) == "claude-code"
    tdir.chmod(0o755)
    clock.advance()
    assert await _client(v, CLAUDE) is None
    assert await _client(v, FLEET) == "fleet"


@pytest.mark.skipif(os.name == "nt", reason="POSIX file mode enforcement disabled on Windows")
@pytest.mark.asyncio
async def test_fleet_token_file_640_is_denied_and_unhealthy(layout, clock, caplog) -> None:
    """Choice: a primary token file wider than 600 is DENIED (fail closed, same rule as every
    other token file and as G1), not served with a warning. Other clients keep working, and
    healthy is False so /health shows ok=false."""
    primary, tdir = layout
    primary.chmod(0o640)
    with caplog.at_level(logging.ERROR):
        v = FileTokenVerifier(primary, tdir)  # must not raise
    assert "DISABLED" in caplog.text
    assert FLEET not in caplog.text
    assert await _client(v, FLEET) is None
    assert await _client(v, CLAUDE) == "claude-code"
    assert v.healthy is False
    primary.chmod(0o600)
    clock.advance()
    assert await _client(v, FLEET) == "fleet"
    assert v.healthy is True


@pytest.mark.asyncio
async def test_missing_primary_does_not_crash(tmp_path: Path) -> None:
    v = FileTokenVerifier(tmp_path / "nope", None)
    assert v.healthy is False
    assert await _client(v, "anything") is None


@pytest.mark.asyncio
async def test_invalid_primary_sidecar_after_start_denies_fleet(layout, clock) -> None:
    primary, tdir = layout
    v = FileTokenVerifier(primary, tdir)
    assert await _client(v, FLEET) == "fleet"
    _pol(primary.parent / "token.policy.json", {"write": "false"})
    clock.advance()
    assert await _client(v, FLEET) is None
    assert await _client(v, CLAUDE) == "claude-code"
    assert v.healthy is False
    # Fixing it restores the fleet token.
    _pol(primary.parent / "token.policy.json", {"write": False})
    clock.advance()
    assert await _client(v, FLEET) == "fleet"
    assert v.healthy is True


@pytest.mark.asyncio
async def test_g1_rules_survive_reload(layout, clock) -> None:
    primary, tdir = layout
    v = FileTokenVerifier(primary, tdir)
    _tok(tdir / "fleet", "fleetfile-token-value-0000000004")  # reserved name
    _tok(tdir / "pike", CLAUDE)  # same value as claude-code (sorted earlier)
    clock.advance()
    assert await _client(v, "fleetfile-token-value-0000000004") is None
    assert await _client(v, CLAUDE) == "claude-code"
    assert "pike" not in v.policies


@pytest.mark.skipif(os.name == "nt", reason="POSIX SIGHUP signal unavailable on Windows")
@pytest.mark.asyncio
async def test_sighup_forces_reload(layout, clock) -> None:
    primary, tdir = layout
    v = FileTokenVerifier(primary, tdir)
    previous = signal.getsignal(signal.SIGHUP)
    try:
        assert install_sighup_reload(v) is True
        _tok(tdir / "pike", PIKE)
        # No clock advance: only SIGHUP can make this visible.
        assert await _client(v, PIKE) is None
        os.kill(os.getpid(), signal.SIGHUP)
        assert await _client(v, PIKE) == "pike"
    finally:
        signal.signal(signal.SIGHUP, previous)


def test_install_policies_replaces_registry_reference() -> None:
    from recallkeeper_mcp import client_policy

    first = client_policy._REGISTRY
    install_policies(dict(first))
    assert client_policy._REGISTRY is not first
    assert client_policy._REGISTRY == first


# ---------------------------------------------------------------- /health


@pytest.fixture
def health_env(layout, tmp_path: Path):
    primary, tdir = layout
    settings = Settings(
        data_dir=tmp_path,
        token_file=primary,
        tokens_dir=tdir,
        host="127.0.0.1",
        port=47992,  # only builds the resource URL; nothing binds it
        max_content_bytes=65536,
        rate_limit_per_minute=1000,
    )
    store = MemoryStore(
        tmp_path / "recallkeeper.db", EmbeddingService(model_name="disabled", enabled=False, _model=None)
    )
    verifier = FileTokenVerifier(primary, tdir)
    mcp = create_mcp_server(settings, store, verifier=verifier)
    with TestClient(mcp.streamable_http_app(), base_url="http://127.0.0.1") as http:
        yield http, primary, tdir, verifier
    store.close()


LIVENESS = {"ok", "version", "embeddings_enabled", "database_present"}


def _bearer(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def test_health_without_and_with_bad_token_is_liveness_only(health_env) -> None:
    http = health_env[0]
    for headers in ({}, _bearer("wrong"), {"Authorization": "Basic abc"}, {"Authorization": "Bearer "}):
        body = http.get("/health", headers=headers).json()
        assert set(body) == LIVENESS
        assert body["ok"] is True and body["version"] == __version__


def test_health_with_valid_token_returns_scoped_stats(health_env) -> None:
    http = health_env[0]
    fleet = http.get("/health", headers=_bearer(FLEET)).json()
    assert LIVENESS - {"embeddings_enabled"} <= set(fleet)
    assert fleet["ok"] is True and fleet["version"] == __version__
    assert "by_kind" in fleet or "total" in fleet or len(fleet) > 2
    scoped = http.get("/health", headers=_bearer(CLAUDE)).json()
    assert scoped["ok"] is True and scoped["version"] == __version__


def test_health_valid_token_respects_stats_denied(clock, health_env) -> None:
    http, _primary, tdir, _v = health_env
    _tok(tdir / "denier", "denier-token-value-000000000005")
    _pol(tdir / "denier.policy.json", {"allowed_bots": ["claude-code"], "tools_denied": ["stats"]})
    clock.advance()
    body = http.get("/health", headers=_bearer("denier-token-value-000000000005")).json()
    assert set(body) == LIVENESS


@pytest.mark.skipif(os.name == "nt", reason="POSIX file mode enforcement disabled on Windows")
def test_health_ok_false_when_primary_unhealthy(clock, health_env) -> None:
    http, primary, _tdir, _v = health_env
    assert http.get("/health").json()["ok"] is True
    primary.chmod(0o640)
    clock.advance()
    body = http.get("/health").json()
    assert set(body) == LIVENESS
    assert body["ok"] is False
    # The fleet token is denied now; a bad token gets the same minimal body.
    assert set(http.get("/health", headers=_bearer(FLEET)).json()) == LIVENESS


# ------------------------------------------------------------ review fix round


@pytest.mark.asyncio
async def test_deeply_nested_extra_policy_denies_only_that_client(layout, clock) -> None:
    primary, tdir = layout
    v = FileTokenVerifier(primary, tdir)
    _tok(tdir / "pike", PIKE)
    clock.advance()
    assert await _client(v, PIKE) == "pike"
    (tdir / "pike.policy.json").write_text("[" * 100000 + "]" * 100000, encoding="utf-8")
    clock.advance()
    assert await _client(v, FLEET) == "fleet"
    assert await _client(v, CLAUDE) == "claude-code"
    assert await _client(v, PIKE) is None
    assert v.healthy is True
    _pol(tdir / "pike.policy.json", {"allowed_bots": ["pike"]})
    clock.advance()
    assert await _client(v, PIKE) == "pike"


@pytest.mark.asyncio
async def test_deeply_nested_primary_sidecar_denies_fleet_only(layout, clock) -> None:
    primary, tdir = layout
    v = FileTokenVerifier(primary, tdir)
    (primary.parent / "token.policy.json").write_text("[" * 100000, encoding="utf-8")
    clock.advance()
    assert await _client(v, FLEET) is None
    assert await _client(v, CLAUDE) == "claude-code"
    assert v.healthy is False


@pytest.mark.asyncio
async def test_unexpected_error_keeps_last_good_state(layout, clock, monkeypatch) -> None:
    primary, tdir = layout
    v = FileTokenVerifier(primary, tdir)
    assert await _client(v, FLEET) == "fleet"

    def boom(_sig):
        raise RuntimeError("unexpected")

    original_build = v._build
    monkeypatch.setattr(v, "_build", boom)
    _tok(tdir / "pike", PIKE)
    clock.advance()
    assert await _client(v, FLEET) == "fleet"
    assert await _client(v, CLAUDE) == "claude-code"
    assert await _client(v, PIKE) is None
    assert v.healthy is False
    assert "claude-code" in v.policies
    # Next tick retries, and recovers once the error is gone. Restore only `_build`: undo() would
    # also revert the clock patch, and the reload throttle is stored in the fake clock's
    # coordinates, so the next refresh would compare a real monotonic time against a small
    # `_next_check` and return early (or never rebuild). That made this test pass or fail
    # depending on how long the host had been up.
    monkeypatch.setattr(v, "_build", original_build)
    clock.advance()
    assert await _client(v, PIKE) == "pike"
    assert v.healthy is True


@pytest.mark.asyncio
async def test_primary_token_rotation(layout, clock) -> None:
    primary, _tdir = layout
    v = FileTokenVerifier(primary, _tdir)
    new = "rotated-token-value-00000000000005"
    _tok(primary, new)
    clock.advance()
    assert await _client(v, FLEET) is None
    assert await _client(v, new) == "fleet"


@pytest.mark.asyncio
async def test_primary_rewritten_empty_then_fixed(layout, clock) -> None:
    primary, tdir = layout
    v = FileTokenVerifier(primary, tdir)
    primary.write_text("", encoding="utf-8")
    clock.advance()
    assert await _client(v, FLEET) is None
    assert await _client(v, CLAUDE) == "claude-code"
    assert v.healthy is False
    _tok(primary, FLEET)
    clock.advance()
    assert await _client(v, FLEET) == "fleet"
    assert v.healthy is True


@pytest.mark.skipif(os.name == "nt", reason="POSIX file mode enforcement disabled on Windows")
@pytest.mark.asyncio
async def test_mode_only_change_with_same_mtime_is_detected(layout, clock) -> None:
    primary, tdir = layout
    v = FileTokenVerifier(primary, tdir)
    before = os.stat(primary)
    primary.chmod(0o644)
    os.utime(primary, ns=(before.st_atime_ns, before.st_mtime_ns))  # mtime unchanged
    assert os.stat(primary).st_mtime_ns == before.st_mtime_ns
    clock.advance()
    assert await _client(v, FLEET) is None
    assert v.healthy is False


@pytest.mark.asyncio
async def test_tokens_dir_deleted_and_recreated(layout, clock) -> None:
    primary, tdir = layout
    v = FileTokenVerifier(primary, tdir)
    assert await _client(v, CLAUDE) == "claude-code"
    (tdir / "claude-code").unlink()
    tdir.rmdir()
    clock.advance()
    assert await _client(v, CLAUDE) is None
    assert await _client(v, FLEET) == "fleet"
    tdir.mkdir()
    tdir.chmod(0o700)
    _tok(tdir / "claude-code", CLAUDE)
    clock.advance()
    assert await _client(v, CLAUDE) == "claude-code"


@pytest.mark.skipif(os.name == "nt", reason="os.mkfifo is unavailable on Windows")
def test_read_token_file_refuses_non_regular(tmp_path: Path) -> None:
    fifo = tmp_path / "pipe"
    os.mkfifo(fifo, 0o600)
    with pytest.raises(ValueError):
        auth.read_token_file(fifo)
    with pytest.raises(ValueError):
        auth.read_token_file(tmp_path)


@pytest.mark.asyncio
async def test_sighup_ordering_flag_consumed_before_reload(layout, clock, monkeypatch) -> None:
    """A SIGHUP that arrives while a reload runs must trigger another reload."""
    primary, tdir = layout
    v = FileTokenVerifier(primary, tdir)
    orig = v._load

    def load_with_late_signal(previous=None):
        v.request_reload()  # SIGHUP lands during the reload
        return orig(previous)

    monkeypatch.setattr(v, "_load", load_with_late_signal)
    v.request_reload()
    assert v.refresh() is True
    assert v._force is True  # not lost
    monkeypatch.setattr(v, "_load", orig)
    _tok(tdir / "pike", PIKE)
    assert await _client(v, PIKE) == "pike"
