"""Tests for scripts/issue-token.sh and scripts/revoke-token.sh. Temp dirs only."""
from __future__ import annotations

import asyncio
import json
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="POSIX bash script test")

from recallkeeper_mcp.auth import FileTokenVerifier

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
ISSUE = SCRIPTS / "issue-token.sh"
REVOKE = SCRIPTS / "revoke-token.sh"


@pytest.fixture
def env(tmp_path):
    data = tmp_path / "data"
    data.mkdir(exist_ok=True)
    stub_dir = tmp_path / "stubbin"
    stub_dir.mkdir()
    log = tmp_path / "systemctl.log"
    stub = stub_dir / "systemctl"
    stub.write_text(f'#!/bin/bash\necho "$@" >> "{log}"\nexit "${{STUB_RC:-0}}"\n')
    stub.chmod(0o755)
    primary = data / "token"
    primary.write_text("primary-token-value-000000000000\n")
    primary.chmod(0o600)
    e = {
        "PATH": f"{stub_dir}:{os.environ['PATH']}",
        "HOME": str(tmp_path / "home"),
        "LC_ALL": "C",
        "RECALLKEEPER_DATA_DIR": str(data),
        "RECALLKEEPER_TOKENS_DIR": str(data / "tokens"),
        # The registered bots (juno, ...) come from the suite's fixture profile.
        "RECALLKEEPER_PROFILE": os.environ["RECALLKEEPER_PROFILE"],
    }
    return {"env": e, "tokens": data / "tokens", "primary": primary, "log": log}


def run(script, env, *args, extra=None):
    e = dict(env["env"])
    e.update(extra or {})
    return subprocess.run(
        ["bash", str(script), *args], env=e, capture_output=True, text=True, timeout=60
    )


def mode(p: Path) -> int:
    return stat.S_IMODE(p.stat().st_mode)


def policy_of(env, name):
    return json.loads((env["tokens"] / f"{name}.policy.json").read_text())


def issue_ok(env, *args):
    r = run(ISSUE, env, *args)
    assert r.returncode == 0, r.stderr
    return r


def test_issue_modes_and_output(env):
    r = issue_ok(env, "juno")
    tok = env["tokens"] / "juno"
    assert mode(env["tokens"]) == 0o700
    assert mode(tok) == 0o600
    assert mode(env["tokens"] / "juno.policy.json") == 0o600
    assert str(tok) in r.stdout
    assert "/mcp" in r.stdout and "Authorization: Bearer" in r.stdout
    assert not [p for p in env["tokens"].iterdir() if p.name.startswith(".")]


def test_token_value_never_printed(env):
    r = issue_ok(env, "juno")
    value = (env["tokens"] / "juno").read_text().strip()
    assert len(value) >= 32
    assert value not in r.stdout and value not in r.stderr
    r2 = run(REVOKE, env, "juno")
    assert r2.returncode == 0
    assert value not in r2.stdout and value not in r2.stderr


def test_default_policy_for_registered_bot(env):
    issue_ok(env, "juno")
    assert policy_of(env, "juno") == {
        "allowed_bots": ["juno"],
        "owner_words": False,
        "sensitivity_read": [],
        "write": True,
        "tools_denied": [],
    }


def test_policy_options(env):
    issue_ok(
        env, "guest", "--bot", "juno", "--bot", "outlook", "--read-only",
        "--sensitivity-read", "medical", "--sensitivity-read", "id", "--owner-words",
    )
    p = policy_of(env, "guest")
    assert p["allowed_bots"] == ["juno", "outlook"]
    assert p["write"] is False
    assert p["owner_words"] is True
    assert p["sensitivity_read"] == ["medical", "id"]


def test_unregistered_name_needs_bot(env):
    r = run(ISSUE, env, "someagent")
    assert r.returncode != 0
    assert not env["tokens"].joinpath("someagent").exists()
    issue_ok(env, "someagent", "--bot", "juno")
    assert policy_of(env, "someagent")["allowed_bots"] == ["juno"]


@pytest.mark.parametrize(
    "name", ["fleet", "token", "Upper", "-lead", "has_underscore", "a" * 41, "x.policy.json", "a.b", ""]
)
def test_bad_names_rejected(env, name):
    r = run(ISSUE, env, name, "--bot", "juno")
    assert r.returncode != 0
    assert not env["tokens"].exists() or not [
        p for p in env["tokens"].iterdir()
    ]


def test_max_length_name_ok(env):
    issue_ok(env, "a" * 40, "--bot", "juno")


def test_existing_rejected_token_or_policy(env):
    issue_ok(env, "juno")
    r = run(ISSUE, env, "juno")
    assert r.returncode != 0 and "Refusing" in r.stderr
    (env["tokens"] / "solo.policy.json").write_text("{}")
    r = run(ISSUE, env, "solo", "--bot", "juno")
    assert r.returncode != 0 and "Refusing" in r.stderr
    assert not (env["tokens"] / "solo").exists()


def test_invalid_sensitivity_value(env):
    r = run(ISSUE, env, "juno", "--sensitivity-read", "secret")
    assert r.returncode != 0
    assert not (env["tokens"] / "juno").exists()
    assert not (env["tokens"] / "juno.policy.json").exists()


def test_unknown_bot_writes_nothing(env):
    r = run(ISSUE, env, "juno", "--bot", "no-such-bot")
    assert r.returncode != 0
    # Nothing written at all: an invalid request does not even create the tokens directory.
    assert not env["tokens"].exists() or sorted(p.name for p in env["tokens"].iterdir()) == []


def test_issued_token_visible_to_verifier_and_temp_files_not(env):
    issue_ok(env, "juno")
    value = (env["tokens"] / "juno").read_text().strip()
    # Leftover temp files (as during an interrupted run) must be ignored by the server.
    tmp = env["tokens"] / ".other.tmp.123"
    tmp.write_text("leaked-temp-token-0000000000000000\n")
    tmp.chmod(0o600)
    v = FileTokenVerifier(env["primary"], env["tokens"])
    assert set(v.policies) == {"fleet", "juno"}
    assert asyncio.run(v.verify_token(value)) is not None
    assert asyncio.run(v.verify_token("leaked-temp-token-0000000000000000")) is None


def test_revoke_moves_and_verifier_ignores(env):
    issue_ok(env, "juno")
    value = (env["tokens"] / "juno").read_text().strip()
    r = run(REVOKE, env, "juno")
    assert r.returncode == 0, r.stderr
    assert not (env["tokens"] / "juno").exists()
    assert not (env["tokens"] / "juno.policy.json").exists()
    revoked = env["tokens"] / ".revoked"
    dirs = list(revoked.iterdir())
    assert len(dirs) == 1 and dirs[0].name.startswith("juno-")
    assert mode(revoked) == 0o700 and mode(dirs[0]) == 0o700
    assert (dirs[0] / "juno").read_text().strip() == value
    assert (dirs[0] / "juno.policy.json").exists()
    assert mode(dirs[0] / "juno") == 0o600
    v = FileTokenVerifier(env["primary"], env["tokens"])
    assert set(v.policies) == {"fleet"}
    assert asyncio.run(v.verify_token(value)) is None
    # Can be re-issued afterwards.
    issue_ok(env, "juno")


@pytest.mark.parametrize("name", ["fleet", "token", "Bad Name"])
def test_revoke_refuses_reserved(env, name):
    issue_ok(env, "juno")
    r = run(REVOKE, env, name)
    assert r.returncode != 0
    assert (env["tokens"] / "juno").exists()


def test_revoke_missing(env):
    issue_ok(env, "juno")
    r = run(REVOKE, env, "outlook")
    assert r.returncode != 0


def test_systemctl_reload_called(env):
    issue_ok(env, "juno")
    run(REVOKE, env, "juno")
    lines = env["log"].read_text().splitlines()
    assert lines == ["--user reload recallkeeper-mcp.service"] * 2


def test_systemctl_failure_tolerated(env):
    r = run(ISSUE, env, "juno", extra={"STUB_RC": "1"})
    assert r.returncode == 0
    assert (env["tokens"] / "juno").exists()
    r = run(REVOKE, env, "juno", extra={"STUB_RC": "1"})
    assert r.returncode == 0
    assert env["log"].exists()
