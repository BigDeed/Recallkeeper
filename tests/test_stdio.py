"""The stdio transport: a client starts the server as a child process, the normal MCP setup.

No port is opened and no token is read. The session acts as the primary client unless
RECALLKEEPER_CLIENT names a restricted one, and a restricted name without a usable policy is
refused instead of falling back to full access.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

from recallkeeper_mcp import policy_enforcement
from recallkeeper_mcp.client_policy import FLEET_DEFAULT, install_policies
from recallkeeper_mcp.config import Settings
from recallkeeper_mcp.scheduler import Scheduler
from recallkeeper_mcp.server import stdio_policies
from recallkeeper_mcp.store import MemoryStore

# The command `recallkeeper init` prints for a client (setup_wizard._local_command).
SERVER = [sys.executable, "-m", "recallkeeper_mcp.entry", "serve", "--stdio"]


def _env(tmp_path: Path, **extra: str) -> dict[str, str]:
    env = {
        "PATH": os.environ["PATH"],
        "HOME": str(tmp_path / "home"),
        "USERPROFILE": str(tmp_path / "home"),
        "PYTHONUTF8": "1",
        "HF_HUB_OFFLINE": "1",
        "RECALLKEEPER_DATA_DIR": str(tmp_path / "fresh"),
        "RECALLKEEPER_PROFILE": os.environ["RECALLKEEPER_PROFILE"],
        "RECALLKEEPER_BACKGROUND_JOBS": "0",
        # Every tool, so these tests can call stats; the core default has its own test below.
        "RECALLKEEPER_TOOLSETS": "all",
    }
    for key in ("SystemRoot", "WINDIR", "COMSPEC", "PATHEXT", "TEMP", "TMP"):
        if key in os.environ:
            env[key] = os.environ[key]
    env.update(extra)
    return env


async def _session(env: dict[str, str], calls: list[tuple[str, dict]]) -> tuple[str, list[tuple[bool, str]]]:
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    params = StdioServerParameters(command=SERVER[0], args=SERVER[1:], env=env)
    out: list[tuple[bool, str]] = []
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            init = await session.initialize()
            tools = await session.list_tools()
            assert len(tools.tools) >= 25
            for name, args in calls:
                res = await session.call_tool(name, args)
                out.append((bool(res.isError), res.content[0].text if res.content else ""))
    return init.instructions or "", out


async def test_a_client_can_start_the_server_and_use_it_with_no_setup(tmp_path: Path) -> None:
    data = tmp_path / "fresh"
    assert not data.exists()
    instructions, results = await _session(
        _env(tmp_path),
        [
            ("remember", {"content": "The shed key is in the blue drawer", "kind": "fact", "source_bot": "juno"}),
            ("recall", {"query": "shed key"}),
            ("stats", {}),
        ],
    )
    assert "Recallkeeper" in instructions
    assert [err for err, _ in results] == [False, False, False]
    assert "blue drawer" in results[1][1]
    # The data directory and database were created on first use; no token was needed or made.
    assert (data / "recallkeeper.db").exists()
    assert not (data / "token").exists()


async def test_the_database_file_is_current_when_the_client_ends_the_session(tmp_path: Path) -> None:
    """A client ends a stdio server soon after closing the pipe, often before a slow orderly
    stop finishes. The main database file must hold the session's rows on its own."""
    import shutil
    import sqlite3

    await _session(
        _env(tmp_path),
        [("remember", {"content": "The spare fuse is in the hall cupboard", "kind": "fact", "source_bot": "juno"})],
    )
    alone = tmp_path / "db-only"
    alone.mkdir()
    shutil.copyfile(tmp_path / "fresh" / "recallkeeper.db", alone / "copy.db")  # no -wal beside it
    con = sqlite3.connect(alone / "copy.db")
    try:
        assert con.execute("SELECT COUNT(*) FROM memories").fetchone()[0] == 1
    finally:
        con.close()


async def test_two_sessions_share_one_memory(tmp_path: Path) -> None:
    env = _env(tmp_path)
    await _session(env, [("remember", {"content": "Bins go out on Thursday", "kind": "fact", "source_bot": "juno"})])
    _, results = await _session(env, [("recall", {"query": "bins"})])
    assert "Thursday" in results[0][1]


async def test_a_named_client_is_held_to_its_policy(tmp_path: Path) -> None:
    tokens = tmp_path / "fresh" / "tokens"
    tokens.mkdir(parents=True)
    (tokens / "reader.policy.json").write_text(
        json.dumps({"allowed_bots": ["juno"], "write": False}), encoding="utf-8"
    )
    _, results = await _session(
        _env(tmp_path, RECALLKEEPER_CLIENT="reader"),
        [
            ("remember", {"content": "Should not be stored", "kind": "fact", "source_bot": "juno"}),
            ("recall", {"query": "stored"}),
        ],
    )
    assert results[0][0] is True and "read-only" in results[0][1]
    assert results[1][0] is False and "Should not be stored" not in results[1][1]
    _, read_results = await _session(
        _env(tmp_path, RECALLKEEPER_CLIENT="reader"),
        [("bubble", {"project": "garden", "topic": "seedlings"})],
    )
    assert read_results[0][0] is False
    assert "version" in read_results[0][1]


async def test_the_default_offers_only_the_core_tools(tmp_path: Path) -> None:
    """With no RECALLKEEPER_TOOLSETS a client sees the six core tools and instructions that
    point only to them."""
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    from recallkeeper_mcp.toolsets import CORE_TOOLS

    env = {k: v for k, v in _env(tmp_path).items() if k != "RECALLKEEPER_TOOLSETS"}
    params = StdioServerParameters(command=SERVER[0], args=SERVER[1:], env=env)
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            init = await session.initialize()
            tools = (await session.list_tools()).tools
            denied = await session.call_tool("stats", {})
    assert {t.name for t in tools} == CORE_TOOLS
    assert all(t.annotations is not None for t in tools)
    text = init.instructions or ""
    for absent in ("review_cards", "receipts", "feedback", "timeline", "bubble"):
        assert absent not in text, absent
    assert "bubble" not in {t.name for t in tools}
    assert denied.isError


async def test_stdio_bubble_resumes_a_named_project(tmp_path: Path) -> None:
    env = _env(tmp_path)
    instructions, results = await _session(
        env,
        [
            (
                "remember",
                {
                    "content": "Water the tomato seedlings twice a week",
                    "kind": "fact",
                    "source_bot": "pike",
                    "project": "garden",
                },
            ),
            ("bubble", {"project": "garden", "topic": "tomato seedlings"}),
        ],
    )
    assert "Start each chat with brief, except bubble for named projects" in instructions
    assert "Pass project to ask, recall and remember" in instructions
    assert [err for err, _ in results] == [False, False]
    payload = json.loads(results[1][1])
    assert payload["version"] == 1
    assert set(payload) == {"version", "status", "core", "details", "follow_up", "mode", "cursor"}
    assert payload["mode"] == "full" and len(payload["cursor"]) == 16
    assert payload["status"] in {"ok", "partial"}
    assert "seedling" in results[1][1].lower()

    tokens = tmp_path / "fresh" / "tokens"
    tokens.mkdir(parents=True, exist_ok=True)
    (tokens / "gardener.policy.json").write_text(
        json.dumps({"allowed_bots": ["pike"], "write": True, "projects": ["garden"]}),
        encoding="utf-8",
    )
    (tokens / "nobrief.policy.json").write_text(
        json.dumps({"allowed_bots": ["juno"], "tools_denied": ["brief"]}),
        encoding="utf-8",
    )
    _, denied = await _session(
        _env(tmp_path, RECALLKEEPER_CLIENT="gardener"),
        [
            ("bubble", {"project": "lab", "topic": "tomato seedlings"}),
            ("bubble", {"project": "garden", "topic": "tomato seedlings"}),
        ],
    )
    assert denied[0][0] is True and "may not use project" in denied[0][1]
    assert denied[1][0] is False and "seedling" in denied[1][1].lower()
    _, brief_denied = await _session(
        _env(tmp_path, RECALLKEEPER_CLIENT="nobrief"),
        [("bubble", {"project": "garden", "topic": "tomato seedlings"})],
    )
    assert brief_denied[0][0] is True and "may not call" in brief_denied[0][1]


def test_an_unknown_toolset_is_refused_in_one_sentence(tmp_path: Path) -> None:
    proc = subprocess.run(
        SERVER, env=_env(tmp_path, RECALLKEEPER_TOOLSETS="core,everything"),
        input="", capture_output=True, text=True, timeout=60,
    )
    assert proc.returncode == 2
    assert proc.stdout == ""
    assert "everything" in proc.stderr and "Traceback" not in proc.stderr


def test_an_unknown_client_name_is_refused_not_given_full_access(tmp_path: Path) -> None:
    proc = subprocess.run(
        SERVER, env=_env(tmp_path, RECALLKEEPER_CLIENT="stranger"),
        input="", capture_output=True, text=True, timeout=60,
    )
    assert proc.returncode == 2
    assert proc.stdout == ""  # stdout is the protocol channel; errors go to stderr
    assert "stranger" in proc.stderr and "Traceback" not in proc.stderr


def _settings(data: Path) -> Settings:
    return Settings(
        data_dir=data, token_file=data / "token", tokens_dir=data / "tokens",
        host="127.0.0.1", port=47998, max_content_bytes=65536, rate_limit_per_minute=1000,
    )


def test_stdio_default_is_the_primary_policy_including_its_policy_file(tmp_path: Path) -> None:
    data = tmp_path / "fresh"
    data.mkdir()
    client, policies = stdio_policies(_settings(data), "")
    assert client == "fleet" and policies == {"fleet": FLEET_DEFAULT}

    (data / "token.policy.json").write_text(json.dumps({"tools_denied": ["undo"]}), encoding="utf-8")
    client, policies = stdio_policies(_settings(data), "")
    assert client == "fleet"
    assert policies["fleet"].tools_denied == frozenset({"undo"})


def test_stdio_registered_bot_name_gets_that_bots_default_policy(tmp_path: Path) -> None:
    data = tmp_path / "fresh"
    data.mkdir()
    client, policies = stdio_policies(_settings(data), "claude-code")
    assert client == "claude-code"
    policy = policies["claude-code"]
    assert policy.allowed_bots == frozenset({"claude-code"})
    assert policy.owner_words is False and policy.sensitivity_read == frozenset()
    with pytest.raises(ValueError):
        stdio_policies(_settings(data), "stranger")


def test_a_call_without_a_token_needs_a_bound_local_client() -> None:
    install_policies({"fleet": FLEET_DEFAULT})
    assert policy_enforcement._local_client_id is None
    with pytest.raises(PermissionError):
        policy_enforcement.get_current_policy()
    policy_enforcement.set_local_client("fleet")
    try:
        assert policy_enforcement.get_current_policy() is FLEET_DEFAULT
    finally:
        policy_enforcement.set_local_client(None)
    with pytest.raises(PermissionError):
        policy_enforcement.get_current_policy()


def test_backup_job_writes_at_most_one_copy_per_day(store: MemoryStore, tmp_path: Path) -> None:
    """Every stdio session is a new process, so "ran today" cannot live in memory alone."""
    store.remember("Something worth keeping", "fact", "juno")
    first = Scheduler(store=store, data_dir=tmp_path)._run_backup()
    second = Scheduler(store=store, data_dir=tmp_path)._run_backup()
    assert first == second
    today = datetime.now(timezone.utc).strftime("%Y%m%d")
    assert len(list((tmp_path / "backups").glob(f"recallkeeper-{today}T*.db"))) == 1
