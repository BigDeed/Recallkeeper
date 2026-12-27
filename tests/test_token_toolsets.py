"""Per-token toolsets: narrow offered tools, instructions, and calls per client policy."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import httpx
import pytest

from recallkeeper_mcp.auth import FileTokenVerifier
from recallkeeper_mcp.client_policy import (
    FLEET_DEFAULT,
    KNOWN_TOOLS,
    ClientPolicy,
    install_policies,
    load_policy_json,
    policy_for_token_file,
)
from recallkeeper_mcp.config import Settings
from recallkeeper_mcp.policy_enforcement import policy_test_override
from recallkeeper_mcp.scopes import WriteScope
from recallkeeper_mcp.server import build_http_app, create_mcp_server, server_instructions
from recallkeeper_mcp.store import MemoryStore
from recallkeeper_mcp.token_admin import TokenError, issue_token
from recallkeeper_mcp.toolsets import CORE_TOOLS, TOOLSETS

WORKER_TOOLS = CORE_TOOLS | TOOLSETS["bubbles"]


def _settings(tmp_data: Path, toolsets: str = "all") -> Settings:
    return Settings(
        data_dir=tmp_data,
        token_file=tmp_data / "token",
        host="127.0.0.1",
        port=47992,
        max_content_bytes=65536,
        rate_limit_per_minute=1000,
        toolsets=toolsets,
    )


def _write_policy(path: Path, data: dict) -> Path:
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_parse_policy_toolsets(tmp_path: Path) -> None:
    p = load_policy_json(
        _write_policy(tmp_path / "a.policy.json", {
            "allowed_bots": ["pike"], "toolsets": ["core", "bubbles"],
        }),
        "a",
    )
    assert p.toolsets == frozenset({"core", "bubbles"})
    assert p.allowed_tools == WORKER_TOOLS

    p_bub = load_policy_json(
        _write_policy(tmp_path / "b.policy.json", {
            "allowed_bots": ["pike"], "toolsets": ["bubbles"],
        }),
        "b",
    )
    assert p_bub.toolsets == frozenset({"core", "bubbles"})
    assert p_bub.allowed_tools == WORKER_TOOLS

    p_all = load_policy_json(
        _write_policy(tmp_path / "c.policy.json", {
            "allowed_bots": ["pike"], "toolsets": ["all"],
        }),
        "c",
    )
    assert p_all.toolsets == frozenset(TOOLSETS)
    assert p_all.allowed_tools == KNOWN_TOOLS

    for idx, bad in enumerate(([], [""], ["core", " "], ["nope"], "core")):
        with pytest.raises(ValueError):
            load_policy_json(
                _write_policy(tmp_path / f"bad{idx}.policy.json", {
                    "allowed_bots": ["pike"], "toolsets": bad,
                }),
                f"bad{idx}",
            )


def test_registered_bot_sidecar_keeps_toolsets(tmp_path: Path) -> None:
    primary = tmp_path / "token"
    tokens = tmp_path / "tokens"
    tokens.mkdir(mode=0o700)
    primary.write_text("primary-secret-token-000000000000\n", encoding="utf-8")
    (tokens / "pike").write_text("pike-secret-token-00000000000000\n", encoding="utf-8")
    _write_policy(tokens / "pike.policy.json", {
        "allowed_bots": ["pike"],
        "owner_words": False,
        "sensitivity_read": [],
        "write": True,
        "tools_denied": [],
        "toolsets": ["bubbles"],
    })
    pol = policy_for_token_file(tokens / "pike", primary, tokens)
    assert pol.toolsets == frozenset({"core", "bubbles"})
    assert pol.allowed_tools == WORKER_TOOLS


def test_issue_token_toolsets_and_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    tokens = tmp_path / "tokens"
    out = issue_token("worker-1", tokens_dir=tokens, bots=["pike"], toolsets=["bubbles"])
    data = json.loads(out["policy_file"].read_text(encoding="utf-8"))
    assert data["toolsets"] == ["core", "bubbles"]
    assert load_policy_json(out["policy_file"], "worker-1").allowed_tools == WORKER_TOOLS

    with pytest.raises(TokenError, match="Unknown toolset"):
        issue_token("bad-1", tokens_dir=tokens, bots=["pike"], toolsets=["unknown"])
    with pytest.raises(TokenError, match="--toolset needs"):
        issue_token("bad-2", tokens_dir=tokens, bots=["pike"], toolsets=[])
    with pytest.raises(TokenError, match="--toolset needs"):
        issue_token("bad-3", tokens_dir=tokens, bots=["pike"], toolsets=[" "])
    assert not (tokens / "bad-1").exists()

    from recallkeeper_mcp import cli

    monkeypatch.setenv("RECALLKEEPER_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(sys, "argv", [
        "recallkeeper", "token-issue", "worker-2", "--bot", "pike", "--toolset", "bubbles",
    ])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 0
    cli_data = json.loads((tokens / "worker-2.policy.json").read_text(encoding="utf-8"))
    assert cli_data["toolsets"] == ["core", "bubbles"]


async def test_policy_filters_tools_instructions_and_calls(store: MemoryStore, tmp_data: Path) -> None:
    worker = ClientPolicy(
        client_id="worker",
        allowed_bots=frozenset({"pike"}),
        owner_words=False,
        sensitivity_read=frozenset(),
        write=True,
        tools_denied=frozenset(),
        toolsets=frozenset({"core", "bubbles"}),
    )
    install_policies({"fleet": FLEET_DEFAULT, "worker": worker})
    mcp = create_mcp_server(_settings(tmp_data, "all"), store, stdio=True)

    # Seed an owner rule and a conflict in project 'mill' so bubble/brief keep core rules
    # for core,bubbles workers while omitting review_cards pointers.
    scope = WriteScope("project", "mill")
    store.remember_detailed(
        "Always check the pressure gauge before opening mill",
        "rule", "robin", provenance="owner_words", source_ref="chat:mill-1", write_scope=scope,
    )
    store.remember_detailed(
        "valve pressure for mill is $40 per unit",
        "fact", "juno", subject="valve pressure", tags=["next-step"], write_scope=scope,
    )
    store.remember_detailed(
        "valve pressure for mill is $80 per unit",
        "fact", "otto", subject="valve pressure", tags=["next-step"], write_scope=scope,
    )

    with policy_test_override(FLEET_DEFAULT):
        fleet_tools = {t.name: t for t in await mcp.list_tools()}
        fleet_opts = mcp._mcp_server.create_initialization_options()
        fleet_brief_res = await mcp.call_tool("brief", {})
    assert set(fleet_tools) == KNOWN_TOOLS
    assert fleet_opts.instructions == server_instructions(tools=KNOWN_TOOLS)
    fleet_brief = fleet_brief_res[1] if isinstance(fleet_brief_res, tuple) else fleet_brief_res
    assert fleet_brief["open"] is not None

    with policy_test_override(worker):
        worker_tools = {t.name: t for t in await mcp.list_tools()}
        worker_opts = mcp._mcp_server.create_initialization_options()
        worker_brief_res = await mcp.call_tool("brief", {})
        worker_bubble_res = await mcp.call_tool("bubble", {"project": "mill", "topic": "valve pressure"})
        with pytest.raises(Exception, match="may not call tool 'stats'"):
            await mcp.call_tool("stats", {})
        with pytest.raises(Exception, match="may not call tool 'review_cards'"):
            await mcp.call_tool("review_cards", {})

    assert set(worker_tools) == WORKER_TOOLS
    schema_bytes = sum(len(json.dumps(t.model_dump(exclude_none=True))) for t in worker_tools.values())
    assert schema_bytes < 11500, schema_bytes
    assert worker_opts.instructions == server_instructions(tools=WORKER_TOOLS)
    assert "bubble" in (worker_opts.instructions or "")
    for absent in ("review_cards", "receipts", "timeline"):
        assert absent not in (worker_opts.instructions or "")

    worker_brief = worker_brief_res[1] if isinstance(worker_brief_res, tuple) else worker_brief_res
    assert worker_brief["open"] is None
    assert "review_cards" not in worker_brief["text"]

    worker_bubble = worker_bubble_res[1] if isinstance(worker_bubble_res, tuple) else worker_bubble_res
    assert worker_bubble["status"] == "ok"
    assert any("pressure gauge" in item["text"] for item in worker_bubble["core"])
    assert worker_bubble["follow_up"] is not None
    assert "review_cards" not in worker_bubble["follow_up"]
    assert "ask" in worker_bubble["follow_up"]


async def test_token_toolsets_cannot_escalate_past_core_server(store: MemoryStore, tmp_data: Path) -> None:
    greedy = ClientPolicy(
        client_id="greedy",
        allowed_bots=frozenset({"pike"}),
        owner_words=False,
        sensitivity_read=frozenset(),
        write=True,
        tools_denied=frozenset(),
        toolsets=frozenset(TOOLSETS),
    )
    install_policies({"fleet": FLEET_DEFAULT, "greedy": greedy})
    mcp = create_mcp_server(_settings(tmp_data, "core"), store, stdio=True)
    with policy_test_override(greedy):
        names = {t.name for t in await mcp.list_tools()}
        assert names == CORE_TOOLS
        with pytest.raises(Exception):
            await mcp.call_tool("bubble", {"project": "x", "topic": "y"})


async def test_http_mcp_filters_initialize_and_tools_list_per_bearer_token(
    store: MemoryStore, tmp_data: Path
) -> None:
    primary = tmp_data / "token"
    tokens_dir = tmp_data / "tokens"
    tokens_dir.mkdir(mode=0o700)
    fleet_tok = "fleet-http-token-value-00000000000"
    worker_tok = "worker-http-token-value-0000000001"
    primary.write_text(fleet_tok + "\n", encoding="utf-8")
    primary.chmod(0o600)
    (tokens_dir / "worker").write_text(worker_tok + "\n", encoding="utf-8")
    (tokens_dir / "worker").chmod(0o600)
    _write_policy(tokens_dir / "worker.policy.json", {
        "allowed_bots": ["pike"],
        "owner_words": False,
        "sensitivity_read": [],
        "write": True,
        "tools_denied": [],
        "toolsets": ["core", "bubbles"],
    })
    verifier = FileTokenVerifier(primary, tokens_dir)
    settings = _settings(tmp_data, "all")
    mcp = create_mcp_server(settings, store, verifier=verifier)
    app = build_http_app(mcp, settings, store)

    async def rpc(client: httpx.AsyncClient, token: str, payload: dict) -> dict:
        resp = await client.post(
            "/mcp",
            headers={
                "Authorization": f"Bearer {token}",
                "Accept": "application/json, text/event-stream",
                "Content-Type": "application/json",
            },
            json=payload,
        )
        assert resp.status_code == 200, resp.text
        return resp.json()

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
            init_req = {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-03-26",
                    "capabilities": {},
                    "clientInfo": {"name": "test", "version": "1.0"},
                },
            }
            list_req = {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}

            fleet_init = await rpc(client, fleet_tok, init_req)
            fleet_list = await rpc(client, fleet_tok, list_req)
            worker_init = await rpc(client, worker_tok, init_req)
            worker_list = await rpc(client, worker_tok, list_req)

    assert fleet_init["result"]["instructions"] == server_instructions(tools=KNOWN_TOOLS)
    assert {t["name"] for t in fleet_list["result"]["tools"]} == KNOWN_TOOLS

    assert worker_init["result"]["instructions"] == server_instructions(tools=WORKER_TOOLS)
    assert {t["name"] for t in worker_list["result"]["tools"]} == WORKER_TOOLS
    worker_bytes = sum(len(json.dumps(t)) for t in worker_list["result"]["tools"])
    fleet_bytes = sum(len(json.dumps(t)) for t in fleet_list["result"]["tools"])
    assert worker_bytes < fleet_bytes * 0.5, (worker_bytes, fleet_bytes)
