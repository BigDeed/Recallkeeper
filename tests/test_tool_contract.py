"""Older MCP clients cache each tool's output schema and reject responses that do not match.

These tests pin the original (v0.1.0) output shapes of the original seven tools so an upgrade
never breaks a client that has not refreshed its tool list.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from recallkeeper_mcp.client_policy import FLEET_DEFAULT
from recallkeeper_mcp.config import Settings
from recallkeeper_mcp.policy_enforcement import policy_test_override
from recallkeeper_mcp.server import create_mcp_server
from recallkeeper_mcp.store import MemoryStore


@pytest.fixture
def mcp(store: MemoryStore, tmp_data: Path):
    settings = Settings(
        data_dir=tmp_data,
        token_file=tmp_data / "token",
        host="127.0.0.1",
        port=47998,
        max_content_bytes=65536,
        rate_limit_per_minute=1000,
    )
    return create_mcp_server(settings, store)


async def _tools(mcp) -> dict:
    return {t.name: t for t in await mcp.list_tools()}


async def _call(mcp, name: str, args: dict) -> dict:
    with policy_test_override(FLEET_DEFAULT):
        res = await mcp.call_tool(name, args)
    if isinstance(res, tuple):
        return res[1]
    return res


@pytest.mark.parametrize("name", ["remember", "supersede"])
async def test_write_tools_keep_string_map_schema(mcp, name: str) -> None:
    schema = (await _tools(mcp))[name].outputSchema
    assert schema["additionalProperties"] == {"type": "string"}


async def test_list_tools_keep_list_map_schema(mcp) -> None:
    tools = await _tools(mcp)
    for name in ("recall", "decisions", "history"):
        extra = tools[name].outputSchema["additionalProperties"]
        assert extra["type"] == "array", name
    assert tools["forget"].outputSchema["additionalProperties"] == {"type": "boolean"}


async def test_remember_response_is_all_strings(mcp) -> None:
    out = await _call(
        mcp, "remember", {"content": "Contract test", "kind": "rule", "source_bot": "juno"}
    )
    assert all(isinstance(v, str) for v in out.values())
    assert out["id"]
    assert out["kind"] == "note" and out["downgraded_from"] == "rule"
    assert "owner_words" in out["warnings"]
    assert out["duplicate"] == "false"


async def test_supersede_response_is_all_strings(mcp) -> None:
    first = await _call(
        mcp, "remember", {"content": "v1 of a fact", "kind": "fact", "source_bot": "juno"}
    )
    out = await _call(
        mcp,
        "supersede",
        {"old_id": first["id"], "new_content": "v2 of a fact", "source_bot": "juno"},
    )
    assert all(isinstance(v, str) for v in out.values())
    assert out["id"] != first["id"]


async def test_read_tool_responses_only_contain_lists(mcp) -> None:
    await _call(mcp, "remember", {"content": "Tessa likes tea", "kind": "fact", "source_bot": "juno"})
    for name, args in (("recall", {"query": "tea"}), ("decisions", {})):
        out = await _call(mcp, name, args)
        assert all(isinstance(v, list) for v in out.values()), name
