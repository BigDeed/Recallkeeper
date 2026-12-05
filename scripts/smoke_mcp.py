#!/usr/bin/env python3
"""End-to-end smoke test: HTTP MCP client against a running recallkeeper-mcp server.

Usage: scripts/smoke_mcp.py BASE_URL TOKEN_FILE, or set RECALLKEEPER_SMOKE_URL and
RECALLKEEPER_SMOKE_TOKEN_FILE. There are no defaults, so this never touches the live
service by accident. It calls decisions and stats, so start the server with
RECALLKEEPER_TOOLSETS=all.
"""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

import httpx
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client


async def run_smoke(base_url: str, token: str) -> None:
    headers = {"Authorization": f"Bearer {token}"}
    async with httpx.AsyncClient(headers=headers, timeout=60.0) as http:
        health = await http.get(f"{base_url}/health")
        print("GET /health", health.status_code, health.json())

        mcp_url = f"{base_url}/mcp"
        async with streamable_http_client(mcp_url, http_client=http) as (read, write, _):
            async with ClientSession(read, write) as session:
                await session.initialize()
                tools = await session.list_tools()
                print("tools:", [t.name for t in tools.tools])

                r1 = await session.call_tool(
                    "remember",
                    {
                        "content": "Smoke test: prefer tea over coffee",
                        "kind": "preference",
                        "source_bot": "claude-code",
                        "tags": ["smoke"],
                    },
                )
                print("remember:", r1.structuredContent or r1.content)

                rid = (r1.structuredContent or {})["id"]
                r2 = await session.call_tool(
                    "recall",
                    {"query": "beverage preference tea coffee", "limit": 3},
                )
                print("recall:", r2.structuredContent or r2.content)

                r3 = await session.call_tool(
                    "supersede",
                    {
                        "old_id": rid,
                        "new_content": "Smoke test: prefer coffee over tea",
                        "source_bot": "claude-code",
                    },
                )
                print("supersede:", r3.structuredContent or r3.content)

                r4 = await session.call_tool("decisions", {"limit": 5})
                print("decisions:", r4.structuredContent or r4.content)

                r5 = await session.call_tool(
                    "forget",
                    {"id": (r3.structuredContent or {})["id"], "reason": "smoke cleanup", "source_bot": "claude-code"},
                )
                print("forget:", r5.structuredContent or r5.content)

                r6 = await session.call_tool("stats", {})
                print("stats:", r6.structuredContent or r6.content)


def main() -> int:
    usage = (
        "Usage: smoke_mcp.py BASE_URL TOKEN_FILE\n"
        "   or: RECALLKEEPER_SMOKE_URL=... RECALLKEEPER_SMOKE_TOKEN_FILE=... smoke_mcp.py\n"
        "\n"
        "BASE_URL is the server root without /mcp, for example http://127.0.0.1:47841.\n"
        "TOKEN_FILE is a mode 600 token file for a registered client.\n"
        "There are no defaults: this script never guesses the live port or the live token."
    )
    args = sys.argv[1:]
    if len(args) > 2:
        print(usage, file=sys.stderr)
        return 2
    base = args[0] if len(args) > 0 else os.environ.get("RECALLKEEPER_SMOKE_URL", "")
    raw_token = args[1] if len(args) > 1 else os.environ.get("RECALLKEEPER_SMOKE_TOKEN_FILE", "")
    if not base or not raw_token:
        print(usage, file=sys.stderr)
        return 2
    token_path = Path(raw_token)
    if not token_path.is_file():
        print(f"Token file not found: {token_path}\n\n{usage}", file=sys.stderr)
        return 2
    token = token_path.read_text(encoding="utf-8").strip()
    if not token:
        print(f"Token file is empty: {token_path}", file=sys.stderr)
        return 2
    asyncio.run(run_smoke(base.rstrip("/"), token))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
