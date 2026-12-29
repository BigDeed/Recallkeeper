#!/usr/bin/env python3
"""Full-protocol smoke test against a SCRATCH instance seeded from a copy of the live database.

It never touches the live service, its token or its data: it copies the DB with SQLite's
backup API, creates its own throwaway token, starts `recallkeeper serve` on another port and
calls every tool over real MCP streamable HTTP. Writes made here are discarded.

Usage: .venv/bin/python scripts/smoke_scratch.py [path/to/source.db]
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

PORT = 47841
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from recallkeeper_mcp.config import default_data_dir  # noqa: E402
from recallkeeper_mcp.site_profile import profile_path  # noqa: E402

LIVE_DATA = Path(os.environ.get("RECALLKEEPER_DATA_DIR") or default_data_dir()).expanduser()


def short(obj: object, limit: int = 380) -> str:
    text = json.dumps(obj, ensure_ascii=False, default=str)
    return text if len(text) <= limit else text[:limit] + " ..."


async def call(session: ClientSession, name: str, args: dict, names: set[str]) -> dict | None:
    if name not in names:
        print(f"  [{name}] not registered yet, skipped")
        return None
    try:
        res = await session.call_tool(name, args)
    except Exception as exc:  # noqa: BLE001
        print(f"  [{name}] CLIENT ERROR {exc}")
        return None
    data = res.structuredContent or {}
    if res.isError:
        text = " ".join(getattr(c, "text", "") for c in res.content)
        print(f"  [{name}] ERROR (expected for negative tests): {text[:220]}")
        return {"error": text}
    print(f"  [{name}] {short(data)}")
    return data


async def run(base: str, token: str) -> None:
    headers = {"Authorization": f"Bearer {token}"}
    async with httpx.AsyncClient(headers=headers, timeout=120.0) as http:
        async with streamable_http_client(f"{base}/mcp", http_client=http) as (r, w, _):
            async with ClientSession(r, w) as session:
                await session.initialize()
                tools = await session.list_tools()
                names = {t.name for t in tools.tools}
                print("tools:", sorted(names))
                c = lambda n, a=None: call(session, n, a or {}, names)  # noqa: E731

                await c("stats")
                bots = (await c("bots") or {}).get("bots") or []
                # Ids come from this install's profile, never from the script.
                privileged = [b["id"] for b in bots if b.get("privileged") and b["id"] != "recallkeeper"]
                owner = privileged[0] if privileged else "owner"
                writer = "assistant"
                ents = (await c("entities") or {}).get("entities") or []
                entity = ents[0]["id"] if ents else None
                if entity:
                    await c("about", {"entity": entity, "limit": 2})
                    await c("recall", {"query": "scratch smoke", "limit": 2, "entity": entity})
                await c("decisions", {"limit": 2, "only_owner_words": True})
                await c("remember", {"content": "x", "kind": "fact", "source_bot": "nobody"})
                await c(
                    "remember",
                    {"content": "Scratch smoke: the kettle descales monthly", "kind": "rule",
                     "source_bot": writer},
                )
                await c(
                    "remember",
                    {"content": "Scratch smoke: always text before calling", "kind": "rule",
                     "source_bot": writer, "provenance": "owner_words", "source_ref": "smoke:1"},
                )
                await c("run_audit")
                q = await c("review_queue", {"limit": 3}) or {}
                items = q.get("items") or []
                if items:
                    await c("resolve_review", {"id": items[0]["id"], "resolution": "dismissed",
                                               "resolved_by": owner, "note": "scratch smoke"})
                await c("review_queue", {"status": "dismissed", "limit": 1})
                await c("timeline", {"from_date": "2026-01-01", "to_date": "2026-12-31"})
                item = {"content": "Scratch smoke: bot journal says the dues are paid monthly",
                        "source_bot": writer, "source_ref": "journal:smoke:1", "kind": "decision"}
                await c("ingest", {"items": [item]})
                await c("ingest", {"items": [item]})  # the same item again is a no-op
                await c("remember", {"content": "Scratch smoke: the clinic appointment is on Tuesday",
                                     "kind": "fact", "source_bot": writer})
                await c("recall", {"query": "clinic appointment", "limit": 2})
                await c("recall", {"query": "clinic appointment", "limit": 2, "as_bot": owner})
                await c("remember", {"content": "Scratch smoke: password is hunter2hunter2", "kind": "fact",
                                     "source_bot": writer})
                await c("stats")


def main() -> int:
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else LIVE_DATA / "recallkeeper.db"
    root = Path(tempfile.mkdtemp(prefix="recallkeeper-scratch-"))
    data = root / "data"
    data.mkdir()
    s = sqlite3.connect(f"{Path(src).resolve().as_uri()}?mode=ro", uri=True)
    d = sqlite3.connect(data / "recallkeeper.db")
    s.backup(d)
    d.close()
    s.close()
    # The scratch server needs the same profile, or the copied rows have unknown authors.
    live_profile = profile_path()
    if live_profile.exists():
        shutil.copyfile(live_profile, data / "profile.toml")
    cache = LIVE_DATA / "fastembed_cache"
    env = {
        **os.environ,
        "RECALLKEEPER_DATA_DIR": str(data),
        "RECALLKEEPER_PROFILE": str(data / "profile.toml"),
        "RECALLKEEPER_PORT": str(PORT),
        "RECALLKEEPER_HOST": "127.0.0.1",
        "FASTEMBED_CACHE_PATH": str(cache),
        # The smoke test calls every tool, not only the core set.
        "RECALLKEEPER_TOOLSETS": "all",
    }
    exe = str(Path(sys.executable).parent / "recallkeeper")
    subprocess.run([exe, "token-init"], env=env, check=True, capture_output=True)
    proc = subprocess.Popen([exe, "serve"], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        base = f"http://127.0.0.1:{PORT}"
        for _ in range(120):
            try:
                httpx.get(f"{base}/health", timeout=1.0)
                break
            except Exception:  # noqa: BLE001
                time.sleep(0.5)
        else:
            print("scratch server did not start")
            return 1
        token = (data / "token").read_text(encoding="utf-8").strip()
        asyncio.run(run(base, token))
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
        shutil.rmtree(root, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
