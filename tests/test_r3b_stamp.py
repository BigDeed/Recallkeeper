"""R3-b item 1: every write records the token client that made it (written_by).

A token used to limit only WHICH bots it may write as. Now the row also says which token wrote
it. written_by is shown nowhere except history, and there only to an owner-level token used by a
privileged viewer.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

from recallkeeper_mcp.client_policy import FLEET_DEFAULT, install_policies
from recallkeeper_mcp.config import Settings
from recallkeeper_mcp.policy_enforcement import policy_test_override
from recallkeeper_mcp.server import create_mcp_server
from recallkeeper_mcp.store import MemoryStore

HELPER = dataclasses.replace(
    FLEET_DEFAULT, client_id="helper", allowed_bots=frozenset({"claude-code"}), owner_words=False,
    sensitivity_read=frozenset(),
)


@pytest.fixture
def mcp(store: MemoryStore, tmp_data: Path):
    settings = Settings(
        data_dir=tmp_data, token_file=tmp_data / "token", host="127.0.0.1", port=47996,
        max_content_bytes=4096, rate_limit_per_minute=1000,
    )
    server = create_mcp_server(settings, store)
    install_policies({"fleet": FLEET_DEFAULT, "helper": HELPER})
    return server


async def call(mcp, policy, name: str, args: dict) -> dict:
    with policy_test_override(policy):
        res = await mcp.call_tool(name, args)
    return res[1] if isinstance(res, tuple) else res


def _col(store: MemoryStore, memory_id: str, col: str):
    return store._conn.execute(f"SELECT {col} FROM memories WHERE id = ?", (memory_id,)).fetchone()[0]


async def test_tool_writes_stamp_the_token_client(mcp, store: MemoryStore) -> None:
    out = await call(mcp, HELPER, "remember", {"content": "The shed key is under the pot", "kind": "fact", "source_bot": "claude-code"})
    assert _col(store, out["id"], "written_by") == "helper"
    new = await call(mcp, FLEET_DEFAULT, "supersede", {"old_id": out["id"], "new_content": "The shed key is in the drawer", "source_bot": "juno"})
    assert _col(store, new["id"], "written_by") == "fleet"
    await call(mcp, HELPER, "forget", {"id": new["id"], "reason": "moved", "source_bot": "claude-code"})
    assert _col(store, new["id"], "forget_written_by") == "helper"
    res = await call(mcp, HELPER, "ingest", {"items": [{"content": "Journal: the bike is fixed", "source_ref": "j:9"}], "source_bot": "claude-code"})
    mid = res["results"][0]["id"]
    assert _col(store, mid, "written_by") == "helper"
    await call(mcp, HELPER, "run_audit", {})
    assert store._conn.execute("SELECT written_by FROM audit_runs ORDER BY id DESC LIMIT 1").fetchone()[0] == "helper"


def test_store_writes_default_to_fleet(store: MemoryStore) -> None:
    mid = store.remember("Store-level write", "fact", "juno")
    assert _col(store, mid, "written_by") == "fleet"
    other = store.remember("Store-level write two", "fact", "juno", written_by="system")
    assert _col(store, other, "written_by") == "system"


def test_written_by_only_in_history_for_owner_level_privileged_viewer(store: MemoryStore) -> None:
    install_policies({"fleet": FLEET_DEFAULT, "helper": HELPER})
    mid = store.remember("The gate code is kept in the safe", "fact", "juno", client_id="helper")
    chain = store.history(mid, viewer="robin", client_id="fleet")
    assert chain[0]["written_by"] == "helper"
    for viewer, client in (("claude-code", "fleet"), (None, "fleet"), ("claude-code", "helper")):
        assert "written_by" not in store.history(mid, viewer=viewer, client_id=client)[0]
    # No read path but history carries it.
    assert all("written_by" not in r for r in store.recall("gate code", viewer="robin"))
    answer = store.ask("where is the gate code kept", viewer="robin")
    assert "written_by" not in str(answer)


def test_review_answers_stamp_the_flag(store: MemoryStore) -> None:
    a = store.remember("Tessa's dentist is Dr. Smith on Elm Street", "fact", "juno")
    store._conn.execute(
        "INSERT INTO pending_review (fingerprint, flag_type, severity, memory_ids, summary, status, "
        "created_at, last_seen_at) VALUES ('fp1', 'stale_dated', 'low', ?, 's', 'pending', 'x', 'x')",
        (f'["{a}"]',),
    )
    store._conn.commit()
    rid = store._conn.execute("SELECT id FROM pending_review").fetchone()[0]
    store.resolve_review(rid, "dismissed", "", "juno", client_id="fleet")
    assert store._conn.execute("SELECT written_by FROM pending_review").fetchone()[0] == "fleet"
