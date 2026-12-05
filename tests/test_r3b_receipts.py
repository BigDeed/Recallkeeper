"""R3-b item 6: receipts for automatic changes, and undo.

The jobs that write receipts come in later items (summaries, auto-close, entity learning); each
has its own undo test there. Here the receipt plumbing is tested with receipts written by hand.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest

from recallkeeper_mcp.client_policy import FLEET_DEFAULT, install_policies
from recallkeeper_mcp.config import Settings
from recallkeeper_mcp.policy_enforcement import policy_test_override
from recallkeeper_mcp.receipts import write_receipt
from recallkeeper_mcp.server import create_mcp_server
from recallkeeper_mcp.store import MemoryStore

HELPER = dataclasses.replace(
    FLEET_DEFAULT, client_id="helper", allowed_bots=frozenset({"claude-code"}), owner_words=False,
    sensitivity_read=frozenset(),
)


@pytest.fixture(autouse=True)
def _policies() -> None:
    install_policies({"fleet": FLEET_DEFAULT, "helper": HELPER})


def _flag(store: MemoryStore, ids: list[str], status: str = "pending", note: str | None = None) -> int:
    cur = store._conn.execute(
        "INSERT INTO pending_review (fingerprint, flag_type, severity, memory_ids, summary, status, "
        "resolution_note, created_at, last_seen_at) VALUES (?, 'stale_dated', 'low', ?, 's', ?, ?, 'x', 'x')",
        (f"fp-{'-'.join(ids)}", json.dumps(ids), status, note),
    )
    store._conn.commit()
    return int(cur.lastrowid)


def _auto_closed(store: MemoryStore, ids: list[str]) -> tuple[int, str]:
    fid = _flag(store, ids, status="dismissed", note="auto_closed: test")
    with store._write_transaction():
        rid = write_receipt(
            store, "card_auto_closed", "A review card closed itself.", memory_ids=ids,
            ref={"flag_ids": [fid]},
        )
    return fid, rid


def test_receipts_list_newest_first_with_ids_only_in_ref(store: MemoryStore) -> None:
    a = store.remember("The porch light is on a timer", "fact", "juno")
    _fid, first = _auto_closed(store, [a])
    _fid2, second = _auto_closed(store, [store.remember("The hose is in the shed", "fact", "juno")])
    out = store.receipts(viewer="claude-code")
    assert out["total"] == 2
    assert [r["ref"]["receipt_id"] for r in out["receipts"]] == [second, first]
    for r in out["receipts"]:
        assert set(r) == {"kind", "when", "description", "undone", "ref"}
        assert a not in r["description"] and not r["undone"]
    assert store.receipts(kind="summary_built")["total"] == 0
    with pytest.raises(ValueError, match="kind must be one of"):
        store.receipts(kind="bogus")


def test_receipt_about_private_memory_hidden_from_restricted_viewers(store: MemoryStore) -> None:
    private = store.remember("Dentist visit notes", "fact", "juno", sensitivity="medical")
    _auto_closed(store, [private])
    assert store.receipts(viewer="claude-code")["total"] == 0
    assert store.receipts(viewer="claude-code", client_id="helper")["total"] == 0
    assert store.receipts(viewer="robin")["total"] == 1


def test_undo_reopens_a_card_once(store: MemoryStore) -> None:
    a = store.remember("The porch light is on a timer", "fact", "juno")
    fid, rid = _auto_closed(store, [a])
    out = store.undo(rid)
    assert out["undone"] is True and "open again" in out["summary"]
    row = store._conn.execute("SELECT status, resolution_note FROM pending_review WHERE id = ?", (fid,)).fetchone()
    assert (row["status"], row["resolution_note"]) == ("pending", None)
    assert store.receipts()["receipts"][0]["undone"] is True
    with pytest.raises(ValueError, match="already undone"):
        store.undo(rid)


def test_undo_refuses_when_the_card_changed_since(store: MemoryStore) -> None:
    a = store.remember("The porch light is on a timer", "fact", "juno")
    fid, rid = _auto_closed(store, [a])
    store._conn.execute("UPDATE pending_review SET status = 'resolved', resolution_note = 'Card answer' WHERE id = ?", (fid,))
    store._conn.commit()
    with pytest.raises(ValueError, match="changed after it closed itself"):
        store.undo(rid)


def test_undo_needs_owner_level_and_a_known_receipt(store: MemoryStore) -> None:
    a = store.remember("The porch light is on a timer", "fact", "juno")
    _fid, rid = _auto_closed(store, [a])
    with pytest.raises(ValueError, match="Only a token that may act for the owner"):
        store.undo(rid, client_id="helper")
    with pytest.raises(ValueError, match="No such receipt"):
        store.undo("0" * 16)
    with pytest.raises(ValueError, match="No such receipt"):
        store.undo(1)  # the old row number is not a key


def test_undo_entity_refuses_after_manual_links_then_deletes_and_blocks(store: MemoryStore) -> None:
    mid = store.remember("Zorbel came by to fix the sink", "fact", "juno")
    with store._write_transaction():
        store._conn.execute(
            "INSERT INTO entities (id, name, type, aliases, description, created_at, source) "
            "VALUES ('zorbel', 'Zorbel', 'thing', '[]', '', 'x', 'auto')"
        )
        store._conn.execute(
            "INSERT INTO memory_entities (memory_id, entity_id, source, created_at) VALUES (?, 'zorbel', 'manual', 'x')",
            (mid,),
        )
        rid = write_receipt(
            store, "entity_added", "Recallkeeper learned the name Zorbel.", memory_ids=[mid],
            ref={"entity_id": "zorbel", "name_key": "zorbel", "aliases": []},
        )
    with pytest.raises(ValueError, match="on purpose"):
        store.undo(rid)
    store._conn.execute("UPDATE memory_entities SET source = 'auto' WHERE entity_id = 'zorbel'")
    store._conn.commit()
    out = store.undo(rid)
    assert "will not learn it again" in out["summary"]
    assert store._conn.execute("SELECT COUNT(*) FROM entities WHERE id = 'zorbel'").fetchone()[0] == 0
    assert store._conn.execute("SELECT disabled FROM summary_state WHERE scope = 'entity:zorbel'").fetchone()[0] == 1


# ------------------------------------------------------------------ tools


@pytest.fixture
def mcp(store: MemoryStore, tmp_data: Path):
    settings = Settings(
        data_dir=tmp_data, token_file=tmp_data / "token", host="127.0.0.1", port=47995,
        max_content_bytes=4096, rate_limit_per_minute=1000,
    )
    server = create_mcp_server(settings, store)
    install_policies({"fleet": FLEET_DEFAULT, "helper": HELPER})
    return server


async def call(mcp, policy, name: str, args: dict) -> dict:
    with policy_test_override(policy):
        res = await mcp.call_tool(name, args)
    return res[1] if isinstance(res, tuple) else res


async def test_tools_receipts_and_undo(mcp, store: MemoryStore) -> None:
    a = store.remember("The porch light is on a timer", "fact", "juno")
    _fid, rid = _auto_closed(store, [a])
    listed = await call(mcp, HELPER, "receipts", {})
    assert listed["total"] == 1 and listed["receipts"][0]["ref"]["receipt_id"] == rid
    with pytest.raises(Exception, match="act for the owner"):
        await call(mcp, HELPER, "undo", {"receipt_id": rid})
    out = await call(mcp, FLEET_DEFAULT, "undo", {"receipt_id": rid})
    assert out["undone"] is True
    assert store._conn.execute("SELECT undone_by FROM auto_changes WHERE key = ?", (rid,)).fetchone()[0] == "fleet"
