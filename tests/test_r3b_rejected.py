"""R3-b item 4: forget with a reason, and rejected values that bots cannot store again."""

from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path

import pytest

from recallkeeper_mcp import cli
from recallkeeper_mcp.client_policy import FLEET_DEFAULT, install_policies
from recallkeeper_mcp.config import Settings
from recallkeeper_mcp.policy_enforcement import policy_test_override
from recallkeeper_mcp.rejections import REJECTED_SENTENCE, RejectedValueError, value_keys
from recallkeeper_mcp.server import create_mcp_server
from recallkeeper_mcp.store import MemoryStore

HELPER = dataclasses.replace(
    FLEET_DEFAULT, client_id="helper", allowed_bots=frozenset({"claude-code", "juno"}), owner_words=False,
    sensitivity_read=frozenset(),
)


@pytest.fixture(autouse=True)
def _policies() -> None:
    install_policies({"fleet": FLEET_DEFAULT, "helper": HELPER})


def _reject(store: MemoryStore, text: str, **kw) -> str:
    mid = store.remember(text, "fact", "juno", **kw)
    assert store.forget(mid, "Robin said this is wrong", "juno", rejected=True) == {"rejected": True}
    return mid


def test_value_keys_need_exactly_one_labelled_value() -> None:
    import json

    key, value = value_keys("The water bill is $82")
    assert value == "money:$82" and json.loads(key) == {"words": ["bill", "water"], "subject": "", "entities": []}
    key, value = value_keys("Water bill this month: $82, paid", "House", ["harbor-water", "robin"])
    assert json.loads(key) == {"words": ["bill", "water"], "subject": "house", "entities": ["harbor-water"]}
    assert value_keys("The router is in the hall closet") == (None, None)
    assert value_keys("Water $82 and gas $40") == (None, None)


def test_rejected_value_is_refused_on_every_write_path(store: MemoryStore) -> None:
    mid = _reject(store, "The water bill is $82")
    row = store._conn.execute("SELECT forget_reason, forgotten_at FROM memories WHERE id = ?", (mid,)).fetchone()
    assert row["forget_reason"] == "Robin said this is wrong" and row["forgotten_at"]
    with pytest.raises(RejectedValueError, match="the owner said this value is wrong"):
        store.remember("the  water bill is $82", "fact", "pike")  # same normalized text
    with pytest.raises(RejectedValueError):
        store.remember("Water bill: $82", "fact", "pike")  # same labelled value, other words
    other = store.remember("The water bill is $90", "fact", "pike")
    with pytest.raises(RejectedValueError):
        store.supersede(other, "The water bill is $82", "pike")
    out = store.ingest([{"content": "Water bill: $82", "source_ref": "j:1", "source_bot": "pike"}])
    assert out["rejected"] == 1 and out["error"] == 0
    assert out["results"][0]["outcome"] == "rejected"
    assert out["results"][0]["reason"] == REJECTED_SENTENCE
    dry = store.ingest([{"content": "Water bill: $82", "source_ref": "j:2", "source_bot": "pike"}], dry_run=True)
    assert dry["rejected"] == 1
    receipts = store.receipts(kind="value_rejected")["receipts"]
    assert len(receipts) == 1 and receipts[0]["ref"]["memory_id"] == mid


def test_owner_words_with_a_different_value_or_other_wording_pass(store: MemoryStore) -> None:
    _reject(store, "The water bill is $82")
    new = store.remember("The water bill is $95", "fact", "robin", provenance="owner_words")
    assert new
    # The same value in the owner's own words, other wording: the owner decides.
    again = store.remember("Water bill: $82 after all", "fact", "robin", provenance="owner_words")
    assert again
    # The same text exactly stays refused, the owner included (lift it with the CLI).
    with pytest.raises(RejectedValueError):
        store.remember("The water bill is $82", "fact", "robin", provenance="owner_words")


def test_other_subject_is_not_blocked(store: MemoryStore) -> None:
    _reject(store, "The bill is $82", subject="water")
    assert store.remember("The bill is $82 for gas", "fact", "pike", subject="gas")


def test_non_owner_token_forgets_but_cannot_reject(store: MemoryStore) -> None:
    mid = store.remember("The gym code is kept in the drawer", "fact", "juno", client_id="helper")
    out = store.forget(mid, "outdated", "juno", client_id="helper", rejected=True)
    assert out == {"rejected": False}
    assert store._conn.execute("SELECT COUNT(*) FROM rejected_values").fetchone()[0] == 0
    assert store.remember("The gym code is kept in the drawer", "fact", "juno")


def test_cli_lists_and_removes_with_receipt_and_undo(store: MemoryStore, tmp_data: Path, monkeypatch, capsys) -> None:
    _reject(store, "The water bill is $82")
    db = store.db_path
    store.close()
    monkeypatch.setenv("RECALLKEEPER_DATA_DIR", str(tmp_data))

    def run(*argv: str) -> tuple[int, str]:
        monkeypatch.setattr(sys, "argv", ["recallkeeper", *argv])
        with pytest.raises(SystemExit) as ei:
            cli.main()
        return int(ei.value.code or 0), capsys.readouterr().out

    code, out = run("rejected", "list")
    listed = json.loads(out)["rejected"]
    assert code == 0 and len(listed) == 1 and listed[0]["active"]
    assert "water" not in json.dumps(listed[0]["memory_id"])
    code, out = run("rejected", "remove", str(listed[0]["id"]))
    assert code == 0
    code, _ = run("rejected", "remove", str(listed[0]["id"]))
    assert code == 1
    from recallkeeper_mcp.embeddings import EmbeddingService

    reopened = MemoryStore(db, EmbeddingService(model_name="x", enabled=False))
    try:
        mid = reopened.remember("The water bill is $82", "fact", "pike")
        assert mid
        reopened.forget(mid, "test", "juno")
        removed = reopened.receipts(kind="rejection_removed")["receipts"][0]
        # Undo of the removal puts the rejection back.
        reopened.undo(removed["ref"]["receipt_id"])
        with pytest.raises(RejectedValueError):
            reopened.remember("The water bill is $82", "fact", "pike")
    finally:
        reopened.close()


@pytest.fixture
def mcp(store: MemoryStore, tmp_data: Path):
    settings = Settings(
        data_dir=tmp_data, token_file=tmp_data / "token", host="127.0.0.1", port=47994,
        max_content_bytes=4096, rate_limit_per_minute=1000,
    )
    server = create_mcp_server(settings, store)
    install_policies({"fleet": FLEET_DEFAULT, "helper": HELPER})
    return server


async def call(mcp, policy, name: str, args: dict) -> dict:
    with policy_test_override(policy):
        res = await mcp.call_tool(name, args)
    return res[1] if isinstance(res, tuple) else res


async def test_forget_tool_reports_rejected(mcp, store: MemoryStore) -> None:
    a = store.remember("The water bill is $82", "fact", "juno")
    b = store.remember("The gas bill is $40", "fact", "juno")
    assert await call(mcp, FLEET_DEFAULT, "forget", {"id": a, "reason": "wrong", "source_bot": "juno", "rejected": True}) == {"ok": True, "rejected": True}
    assert await call(mcp, HELPER, "forget", {"id": b, "reason": "wrong", "source_bot": "juno", "rejected": True}) == {"ok": True, "rejected": False}
    with pytest.raises(Exception, match="the owner said this value is wrong"):
        await call(mcp, FLEET_DEFAULT, "remember", {"content": "The water bill is $82", "kind": "fact", "source_bot": "pike"})


def test_forget_returns_the_tombstone_key_that_receipts_name(store: MemoryStore) -> None:
    """`reject` used to declare `int` while returning the key; receipts index by that key."""
    mid = _reject(store, "The gate code is 4471")
    key = store._conn.execute(
        "SELECT key FROM rejected_values WHERE memory_id = ?", (mid,)
    ).fetchone()[0]
    assert isinstance(key, str) and key
    receipt = [r for r in store.receipts(viewer="robin")["receipts"] if r["kind"] == "value_rejected"][0]
    assert receipt["ref"]["rejection_id"] == key


def test_matching_rejection_needs_two_value_keys_not_a_none(store: MemoryStore) -> None:
    """A text with no single labelled value must be a clean miss, not a TypeError."""
    from recallkeeper_mcp.rejections import matching_rejection

    _reject(store, "The gate code is 4471")
    # No labelled value at all: value_keys returns (None, None) and the lookup must not crash
    # with a TypeError on json.loads(None).
    prose = "just some prose with no value"
    assert matching_rejection(
        store, "deadbeef", prose, None, owner_words=False, bot="claude-code", client_id="fleet"
    ) is None
