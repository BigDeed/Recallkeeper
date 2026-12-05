"""R3-b item 9: the owner-effort block in stats (counts only)."""

from __future__ import annotations

import dataclasses
import json

from recallkeeper_mcp.client_policy import FLEET_DEFAULT, install_policies
from recallkeeper_mcp.receipts import write_receipt
from recallkeeper_mcp.store import MemoryStore, utc_now_iso

HELPER = dataclasses.replace(
    FLEET_DEFAULT, client_id="helper", allowed_bots=frozenset({"claude-code"}), owner_words=False,
    sensitivity_read=frozenset(),
)


def _flag(store: MemoryStore, ids: list[str], status: str = "pending", by: str | None = None) -> None:
    now = utc_now_iso()
    store._conn.execute(
        "INSERT INTO pending_review (fingerprint, flag_type, severity, memory_ids, summary, status, created_at, "
        "last_seen_at, resolved_at, resolved_by) VALUES (?, 'stale_dated', 'low', ?, 's', ?, ?, ?, ?, ?)",
        (f"fp-{'-'.join(ids)}-{status}", json.dumps(ids), status, now, now, now if by else None, by),
    )
    store._conn.commit()


def test_owner_effort_counts(store: MemoryStore) -> None:
    install_policies({"fleet": FLEET_DEFAULT, "helper": HELPER})
    a = store.remember("The porch light is on a timer", "fact", "juno")
    b = store.remember("The hose is in the shed", "fact", "juno")
    med = store.remember("Dentist visit notes", "fact", "juno", sensitivity="medical")
    _flag(store, [a])
    _flag(store, [b], status="resolved", by="juno")
    _flag(store, [med], status="dismissed", by="robin")
    _flag(store, [a, b], status="dismissed", by="system")
    with store._write_transaction():
        write_receipt(store, "card_auto_closed", "closed", memory_ids=[a, b], ref={"flag_ids": [4]})
        write_receipt(store, "summary_built", "built", memory_ids=[med], ref={})
        write_receipt(store, "value_rejected", "owner said wrong", memory_ids=[a], ref={})
    store.feedback("right", "ask")
    store.feedback("wrong", "ask", client_id="helper")
    fleet = store.stats()["owner_effort"]
    assert fleet == {
        "cards_answered_7d": 2, "cards_pending": 1, "auto_closed_7d": 1, "automatic_changes_7d": 2,
        "feedback_7d": {"right": 1, "wrong": 1, "unclear": 0}, "summaries_active": 0,
    }
    helper = store.stats(viewer="claude-code", client_id="helper")["owner_effort"]
    assert helper["cards_answered_7d"] == 1  # the medical flag is not counted
    assert helper["automatic_changes_7d"] == 1  # the receipt about a medical row is not counted
    assert helper["feedback_7d"] == {"right": 0, "wrong": 1, "unclear": 0}  # its own feedback only
