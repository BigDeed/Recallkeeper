"""Regression tests for v1.0.1 Wave 3 Low entity, scope, and search fixes (L22, L23, L24)."""

from __future__ import annotations

import json

import pytest

from recallkeeper_mcp import entities
from recallkeeper_mcp.scopes import ScopeError, WriteScope, resolve_write_scope
from recallkeeper_mcp.store import MemoryStore


def test_l22_rejects_empty_normalized_aliases_and_resolve_entity_returns_none(
    store: MemoryStore,
) -> None:
    with pytest.raises(ValueError, match="letter or digit"):
        store.add_entity("Punct Thing", "thing", aliases=["---"])

    ent = store.add_entity("Clean Thing", "thing", aliases=["clean"])
    with pytest.raises(ValueError, match="letter or digit"):
        store.update_entity(ent["id"], add_aliases=[" - _ "])

    # Even if a legacy DB row already contains a punctuation-only alias, resolve_entity ignores it.
    store._conn.execute(
        "UPDATE entities SET aliases = ? WHERE id = ?",
        (json.dumps(["clean", "---"]), ent["id"]),
    )
    store._conn.commit()
    assert entities.resolve_entity(store._conn, "---") is None
    assert entities.resolve_entity(store._conn, " - _ ") is None
    found = entities.resolve_entity(store._conn, "clean")
    assert found is not None and found["id"] == ent["id"]


def test_l23_resolve_write_scope_validates_session_id() -> None:
    with pytest.raises(ScopeError):
        resolve_write_scope(
            "session", project=None, session="bad session!!;drop", ttl_hours=None
        )
    with pytest.raises(ScopeError):
        resolve_write_scope("session", project=None, session="   ", ttl_hours=None)
    ws = resolve_write_scope("session", project=None, session="run-1:abc_2", ttl_hours=2.0)
    assert ws.scope == "session"
    assert ws.key == "run-1:abc_2"
    assert ws.expires_at is not None
    assert isinstance(ws, WriteScope)


def test_l24_hidden_by_excluded_from_active_memories_and_decisions(store: MemoryStore) -> None:
    summary_id = store.remember(
        "Summary row", kind="fact", source_bot="system", tags=["summary"]
    )
    visible_fact = store.remember("Zirconium visible note", kind="fact", source_bot="robin")
    hidden_fact = store.remember("Zirconium hidden note", kind="fact", source_bot="robin")
    visible_rule = store.remember(
        "Active governance rule", kind="rule", source_bot="robin", provenance="owner_words"
    )
    hidden_rule = store.remember(
        "Folded governance rule", kind="rule", source_bot="robin", provenance="owner_words"
    )
    store._conn.execute(
        "UPDATE memories SET hidden_by = ? WHERE id IN (?, ?)",
        (summary_id, hidden_fact, hidden_rule),
    )
    store._conn.commit()

    ent = entities.add_entity(store._conn, "Zirconium", "thing", relink=True)
    assert ent["linked"] == 1
    linked_ids = {
        r[0]
        for r in store._conn.execute(
            "SELECT memory_id FROM memory_entities WHERE entity_id = ?", (ent["id"],)
        )
    }
    assert visible_fact in linked_ids
    assert hidden_fact not in linked_ids

    dec_ids = {d["id"] for d in store.decisions(viewer="robin")}
    assert visible_rule in dec_ids
    assert hidden_rule not in dec_ids
