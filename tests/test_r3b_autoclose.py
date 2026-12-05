"""R3-b item 7: low-stakes review cards close themselves after 30 days, with a receipt."""

from __future__ import annotations

import json
from datetime import date

from recallkeeper_mcp.autoclose import AUTO_CLOSE_DAYS, auto_close_cards
from recallkeeper_mcp.store import MemoryStore

from .test_audit import bow_store  # noqa: F401, F811 (fixture used by name in test signatures)

TODAY = date(2026, 11, 18)
OLD = "2026-10-01T00:00:00+00:00"  # more than 30 days before TODAY
NEW = "2026-11-10T00:00:00+00:00"


def _flag(store: MemoryStore, ids: list[str], flag_type: str = "stale_series", created: str = OLD, fp: str | None = None) -> int:
    cur = store._conn.execute(
        "INSERT INTO pending_review (fingerprint, flag_type, severity, memory_ids, summary, status, created_at, last_seen_at) "
        "VALUES (?, ?, 'medium', ?, 's', 'pending', ?, ?)",
        (fp or f"{flag_type}-{'-'.join(ids)}", flag_type, json.dumps(ids), created, created),
    )
    store._conn.commit()
    return int(cur.lastrowid)


def _status(store: MemoryStore, fid: int) -> tuple:
    r = store._conn.execute("SELECT status, resolved_by, resolution_note FROM pending_review WHERE id = ?", (fid,)).fetchone()
    return tuple(r)


def test_only_old_low_stakes_normal_plain_flags_close(store: MemoryStore) -> None:
    a = store.remember("The gate code changed to the blue key", "fact", "juno")
    b = store.remember("The gate code is the red key", "fact", "pike")
    rule = store.remember("Never leave the gate open", "rule", "robin", provenance="owner_words", source_ref="chat:1")
    note_rule = store.remember("Always lock the gate at night", "rule", "juno")  # stored as a note
    pref = store.remember("Robin prefers the side gate", "preference", "juno")
    med = store.remember("The clinic gate code is kept in the drawer", "fact", "juno", sensitivity="medical")
    closes = _flag(store, [a, b])
    stale = _flag(store, [a], "stale_dated")
    young = _flag(store, [a, b], created=NEW, fp="young")
    keep = [
        _flag(store, [a, rule]), _flag(store, [a, note_rule]), _flag(store, [a, pref]),
        _flag(store, [a, med]), _flag(store, [note_rule], "unverified_rule"),
        _flag(store, [a], "stale_event"),
        # R3-d1: a conflict never closes itself (ask would turn "not sure" into "sure").
        _flag(store, [a, b], "conflict"),
    ]
    out = auto_close_cards(store, TODAY, "2026-11-18T02:30:00+00:00")
    assert out["closed"] == 2
    for fid in (closes, stale):
        status, by, note = _status(store, fid)
        assert (status, by) == ("dismissed", "system") and note.startswith("auto_closed")
    for fid in [young, *keep]:
        assert _status(store, fid)[0] == "pending"
    # Every note was kept as it was.
    assert store._conn.execute("SELECT COUNT(*) FROM memories WHERE forgotten_at IS NOT NULL OR superseded_by IS NOT NULL").fetchone()[0] == 0
    receipts = store.receipts(kind="card_auto_closed", viewer="robin")["receipts"]
    assert len(receipts) == 2 and all(str(AUTO_CLOSE_DAYS) in r["description"] for r in receipts)


def test_an_old_conflict_found_by_the_audit_stays_open(bow_store: MemoryStore) -> None:
    """R3-d1: this test used to close the audit's conflict; a conflict now stays open."""
    store = bow_store
    store.add_entity("Harbor Water", "org", [], "")
    a = store.remember("The Harbor Water bill is $82 a month", "fact", "juno", created_at="2026-08-01T12:00:00+00:00")
    b = store.remember("The Harbor Water bill is $95 a month", "fact", "pike", created_at="2026-08-01T13:00:00+00:00")
    store.run_audit()
    flags = store._conn.execute("SELECT id, memory_ids FROM pending_review WHERE flag_type = 'conflict' AND status = 'pending'").fetchall()
    assert flags, "the audit must find the conflict for this test"
    store._conn.execute("UPDATE pending_review SET created_at = ?", (OLD,))
    store._conn.commit()
    assert auto_close_cards(store, TODAY)["closed"] == 0
    store.run_audit()
    assert store._conn.execute("SELECT COUNT(*) FROM pending_review WHERE flag_type = 'conflict' AND status = 'pending'").fetchone()[0] == len(flags)
    assert store.review_cards(viewer="robin")["pending_cards"] >= 1
    assert store.receipts(kind="card_auto_closed")["total"] == 0
    assert {a, b} <= {m for r in flags for m in json.loads(r["memory_ids"])}


def test_upkeep_runs_auto_close(store: MemoryStore) -> None:
    from recallkeeper_mcp.upkeep import run_upkeep

    a = store.remember("The gate code changed to the blue key", "fact", "juno")
    b = store.remember("The gate code is the red key", "fact", "pike")
    _flag(store, [a, b])
    out = run_upkeep(store, TODAY, "2026-11-18T02:30:00+00:00")
    assert out["auto_close"]["closed"] == 1


def test_hidden_rows_change_nothing(tmp_path) -> None:
    import dataclasses

    from recallkeeper_mcp.client_policy import FLEET_DEFAULT, install_policies
    from recallkeeper_mcp.embeddings import EmbeddingService

    from . import invariance as inv

    restricted = dataclasses.replace(
        FLEET_DEFAULT, client_id="restricted", allowed_bots=frozenset({"claude-code"}), owner_words=False,
        sensitivity_read=frozenset(),
    )
    install_policies({"fleet": FLEET_DEFAULT, "restricted": restricted})
    emb = EmbeddingService(model_name="x", enabled=False)
    stores = []
    for name, private in (("full", True), ("plain", False)):
        s = MemoryStore(tmp_path / f"{name}.db", emb, allow_create=True)
        with inv.stable_ids(s):
            a = s.remember("The gate code changed to the blue key", "fact", "juno", created_at=OLD)
            b = s.remember("The gate code is the red key", "fact", "pike", created_at=OLD)
            _flag(s, [a, b])
            if private:
                m = s.remember("The clinic gate code is in the drawer", "fact", "juno", sensitivity="medical", created_at=OLD)
                _flag(s, [a, m])
            from recallkeeper_mcp.upkeep import run_upkeep

            # Inside stable_ids: receipt keys are random, the test shim makes them comparable.
            run_upkeep(s, TODAY, "2026-11-18T02:30:00+00:00")
        stores.append(s)
    try:
        for client in ("restricted", "fleet"):
            inv.assert_invariant(
                stores[0], stores[1], viewer="claude-code", client_id=client, queries=["gate code"],
                tools=frozenset({"review_cards", "receipts", "recall", "ask"}),
            )
    finally:
        for s in stores:
            s.close()
