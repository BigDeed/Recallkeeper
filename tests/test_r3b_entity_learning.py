"""R3-b item 8: automatic entity learning (rules only, from normal rows only)."""

from __future__ import annotations

import pytest

from recallkeeper_mcp.entity_learning import candidates_in, learn_entities, _stop_words
from recallkeeper_mcp.store import MemoryStore

NOW = "2026-11-18T02:30:00+00:00"


def _evidence(store: MemoryStore, name: str, *, bots=("juno", "pike", "juno"), days=("01", "02", "03"),
              sensitivity=None) -> list[str]:
    tag = "private " if sensitivity else ""
    return [
        store.remember(f"We stopped at {name} for {tag}bread on trip {i}", "fact", bot,
                       created_at=f"2026-10-{d}T12:00:00+00:00", sensitivity=sensitivity)
        for i, (bot, d) in enumerate(zip(bots, days))
    ]


def test_candidates_skip_sentence_starts_stop_words_and_long_runs() -> None:
    stop = _stop_words()
    assert candidates_in("We stopped at Blue Fern Bakery on Monday.", stop) == {"Blue Fern Bakery"}
    assert candidates_in("Blue Fern was closed. Then Zorvik opened", stop) == set()
    assert candidates_in("Paid the Grand Old Harbor Water Works", stop) == set()
    assert candidates_in("Sent it to\nPam Smith later", stop) == set()
    assert candidates_in("Lunch at Tusk, then Blue Fern's cake.", stop) == {"Tusk", "Blue Fern"}


def test_learns_a_name_seen_by_two_bots_on_two_days(store: MemoryStore) -> None:
    ids = _evidence(store, "Blue Fern")
    out = learn_entities(store, now=NOW)
    assert out["entities_added"] == 1
    row = store._conn.execute("SELECT * FROM entities WHERE id = 'blue-fern'").fetchone()
    assert (row["name"], row["type"], row["source"]) == ("Blue Fern", "thing", "auto")
    assert all("blue-fern" in store.entities_of(i) for i in ids)
    receipt = store.receipts(kind="entity_added")["receipts"][0]
    assert set(receipt["ref"]) >= {"entity_id", "receipt_id"} and "Blue Fern" in receipt["description"]
    assert learn_entities(store, now=NOW)["entities_added"] == 0  # known now
    store.undo(receipt["ref"]["receipt_id"])
    assert store._conn.execute("SELECT COUNT(*) FROM entities WHERE id = 'blue-fern'").fetchone()[0] == 0
    out = learn_entities(store, now=NOW)
    assert out["entities_added"] == 0 and out["blocked"] == 1


@pytest.mark.parametrize("bots,days", [(("juno", "juno", "juno"), ("01", "02", "03")), (("juno", "pike", "juno"), ("01", "01", "01"))])
def test_needs_two_bots_and_two_days(store: MemoryStore, bots, days) -> None:
    _evidence(store, "Blue Fern", bots=bots, days=days)
    out = learn_entities(store, now=NOW)
    assert out["entities_added"] == 0 and out["below_threshold"] >= 1


def test_private_rows_teach_nothing(store: MemoryStore) -> None:
    _evidence(store, "Blue Fern", bots=("juno", "pike"), days=("01", "02"))
    _evidence(store, "Blue Fern", bots=("juno",), days=("05",), sensitivity="medical")
    _evidence(store, "Kelso Clinic", sensitivity="medical")
    assert learn_entities(store, now=NOW)["entities_added"] == 0


def test_clear_variant_becomes_an_alias_and_ambiguous_is_counted(store: MemoryStore) -> None:
    store.add_entity("Zora Quill", "person", [], "")
    _evidence(store, "Zora")
    out = learn_entities(store, now=NOW)
    assert out["aliases_added"] == 1
    assert "Zora" in store.list_entities()[[e["id"] for e in store.list_entities()].index("zora-quill")]["aliases"]
    rid = store.receipts(kind="alias_added")["receipts"][0]["ref"]["receipt_id"]
    store.undo(rid)
    assert learn_entities(store, now=NOW)["blocked"] == 1


def test_two_entities_sharing_the_word_is_ambiguous(store: MemoryStore) -> None:
    store.add_entity("Zora Quill", "person", [], "")
    store.add_entity("Zora Brand", "org", [], "")
    _evidence(store, "Zora")
    out = learn_entities(store, now=NOW)
    assert out["ambiguous"] == 1 and out["aliases_added"] == 0 and out["entities_added"] == 0


def test_dry_run_writes_nothing(store: MemoryStore) -> None:
    _evidence(store, "Blue Fern")
    before = store._conn.total_changes
    assert learn_entities(store, now=NOW, dry_run=True)["entities_added"] == 1
    assert store._conn.total_changes == before


def test_upkeep_learns_only_when_switched_on(store: MemoryStore, monkeypatch) -> None:
    from recallkeeper_mcp.upkeep import run_upkeep

    _evidence(store, "Blue Fern")
    monkeypatch.delenv("RECALLKEEPER_ENTITY_LEARNING", raising=False)
    assert run_upkeep(store, None, NOW)["entities"]["entities_added"] == 1  # would add
    assert store._conn.execute("SELECT COUNT(*) FROM entities WHERE id = 'blue-fern'").fetchone()[0] == 0
    monkeypatch.setenv("RECALLKEEPER_ENTITY_LEARNING", "1")
    run_upkeep(store, None, NOW)
    assert store._conn.execute("SELECT COUNT(*) FROM entities WHERE id = 'blue-fern'").fetchone()[0] == 1


def test_hidden_rows_change_nothing(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("RECALLKEEPER_ENTITY_LEARNING", "1")
    import dataclasses

    from recallkeeper_mcp.client_policy import FLEET_DEFAULT, install_policies
    from recallkeeper_mcp.embeddings import EmbeddingService
    from recallkeeper_mcp.upkeep import run_upkeep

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
            _evidence(s, "Blue Fern")
            _evidence(s, "Tusk", bots=("juno", "pike"), days=("01", "02"))
            if private:
                _evidence(s, "Tusk", bots=("quartermaster",), days=("07",), sensitivity="medical")
                _evidence(s, "Kelso Clinic", sensitivity="medical")
            # Inside stable_ids: receipt keys are random, the test shim makes them comparable.
            run_upkeep(s, None, NOW)
        stores.append(s)
    try:
        for client in ("restricted", "fleet"):
            inv.assert_invariant(
                stores[0], stores[1], viewer="claude-code", client_id=client, queries=["bread trip"],
                entities=["Blue Fern"],
                tools=frozenset({"receipts", "recall", "ask"} | ({"entities"} if client == "restricted" else set())),
            )
    finally:
        for s in stores:
            s.close()
