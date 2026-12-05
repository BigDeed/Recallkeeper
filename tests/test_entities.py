from __future__ import annotations

import json

import pytest

from recallkeeper_mcp.entities import EntityMatcher, resolve_entity
from recallkeeper_mcp.store import MemoryStore


def test_seed_entities_present(store: MemoryStore) -> None:
    ids = {e["id"] for e in store.list_entities()}
    assert {"robin", "tessa", "iris", "remy", "jonah", "house", "ex7", "jobs"} <= ids
    types = {e["id"]: e["type"] for e in store.list_entities()}
    assert types["tessa"] == "person" and types["ex7"] == "thing"


def test_alias_resolution(store: MemoryStore) -> None:
    for ref in ("Milo", "milo marlow", "ROBIN", "Miles Marlow"):
        assert resolve_entity(store._conn, ref)["id"] == "robin"
    assert resolve_entity(store._conn, "norda")["id"] == "ex7"
    assert resolve_entity(store._conn, "nobody") is None


def test_auto_tag_on_remember(store: MemoryStore) -> None:
    mid = store.remember("Tessa Marlow email changed", "fact", "otto")
    assert store.entities_of(mid) == ["tessa"]
    mid2 = store.remember("Remy's 2nd birthday is Nov 14; Jonah naps early", "event", "amos")
    assert store.entities_of(mid2) == ["jonah", "remy"]


def test_word_boundaries(store: MemoryStore) -> None:
    mid = store.remember("We should evaluate the Robinson app and Tessaly roads", "fact", "recallkeeper")
    assert store.entities_of(mid) == []


def test_tags_and_subject_are_matched(store: MemoryStore) -> None:
    mid = store.remember(
        "Reply pending", "event", "outlook", tags=["linden-law"], subject="Selma+Keller watch"
    )
    assert "linden-law" in store.entities_of(mid)


def test_explicit_entities(store: MemoryStore) -> None:
    mid = store.remember("Prefers window seats", "preference", "juno", entities=["Milo", "ex7"])
    assert store.entities_of(mid) == ["ex7", "robin"]


def test_unknown_explicit_entity_rejected_without_write(store: MemoryStore) -> None:
    with pytest.raises(ValueError, match="Valid entities"):
        store.remember("Something", "fact", "juno", entities=["zorp"])
    assert store.stats()["by_kind"] == {}


def test_dedupe_links_explicit_entities(store: MemoryStore) -> None:
    a = store.remember("Pays on the first", "fact", "abacus")
    b = store.remember("pays on the first", "fact", "abacus", entities=["household-bills"])
    assert a == b
    assert store.entities_of(a) == ["household-bills"]


def test_recall_entity_filter(store: MemoryStore) -> None:
    store.remember("EX7 tire pressure is 36 psi", "fact", "wrench")
    store.remember("Tessa likes tea in the evening", "preference", "juno")
    hits = store.recall("likes", entity="tessa")
    assert hits and all("tessa" in h["entities"] for h in hits)
    assert store.recall("tire", entity="tessa") == [] or all(
        "tessa" in h["entities"] for h in store.recall("tire", entity="tessa")
    )


def test_about_summary_and_sources(store: MemoryStore) -> None:
    r = store.remember("Jonah was born 2026-03-09.", "fact", "quartermaster")
    store.remember("Jonah's pediatrician is Meadowlark.", "fact", "quartermaster")
    old = store.remember("Jonah naps at noon.", "fact", "juno")
    store.supersede(old, "Jonah naps at 1pm.", "juno")
    gone = store.remember("Jonah likes the red cup.", "preference", "juno")
    store.forget(gone, "wrong child", "juno")
    out = store.about("jonah", viewer="juno")
    assert out["entity"]["id"] == "jonah"
    assert out["counts"]["active"] == 3
    ids = {m["id"] for m in out["memories"]}
    assert r in ids and old not in ids and gone not in ids
    assert {s["memory_id"] for s in out["sources"]} == ids
    assert "Jonah Elias Marlow (person)" in out["summary"]
    assert f"[{r[:8]}]" in out["summary"]
    assert "\u2014" not in out["summary"] and "\u2013" not in out["summary"]


def test_about_unknown_entity(store: MemoryStore) -> None:
    with pytest.raises(ValueError, match="Valid entities"):
        store.about("zorp")


def test_add_entity_relinks_existing(store: MemoryStore) -> None:
    mid = store.remember("Amos found a bakery called Sweet Crumb.", "fact", "amos")
    out = store.add_entity("Sweet Crumb", "org", ["the bakery"], "A local bakery")
    assert out["id"] == "sweet-crumb" and out["linked"] == 1
    assert store.entities_of(mid) == ["sweet-crumb"]
    with pytest.raises(ValueError, match="already exists"):
        store.add_entity("sweet crumb")
    with pytest.raises(ValueError, match="type must be"):
        store.add_entity("Zed", "alien")


def test_supersede_inherits_entities(store: MemoryStore) -> None:
    old = store.remember("Milo likes tea", "preference", "juno", entities=["ex7"])
    new = store.supersede(old, "Likes coffee instead", "juno")
    assert "ex7" in store.entities_of(new)
    assert "robin" in store.entities_of(new)


def test_matcher_prefers_whole_words(store: MemoryStore) -> None:
    m = EntityMatcher(store._conn)
    assert m.match("EV-9 is not the same as EX7") == ["ex7"]
    assert m.match("the hoa fee") == ["house"]


def test_update_entity_add_alias(store: MemoryStore) -> None:
    out = store.update_entity("ex7", add_aliases=["the EX7"])
    assert "the EX7" in out["aliases"]
    mid = store.remember("Charging the EX7 overnight", "fact", "wrench")
    assert "ex7" in store.entities_of(mid)


def test_update_entity_remove_alias_and_noops(store: MemoryStore) -> None:
    row = resolve_entity(store._conn, "robin")
    assert "Milo" in row["aliases"]
    out = store.update_entity("robin", remove_aliases=["Milo", "not-an-alias"])
    assert "Milo" in out["aliases_removed"]
    assert out["alias_remove_noops"] == ["not-an-alias"]
    assert "Milo" not in json.loads(
        store._conn.execute("SELECT aliases FROM entities WHERE id = 'robin'").fetchone()[0]
    )


def test_update_entity_replace_description(store: MemoryStore) -> None:
    mid = store.remember("Tessa Marlow likes tea", "fact", "juno")
    before_entities = store.entities_of(mid)
    out = store.update_entity("tessa", description="Tessa's updated bio.")
    assert out["description"] == "Tessa's updated bio."
    assert out["links_added_count"] == 0
    assert out["links_removed_count"] == 0
    assert store.entities_of(mid) == before_entities
    row = store._conn.execute("SELECT description FROM entities WHERE id = 'tessa'").fetchone()
    assert row[0] == "Tessa's updated bio."


def test_update_entity_alias_conflict(store: MemoryStore) -> None:
    with pytest.raises(ValueError, match="already belongs"):
        store.update_entity("ex7", add_aliases=["Tessa"])


def test_update_entity_unknown(store: MemoryStore) -> None:
    with pytest.raises(ValueError, match="Valid entities"):
        store.update_entity("zorp")


def test_update_entity_dry_run(store: MemoryStore) -> None:
    mid = store.remember("Dues mailed to Fern Place", "fact", "juno")
    before_aliases = store._conn.execute(
        "SELECT aliases FROM entities WHERE id = 'house'"
    ).fetchone()[0]
    before_desc = store._conn.execute(
        "SELECT description FROM entities WHERE id = 'house'"
    ).fetchone()[0]
    before_links = store.entities_of(mid)

    preview = store.update_entity(
        "house",
        description="Preview only",
        add_aliases=["Country Estates"],
        dry_run=True,
    )
    assert preview["dry_run"] is True
    assert preview["description"] == "Preview only"
    assert "Country Estates" in preview["aliases"]
    assert preview["links_added"] or preview["links_removed"] or "house" in store.entities_of(mid)

    assert store._conn.execute(
        "SELECT description FROM entities WHERE id = 'house'"
    ).fetchone()[0] == before_desc
    assert store._conn.execute(
        "SELECT aliases FROM entities WHERE id = 'house'"
    ).fetchone()[0] == before_aliases
    assert store.entities_of(mid) == before_links

    live = store.update_entity(
        "house",
        remove_aliases=["Fern Place"],
        dry_run=False,
    )
    assert live["dry_run"] is False
    assert any(
        x["memory_id"] == mid and x["entity_id"] == "house"
        for x in live["links_removed"]
    )
    assert "house" not in store.entities_of(mid)
    preview2 = store.update_entity(
        "house",
        remove_aliases=["Fern Place"],
        dry_run=True,
    )
    assert preview2["dry_run"] is True
    assert store.entities_of(mid) == []


def test_update_entity_preserves_manual_entity_link(store: MemoryStore) -> None:
    mid = store.remember(
        "Unrelated maintenance note", "fact", "juno", entities=["house"]
    )
    assert store.entities_of(mid) == ["house"]
    store.update_entity("house", remove_aliases=["Fern Place"])
    assert "house" in store.entities_of(mid)
    row = store._conn.execute(
        "SELECT source FROM memory_entities WHERE memory_id = ? AND entity_id = 'house'",
        (mid,),
    ).fetchone()
    assert row["source"] == "manual"


def test_update_entity_does_not_drop_other_explicit_entities(store: MemoryStore) -> None:
    mid = store.remember(
        "Fees at Fern Place", "fact", "juno", entities=["ex7"]
    )
    assert "ex7" in store.entities_of(mid)
    assert "house" in store.entities_of(mid)
    store.update_entity("house", remove_aliases=["Fern Place"])
    assert "ex7" in store.entities_of(mid)
    ex7_src = store._conn.execute(
        "SELECT source FROM memory_entities WHERE memory_id = ? AND entity_id = 'ex7'",
        (mid,),
    ).fetchone()
    assert ex7_src["source"] == "manual"


def test_dry_run_matches_live_update_entity(tmp_path, disabled_embeddings) -> None:
    from recallkeeper_mcp.store import MemoryStore

    def open_store(label: str) -> MemoryStore:
        return MemoryStore(tmp_path / f"{label}.db", disabled_embeddings)

    preview_store = open_store("preview")
    live_store = open_store("live")
    try:
        mid_preview = preview_store.remember("Dues for Fern Place HOA", "fact", "juno")
        mid_live = live_store.remember("Dues for Fern Place HOA", "fact", "juno")
        preview_store.remember("The EX7 charges overnight", "fact", "wrench")
        live_store.remember("The EX7 charges overnight", "fact", "wrench")

        kwargs = {
            "entity": "house",
            "remove_aliases": ["Fern Place"],
            "add_aliases": ["Alder Hollow Dr"],
            "name": "House (12 Alder Hollow Dr, updated)",
        }
        preview = preview_store.update_entity(**kwargs, dry_run=True)
        live = live_store.update_entity(**kwargs, dry_run=False)

        link_keys = (
            "links_added",
            "links_removed",
            "links_added_count",
            "links_removed_count",
            "affected_memory_ids",
        )
        for key in link_keys:
            assert preview[key] == live[key], key
        assert preview_store.entities_of(mid_preview) == live_store.entities_of(mid_live)
    finally:
        preview_store.close()
        live_store.close()


def test_country_place_relinks_between_entities(store: MemoryStore) -> None:
    mid = store.remember("We pay fees at Fern Place every month.", "fact", "juno")
    assert store.entities_of(mid) == ["house"]
    store.add_entity("Sweet Crumb Test", "thing", ["the bakery"], "Test entity.")
    store.update_entity("house", remove_aliases=["Fern Place"])
    store.update_entity("sweet-crumb-test", add_aliases=["Fern Place"])
    ents = store.entities_of(mid)
    assert "sweet-crumb-test" in ents
    assert "house" not in ents
