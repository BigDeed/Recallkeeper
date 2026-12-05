"""Ingest keeps real value changes, owner_words rules and retired content straight.

A near match is a duplicate only when nothing in it changed value. Robin's own words are never
dropped as near duplicates, and content that was superseded or forgotten stays retired.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest

from recallkeeper_mcp.client_policy import FLEET_DEFAULT, install_policies
from recallkeeper_mcp.ingest import ingest_file, value_change
from recallkeeper_mcp.store import MemoryStore
from tests.test_audit import BowEmbeddings


@pytest.fixture(autouse=True)
def _policies(_install_token_policies: None, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("recallkeeper_mcp.ingest.NEAR_DUPLICATE_COSINE", 0.85)
    restricted = dataclasses.replace(
        FLEET_DEFAULT, client_id="claude-code", allowed_bots=frozenset({"claude-code"}),
        owner_words=False, sensitivity_read=frozenset(),
    )
    install_policies({"fleet": FLEET_DEFAULT, "claude-code": restricted})


@pytest.fixture
def bow_store(tmp_path: Path) -> MemoryStore:
    mem = MemoryStore(tmp_path / "dd.db", BowEmbeddings(model_name="bow", enabled=True, _model=None))
    yield mem
    mem.close()


def item(text: str, ref: str, bot: str = "abacus", **kw) -> dict:
    return {"content": text, "source_ref": ref, "source_bot": bot, **kw}


def one(store: MemoryStore, it: dict, **kw) -> dict:
    return store.ingest([it], **kw)["results"][0]


CHANGES = [
    ("The monthly HOA fee for the Alder house is $150 and Abacus pays it from the Maple account",
     "The monthly HOA fee for the Alder house is $175 and Abacus pays it from the Maple account"),
    ("Remy has her pediatrician checkup at the Meadowlark clinic on Monday at 3:15pm every month",
     "Remy has her pediatrician checkup at the Meadowlark clinic on Monday at 3:45pm every month"),
    ("For the family dinner plan Robin said that Missy wants chicken on every Friday this season",
     "For the family dinner plan Robin said that Missy does not want chicken on every Friday this season"),
    ("For the weekly meal plan Pike should avoid pork on Sundays because of the guests coming over",
     "For the weekly meal plan Pike should include pork on Sundays because of the guests coming over"),
]


@pytest.mark.parametrize("old,new", CHANGES)
def test_value_change_is_imported(bow_store: MemoryStore, old: str, new: str) -> None:
    bow_store.remember(old, "fact", "abacus")
    res = one(bow_store, item(new, "j:1"))
    assert res["outcome"] == "imported"
    assert res["value_change"]
    assert "similarity" not in res


def test_paraphrase_is_still_near_duplicate(bow_store: MemoryStore) -> None:
    bow_store.remember(
        "The HOA bill is paid every month by Abacus from the Maple account", "fact", "abacus"
    )
    res = one(bow_store, item("The HOA bill is paid every month by Abacus from the Maple account today", "j:2"))
    assert res["outcome"] == "near_duplicate" and "value_change" not in res


def test_value_change_helper() -> None:
    assert value_change("pay $1,500", "pay $1500") == []
    assert value_change("send twenty five", "send 25") == []
    assert value_change("doesn't want it", "does not want it") == []
    assert value_change("a@x.com is it", "b@x.com is it")
    assert value_change("we always call", "we never call")
    assert value_change("approved the plan", "revoked the plan")
    assert value_change("meet at 3pm", "meet at 3am")


def test_owner_words_rule_over_identical_note_supersedes(bow_store: MemoryStore) -> None:
    text = "Never autopay the HOA bill without asking Robin first"
    note = bow_store.ingest([item(text, "j:3")])["results"][0]
    assert note["outcome"] == "imported"
    rule = item(text, "chat:77", kind="rule", provenance="owner_words")
    dry = one(bow_store, rule, dry_run=True)
    res = one(bow_store, rule)
    assert dry["outcome"] == "would_import" and dry["supersedes"] == note["id"]
    assert res["outcome"] == "imported" and res["kind"] == "rule" and res["supersedes"] == note["id"]
    assert [d["content"] for d in bow_store.decisions()] == [text]
    old = bow_store._conn.execute("SELECT superseded_by FROM memories WHERE id = ?", (note["id"],)).fetchone()
    assert old["superseded_by"] == res["id"]
    assert one(bow_store, rule)["outcome"] == "already_ingested"


def test_owner_words_near_a_note_imports(bow_store: MemoryStore) -> None:
    bow_store.remember("The HOA bill is paid every month by Abacus from the Maple account", "fact", "abacus")
    it = item("The HOA bill is paid every month by Abacus from the Maple account today",
              "chat:78", kind="decision", provenance="owner_words")
    assert one(bow_store, it, dry_run=True)["outcome"] == "would_import"
    assert one(bow_store, it)["outcome"] == "imported"
    assert len(bow_store.decisions()) == 1


def test_equal_authority_owner_words_is_plain_duplicate(bow_store: MemoryStore) -> None:
    it = item("Never autopay anything", "chat:1", kind="rule", provenance="owner_words")
    assert one(bow_store, it)["outcome"] == "imported"
    again = item("Never autopay anything", "chat:2", kind="rule", provenance="owner_words")
    assert one(bow_store, again)["outcome"] == "duplicate"


def _moved_markdown(tmp_path: Path, extra: str = "") -> Path:
    path = tmp_path / "abacus__notes.md"
    path.write_text(extra + "- Abacus decided the HOA fee is paid on the first of each month\n")
    return path


@pytest.mark.parametrize("how", ["supersede", "forget"])
def test_moved_line_after_retirement_is_previously_retired(
    bow_store: MemoryStore, tmp_path: Path, how: str
) -> None:
    path = _moved_markdown(tmp_path)
    first = ingest_file(bow_store, path)
    assert first["imported"] == 1
    mid = first["results"][0]["id"]
    if how == "supersede":
        bow_store.supersede(mid, "Abacus decided the HOA fee is paid on the fifth", "abacus")
    else:
        bow_store.forget(mid, "wrong", "abacus")
    path.write_text("- Intro line that is not a decision\n- other note: decided nothing\n"
                    "- Abacus decided the HOA fee is paid on the first of each month\n")
    dry = ingest_file(bow_store, path, dry_run=True)["results"]
    moved = ingest_file(bow_store, path)["results"]
    assert dry[-1]["outcome"] == "previously_retired" == moved[-1]["outcome"]
    assert moved[-1]["id"] == mid
    rows = bow_store._conn.execute(
        "SELECT COUNT(*) FROM memories WHERE content = ?",
        ("Abacus decided the HOA fee is paid on the first of each month",),
    ).fetchone()[0]
    assert rows == 1
    again = ingest_file(bow_store, path)["results"][-1]
    assert again["outcome"] == "already_ingested" and again["previous"] == "previously_retired"


def test_stale_near_duplicate_log_row_is_rechecked(bow_store: MemoryStore, monkeypatch) -> None:
    old, new = CHANGES[0]
    bow_store.remember(old, "fact", "abacus")
    # Simulate the old rule: the pair was logged as near_duplicate and never stored.
    from recallkeeper_mcp import ingest as ing

    monkeypatch.setattr(ing, "value_change", lambda a, b: [])
    it = item(new, "j:9")
    assert one(bow_store, it)["outcome"] == "near_duplicate"
    monkeypatch.undo()
    monkeypatch.setattr("recallkeeper_mcp.ingest.NEAR_DUPLICATE_COSINE", 0.85)
    res = one(bow_store, it)
    assert res["outcome"] == "imported" and res["value_change"]
    assert one(bow_store, it)["outcome"] == "already_ingested"


def test_dry_run_matches_real_run(bow_store: MemoryStore) -> None:
    old, new = CHANGES[1]
    bow_store.remember(old, "fact", "abacus")
    retired = bow_store.remember("Retired fact about the garage door code box", "fact", "abacus")
    bow_store.forget(retired, "wrong", "abacus")
    items = [
        item(new, "j:1"),
        item(old, "j:2"),
        item("Retired fact about the garage door code box", "j:3"),
        item("Brand new unrelated sentence about turtles", "j:4"),
        item(old, "j:5", created_at="2026-11-17"),
    ]
    dry = bow_store.ingest(items, dry_run=True)
    real = bow_store.ingest(items)
    norm = {"would_import": "imported"}
    for d, r in zip(dry["results"], real["results"]):
        assert norm.get(d["outcome"], d["outcome"]) == r["outcome"]
        assert d.get("value_change") == r.get("value_change")
    assert {k: dry[k] for k in ("imported", "duplicate", "near_duplicate")} == {
        k: real[k] for k in ("imported", "duplicate", "near_duplicate")
    }


def test_dry_run_rejects_bad_created_at(bow_store: MemoryStore) -> None:
    res = one(bow_store, item("Some fact", "j:1", created_at="not a date"), dry_run=True)
    assert res["outcome"] == "error"


def test_restricted_client_never_sees_hidden_retired_or_change(bow_store: MemoryStore) -> None:
    hidden_old, hidden_new = CHANGES[0]
    hidden = bow_store.remember(hidden_old, "fact", "juno", sensitivity="medical")
    gone = bow_store.remember("Medical retired fact about the pharmacy refill", "fact", "juno",
                              sensitivity="medical")
    bow_store.forget(gone, "wrong", "juno")
    for dry in (True, False):
        r1 = one(bow_store, item(hidden_new, "j:1", bot="claude-code"), dry_run=dry, client_id="claude-code")
        r2 = one(bow_store, item("Medical retired fact about the pharmacy refill", "j:2", bot="claude-code"),
                 dry_run=dry, client_id="claude-code")
        for r in (r1, r2):
            assert r["outcome"] in ("would_import", "imported")
            assert "value_change" not in r and "previously_retired" not in json.dumps(r)
            assert hidden not in json.dumps(r) and gone not in json.dumps(r)
