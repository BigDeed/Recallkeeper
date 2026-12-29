"""Store write and report paths respect the calling client's visibility.

A token client other than fleet must not learn that a row it may not see exists: not through
a duplicate id, a supersede, a sensitivity change, ingest results, entity or stats reports, or
the review queue. Rows it may not see fail exactly like missing rows.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path

import pytest

from recallkeeper_mcp.client_policy import FLEET_DEFAULT, ClientPolicy, install_policies
from recallkeeper_mcp.ingest import find_near_duplicate
from recallkeeper_mcp.secrets_guard import SecretFound, find_secret
from recallkeeper_mcp.store import MemoryStore
from tests.test_audit import BowEmbeddings

# A 16-digit chat id that passes the Luhn check, so the card pattern would flag it.
LUHN_CHAT_ID = "1234567812345670"
KEY_REF = "https://hooks.example.com/in?key=sk-abcdefghijklmnopqrstuvwxyz123456"


def _policy(client_id: str, bots: list[str], sens: tuple[str, ...] = ()) -> ClientPolicy:
    # Built from the fleet default so a field added to ClientPolicy later does not break this.
    return dataclasses.replace(
        FLEET_DEFAULT,
        client_id=client_id,
        allowed_bots=frozenset(bots),
        owner_words=False,
        sensitivity_read=frozenset(sens),
    )


@pytest.fixture(autouse=True)
def _policies(_install_token_policies: None) -> None:
    install_policies(
        {
            "fleet": FLEET_DEFAULT,
            "claude-code": _policy("claude-code", ["claude-code"]),
            "helper": _policy("helper", ["juno"]),
            "medreader": _policy("medreader", ["juno"], ("medical",)),
            "medcooper": _policy("medcooper", ["pike"], ("medical",)),
        }
    )


@pytest.fixture
def bow_store(tmp_path: Path) -> MemoryStore:
    mem = MemoryStore(tmp_path / "vis.db", BowEmbeddings(model_name="bow", enabled=True, _model=None))
    yield mem
    mem.close()


def _row(store: MemoryStore, memory_id: str) -> dict:
    return dict(store._conn.execute("SELECT * FROM memories WHERE id = ?", (memory_id,)).fetchone())


def _count(store: MemoryStore) -> int:
    return store._conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]


def _same_error(hidden: pytest.ExceptionInfo, hidden_id: str, missing: pytest.ExceptionInfo) -> bool:
    return str(hidden.value).replace(hidden_id, "X") == str(missing.value).replace("no-such-id", "X")


# ------------------------------------------------------------------ set_sensitivity


def test_restricted_client_cannot_declassify(store: MemoryStore) -> None:
    own_med = store.remember("Jonah pediatrician is Meadowlark", "fact", "juno")
    plain = store.remember("Jonah likes the red cup", "fact", "juno")
    with pytest.raises(ValueError, match="may only change sensitivity"):
        store.set_sensitivity(own_med, "normal", "juno", client_id="helper")
    with pytest.raises(ValueError, match="may only change sensitivity"):
        store.set_sensitivity(plain, "id", "juno", client_id="helper")
    assert _row(store, own_med)["sensitivity"] == "medical"
    assert _row(store, plain)["sensitivity"] == "normal"
    # A client cleared for medical may move rows between normal and medical.
    out = store.set_sensitivity(own_med, "normal", "juno", client_id="medreader")
    assert out["previous"] == "medical" and _row(store, own_med)["sensitivity"] == "normal"
    with pytest.raises(ValueError, match="may only change sensitivity"):
        store.set_sensitivity(own_med, "id", "juno", client_id="medreader")


def test_set_sensitivity_on_hidden_row_looks_missing(store: MemoryStore) -> None:
    hidden = store.remember("Remy allergy plan is in the binder", "fact", "quartermaster")
    with pytest.raises(ValueError, match="Memory not found") as on_hidden:
        store.set_sensitivity(hidden, "normal", "juno", client_id="helper")
    with pytest.raises(ValueError, match="Memory not found") as on_missing:
        store.set_sensitivity("no-such-id", "normal", "juno", client_id="helper")
    assert _same_error(on_hidden, hidden, on_missing)
    assert _row(store, hidden)["sensitivity"] == "medical"
    # Fleet keeps its behavior.
    assert store.set_sensitivity(hidden, "normal", "juno")["previous"] == "medical"


# ------------------------------------------------------------------ supersede


def test_supersede_of_hidden_row_fails_and_row_stays_active(store: MemoryStore) -> None:
    hidden = store.remember("Remy allergy plan is in the binder", "fact", "quartermaster")
    before = _count(store)
    with pytest.raises(ValueError, match="Memory not found") as on_hidden:
        store.remember(
            "Remy allergy plan moved", "fact", "juno", supersedes_id=hidden, client_id="helper"
        )
    with pytest.raises(ValueError, match="Memory not found") as on_missing:
        store.remember(
            "Remy allergy plan moved", "fact", "juno", supersedes_id="no-such-id", client_id="helper"
        )
    assert _same_error(on_hidden, hidden, on_missing)
    # The duplicate branch takes the same check.
    visible = store.remember("Juno keeps the binder in the kitchen", "fact", "juno")
    with pytest.raises(ValueError, match="Memory not found"):
        store.remember(
            "juno keeps the binder in the kitchen", "fact", "juno",
            supersedes_id=hidden, client_id="helper",
        )
    with pytest.raises(ValueError, match="Memory not found"):
        store.supersede_detailed(hidden, "Remy allergy plan moved", "juno", client_id="helper")
    assert _row(store, hidden)["superseded_by"] is None
    assert _row(store, visible)["superseded_by"] is None
    assert _count(store) == before + 1
    # Fleet juno is privileged and may still supersede it.
    new = store.supersede(hidden, "Remy allergy plan moved to the drawer", "juno")
    assert _row(store, hidden)["superseded_by"] == new


def test_supersede_passes_client_policy_through(store: MemoryStore) -> None:
    med = store.remember("Jonah pediatrician is Meadowlark", "fact", "juno")
    # pike may not see juno's medical row under fleet rules, but this client may read medical.
    out = store.supersede_detailed(
        med, "Jonah pediatrician is Valley Kids", "pike", client_id="medcooper"
    )
    assert _row(store, med)["superseded_by"] == out["id"]
    assert _row(store, out["id"])["sensitivity"] == "medical"


# ------------------------------------------------------------------ remember dedupe


def test_identical_text_to_hidden_row_gets_own_row(store: MemoryStore) -> None:
    hidden = store.remember("Jonah pediatrician is Meadowlark", "fact", "juno")
    out = store.remember_detailed(
        "jonah pediatrician is  Meadowlark", "fact", "claude-code",
        entities=["ex7"], client_id="claude-code",
    )
    assert out["duplicate"] is False and out["id"] != hidden
    assert hidden not in json.dumps(out)
    assert _row(store, out["id"])["source_bot"] == "claude-code"
    assert "ex7" not in store.entities_of(hidden)
    assert _row(store, hidden)["superseded_by"] is None
    # Writing again now dedupes onto the caller's own row.
    again = store.remember_detailed(
        "Jonah pediatrician is Meadowlark", "fact", "claude-code", client_id="claude-code"
    )
    assert again["duplicate"] is True and again["id"] == out["id"]


def test_hidden_note_is_not_upgraded_or_named(store: MemoryStore) -> None:
    note = store.remember_detailed("Remy dentist visits stay on Tuesdays", "rule", "juno")
    assert note["kind"] == "note" and note["sensitivity"] == "medical"
    out = store.remember_detailed(
        "Remy dentist visits stay on Tuesdays", "fact", "claude-code", client_id="claude-code"
    )
    assert out["id"] != note["id"] and out["duplicate"] is False
    assert _row(store, note["id"])["superseded_by"] is None


def test_restricted_client_still_dedupes_and_upgrades_own_rows(store: MemoryStore) -> None:
    shared = store.remember("Soccer practice moved to Tuesday", "fact", "juno")
    dup = store.remember_detailed(
        "soccer practice moved to tuesday", "fact", "claude-code", client_id="claude-code"
    )
    assert dup["duplicate"] is True and dup["id"] == shared
    note = store.remember_detailed("Claude prefers short commits", "rule", "claude-code",
                                   client_id="claude-code")
    assert note["kind"] == "note"
    up = store.remember_detailed("Claude prefers short commits", "preference", "claude-code",
                                 client_id="claude-code")
    assert up["id"] != note["id"] and _row(store, note["id"])["superseded_by"] == up["id"]


def test_fleet_dedupe_unchanged(store: MemoryStore) -> None:
    plain = store.remember("Soccer practice moved to Tuesday", "fact", "juno")
    assert store.remember_detailed("soccer practice moved to tuesday", "fact", "pike")["id"] == plain
    med = store.remember("Jonah pediatrician is Meadowlark", "fact", "juno")
    out = store.remember_detailed("Jonah pediatrician is Meadowlark", "fact", "quartermaster")
    assert out["duplicate"] is True and out["id"] == med


def test_fleet_note_upgrade_unchanged(store: MemoryStore) -> None:
    first = store.remember_detailed("Pay HOA by the 5th", "rule", "juno")
    second = store.remember_detailed(
        "pay hoa by the 5th", "rule", "juno", provenance="owner_words", source_ref="chat:x"
    )
    assert second["kind"] == "rule" and second["id"] != first["id"]
    assert _row(store, first["id"])["superseded_by"] == second["id"]


# ------------------------------------------------------------------ ingest


def _item(text: str, ref: str, bot: str) -> dict:
    return {"content": text, "source_ref": ref, "source_bot": bot}


def test_ingest_does_not_reveal_hidden_exact_match(store: MemoryStore) -> None:
    hidden = store.ingest([_item("Jonah pediatrician is Meadowlark", "j:1", "juno")])
    hidden_id = hidden["results"][0]["id"]
    item = _item("Jonah pediatrician is Meadowlark", "j:2", "claude-code")
    dry = store.ingest([item], dry_run=True, client_id="claude-code")
    assert dry["results"][0]["outcome"] == "would_import" and dry["duplicate"] == 0
    assert hidden_id not in json.dumps(dry)
    real = store.ingest([item], client_id="claude-code")
    assert real["results"][0]["outcome"] == "imported"
    assert real["results"][0]["id"] != hidden_id and hidden_id not in json.dumps(real)
    # Fleet still sees the exact duplicate.
    fleet = store.ingest([_item("Jonah pediatrician is Meadowlark", "j:3", "juno")], dry_run=True)
    assert fleet["results"][0]["outcome"] == "duplicate"


def _shape(res: dict) -> dict:
    """An ingest result without the fields that differ per item anyway."""
    return {k: v for k, v in res.items() if k not in ("index", "source_ref", "id")}


def test_ingest_hidden_prior_looks_like_a_wrong_guess(store: MemoryStore) -> None:
    first = store.ingest([_item("Jonah pediatrician is Meadowlark", "j:1", "juno")])
    hidden_id = first["results"][0]["id"]
    # Fleet re-sending its own item is still a no-op.
    fleet = store.ingest([_item("Jonah pediatrician is Meadowlark", "j:1", "juno")])
    assert fleet["results"][0]["outcome"] == "already_ingested"
    assert fleet["results"][0]["id"] == hidden_id
    # A restricted client guessing that exact item gets what a wrong guess gets.
    right = _item("Jonah pediatrician is Meadowlark", "j:1", "claude-code")
    wrong = _item("Jonah pediatrician is Oakwood", "j:1", "claude-code")
    dry = store.ingest([right, wrong], dry_run=True, client_id="claude-code")
    assert [r["outcome"] for r in dry["results"]] == ["would_import", "would_import"]
    assert _shape(dry["results"][0]) == _shape(dry["results"][1])
    assert {k: v for k, v in dry.items() if k != "results"}["already_ingested"] == 0
    assert hidden_id not in json.dumps(dry)
    got_right = store.ingest([right], client_id="claude-code")
    got_wrong = store.ingest([wrong], client_id="claude-code")
    assert {k: v for k, v in got_right.items() if k != "results"} == {
        k: v for k, v in got_wrong.items() if k != "results"
    }
    for res in (got_right["results"][0], got_wrong["results"][0]):
        assert res["outcome"] == "imported" and res["id"] != hidden_id
        assert _row(store, res["id"])["source_bot"] == "claude-code"
    assert _shape(got_right["results"][0]) == _shape(got_wrong["results"][0])
    assert _row(store, hidden_id)["superseded_by"] is None
    # The caller's own item is not dropped: re-sending it now points at the caller's row.
    again = store.ingest([right], client_id="claude-code")["results"][0]
    assert again["outcome"] == "already_ingested" and again["id"] == got_right["results"][0]["id"]


def test_near_duplicate_ignores_hidden_rows(
    bow_store: MemoryStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("recallkeeper_mcp.ingest.NEAR_DUPLICATE_COSINE", 0.85)
    text = "Jonah pediatrician visit is at the Meadowlark clinic on the first Monday of every month"
    hidden = bow_store.remember(text, "fact", "juno")
    close = text + " today"
    assert find_near_duplicate(bow_store, close, "juno", "fleet")[0] == hidden
    assert find_near_duplicate(bow_store, close, "claude-code", "claude-code") is None
    fleet = bow_store.ingest([_item(close, "j:6", "juno")], dry_run=True)
    assert fleet["results"][0]["outcome"] == "near_duplicate"
    assert fleet["results"][0]["id"] == hidden
    dry = bow_store.ingest([_item(close, "j:5", "claude-code")], dry_run=True, client_id="claude-code")
    assert dry["results"][0]["outcome"] == "would_import" and hidden not in json.dumps(dry)
    real = bow_store.ingest([_item(close, "j:5", "claude-code")], client_id="claude-code")
    assert real["results"][0]["outcome"] == "imported" and hidden not in json.dumps(real)


# ------------------------------------------------------------------ entity and stats reports


@pytest.fixture
def entity_rows(store: MemoryStore) -> dict[str, str]:
    return {
        "hidden": store.remember("Dr Moss prescribed amoxicillin for Jonah", "fact", "juno"),
        "visible": store.remember("Moss Park has a new playground", "fact", "claude-code"),
    }


def _links(store: MemoryStore, entity_id: str) -> set[str]:
    return {
        r[0]
        for r in store._conn.execute(
            "SELECT memory_id FROM memory_entities WHERE entity_id = ?", (entity_id,)
        )
    }


def test_add_entity_and_list_entities_count_visible_rows(
    store: MemoryStore, entity_rows: dict[str, str]
) -> None:
    out = store.add_entity("Moss", "person", viewer="claude-code", client_id="claude-code")
    # A restricted client creates the entity and links only the rows it may read: linking a
    # hidden medical row would let it change what a privileged viewer sees.
    assert out["linked"] == 1
    assert _links(store, "moss") == {entity_rows["visible"]}
    restricted = {e["id"]: e["memories"] for e in store.list_entities("claude-code", "claude-code")}
    fleet = {e["id"]: e["memories"] for e in store.list_entities()}
    assert restricted["moss"] == 1 and fleet["moss"] == 1
    # An entity whose only memory is hidden must not be named at all: listing it with a count
    # of 0 still tells a restricted client that the person or thing exists.
    assert fleet["jonah"] == 1
    assert "jonah" not in restricted
    # Fleet still links every matching row, including the hidden one.
    assert store.add_entity("Meadowlark Moss", "thing", ["prescribed"])["linked"] == 1


def test_update_entity_report_drops_hidden_ids(
    store: MemoryStore, entity_rows: dict[str, str]
) -> None:
    hidden, visible = entity_rows["hidden"], entity_rows["visible"]
    store.add_entity("Pharmacy", "thing")
    seed = store.remember("Walk to the pharmacy", "fact", "claude-code", entities=["pharmacy"])
    change = {"add_aliases": ["amoxicillin", "playground"]}
    fleet = store.update_entity("pharmacy", dry_run=True, **change)
    assert fleet["links_added_count"] == 2 and fleet["affected_memory_ids"] == sorted([hidden, visible])
    dry = store.update_entity(
        "pharmacy", dry_run=True, viewer="claude-code", client_id="claude-code", **change
    )
    live = store.update_entity("pharmacy", viewer="claude-code", client_id="claude-code", **change)
    for out in (dry, live):
        assert out["links_added"] == [{"memory_id": visible, "entity_id": "pharmacy"}]
        assert out["links_added_count"] == 1 and out["affected_memory_ids"] == [visible]
        assert hidden not in json.dumps(out)
    # The hidden row was never relinked by the restricted client; the visible one was.
    assert _links(store, "pharmacy") == {seed, visible}
    removed = store.update_entity(
        "pharmacy", remove_aliases=["amoxicillin", "playground"],
        viewer="claude-code", client_id="claude-code",
    )
    assert removed["links_removed"] == [{"memory_id": visible, "entity_id": "pharmacy"}]
    assert removed["links_removed_count"] == 1 and hidden not in json.dumps(removed)
    assert _links(store, "pharmacy") == {seed}


def test_stats_count_only_visible_rows(store: MemoryStore, entity_rows: dict[str, str]) -> None:
    fleet = store.stats()
    restricted = store.stats(viewer="claude-code", client_id="claude-code")
    assert fleet["by_sensitivity"] == {"medical": 1, "normal": 1}
    assert fleet["by_bot"] == {"juno": 1, "claude-code": 1}
    assert restricted["by_sensitivity"] == {"normal": 1}
    assert restricted["by_bot"] == {"claude-code": 1}
    assert restricted["by_kind"] == {"fact": 1}
    total_links = store._conn.execute("SELECT COUNT(*) FROM memory_entities").fetchone()[0]
    own_links = len(store.entities_of(entity_rows["visible"]))
    assert fleet["entity_links"] == total_links
    assert restricted["entity_links"] == own_links < total_links


# ------------------------------------------------------------------ review queue


def _series_flag(store: MemoryStore) -> tuple[int, str]:
    """A stale_series flag whose older entries are normal but whose newest entry is medical."""
    for day, text in (("01", "Jonah log 1: slept well"), ("02", "Jonah log 2: ate well")):
        store.remember(text, "fact", "juno", subject="jonah log", created_at=f"2026-11-{day}T10:00:00+00:00")
    newest = store.remember(
        "Jonah log 3: pediatrician visit went fine", "fact", "juno", subject="jonah log",
        created_at="2026-11-03T10:00:00+00:00",
    )
    store.run_audit()
    flag = [f for f in store.review_queue(status="all", include_info=True, viewer="robin")["items"]
            if f["flag_type"] == "stale_series"]
    assert len(flag) == 1 and flag[0]["detail"]["newest_id"] == newest
    return flag[0]["id"], newest


def test_review_queue_hides_flag_naming_hidden_newest_id(store: MemoryStore) -> None:
    rid, _newest = _series_flag(store)
    restricted = store.review_queue(
        status="all", include_info=True, viewer="claude-code", client_id="claude-code"
    )
    assert rid not in [f["id"] for f in restricted["items"]]
    # A restricted client gets no count of the hidden flag either.
    assert restricted["hidden_restricted"] == 0 and restricted["counts"] == {}
    # The fleet token follows the same rule for a viewer that may not see the newest entry,
    # and keeps its hidden_restricted count.
    anon = store.review_queue(status="all", include_info=True)
    assert rid not in [f["id"] for f in anon["items"]] and anon["hidden_restricted"] >= 1


def test_resolve_review_on_hidden_flag_looks_missing(store: MemoryStore) -> None:
    rid, _newest = _series_flag(store)
    with pytest.raises(ValueError, match="No such review item") as on_hidden:
        store.resolve_review(rid, "dismissed", "", "claude-code", client_id="claude-code")
    with pytest.raises(ValueError, match="No such review item") as on_missing:
        store.resolve_review(99999, "dismissed", "", "claude-code", client_id="claude-code")
    assert str(on_hidden.value).replace(str(rid), "N") == str(on_missing.value).replace("99999", "N")
    status = store._conn.execute("SELECT status FROM pending_review WHERE id = ?", (rid,)).fetchone()[0]
    assert status == "pending"
    assert store.resolve_review(rid, "dismissed", "", "robin") == {"id": rid, "status": "dismissed"}


def test_review_flag_on_hidden_memory_by_policy(store: MemoryStore) -> None:
    store.remember("Remy pediatrician paperwork due 2020-01-01", "fact", "quartermaster")
    store.run_audit()
    items = store.review_queue(status="all", include_info=True, viewer="robin")["items"]
    rid = [f for f in items if f["flag_type"] == "stale_dated"][0]["id"]
    # helper acts as juno, but its policy does not include medical rows written by others.
    helper = store.review_queue(status="all", include_info=True, viewer="juno", client_id="helper")
    assert rid not in [f["id"] for f in helper["items"]]
    with pytest.raises(ValueError, match="No such review item"):
        store.resolve_review(rid, "resolved", "", "juno", client_id="helper")
    reader = store.review_queue(status="all", include_info=True, viewer="juno", client_id="medreader")
    assert rid in [f["id"] for f in reader["items"]]
    assert store.resolve_review(rid, "resolved", "", "juno", client_id="medreader")["status"] == "resolved"


def test_stale_series_detail_follows_newest_entry(store: MemoryStore) -> None:
    """When the newest entry of a series is replaced by a hidden row, the flag's detail names
    the new entry, so the flag is hidden from a client that may not see it."""
    for day, text in (("01", "Jonah log 1: slept well"), ("02", "Jonah log 2: ate well")):
        store.remember(text, "fact", "juno", subject="jonah log", created_at=f"2020-01-{day}T10:00:00+00:00")
    third = store.remember(
        "Jonah log 3: played outside", "fact", "juno", subject="jonah log",
        created_at="2020-01-03T10:00:00+00:00",
    )
    store.run_audit()

    def series(viewer: str | None, client_id: str = "fleet") -> list[dict]:
        items = store.review_queue(status="all", include_info=True, viewer=viewer, client_id=client_id)
        return [f for f in items["items"] if f["flag_type"] == "stale_series"]

    before = series("claude-code", "claude-code")
    assert len(before) == 1 and before[0]["detail"]["newest_id"] == third
    hidden = store.supersede(third, "Jonah log 3: pediatrician visit went fine", "juno")
    assert _row(store, hidden)["sensitivity"] == "medical"
    store.run_audit()
    after = series("robin")
    assert [f["id"] for f in after] == [before[0]["id"]]
    assert after[0]["detail"]["newest_id"] == hidden
    assert series("claude-code", "claude-code") == []


# ------------------------------------------------------------------ purged rows


def _stale_medical_flag(store: MemoryStore) -> tuple[str, int]:
    out = store.ingest([_item("Jonah pediatrician form due 2020-01-01", "j:9", "juno")])
    mid = out["results"][0]["id"]
    store.run_audit()
    items = store.review_queue(status="all", include_info=True, viewer="robin")["items"]
    flag = [f for f in items if f["flag_type"] == "stale_dated" and f["memory_ids"] == [mid]]
    assert len(flag) == 1 and "pediatrician" in flag[0]["summary"]
    return mid, flag[0]["id"]


def test_flag_naming_missing_row_fails_closed(store: MemoryStore) -> None:
    mid, rid = _stale_medical_flag(store)
    # A row deleted without the flag cleanup (for example by an older hard_purge).
    store._conn.execute("DELETE FROM memories WHERE id = ?", (mid,))
    store._conn.commit()
    restricted = store.review_queue(
        status="all", include_info=True, viewer="claude-code", client_id="claude-code"
    )
    assert restricted["items"] == [] and restricted["counts"] == {}
    assert "pediatrician" not in json.dumps(restricted)
    for viewer in (None, "amos"):
        fleet = store.review_queue(status="all", include_info=True, viewer=viewer)
        assert rid not in [f["id"] for f in fleet["items"]]
        assert "pediatrician" not in json.dumps(fleet["items"])
    privileged = store.review_queue(status="all", include_info=True, viewer="robin")
    assert rid in [f["id"] for f in privileged["items"]]
    for by, client_id in (("claude-code", "claude-code"), ("amos", "fleet")):
        with pytest.raises(ValueError, match="No such review item"):
            store.resolve_review(rid, "dismissed", "", by, client_id=client_id)
    # hard_purge also cleans up after a row that is already gone.
    assert store.hard_purge(mid) is False
    assert store._conn.execute("SELECT COUNT(*) FROM pending_review WHERE id = ?", (rid,)).fetchone()[0] == 0


def test_hard_purge_removes_flags_and_ingest_log(store: MemoryStore) -> None:
    mid, rid = _stale_medical_flag(store)
    for day, text in (("01", "Remy log 1: slept well"), ("02", "Remy log 2: ate well")):
        store.remember(text, "fact", "juno", subject="remy log", created_at=f"2020-01-{day}T10:00:00+00:00")
    newest = store.remember(
        "Remy log 3: dentist visit went fine", "fact", "juno", subject="remy log",
        created_at="2020-01-03T10:00:00+00:00",
    )
    keep = store.remember("Soccer signup due 2020-01-01", "fact", "juno")
    store.run_audit()
    by_type = {
        f["flag_type"]: f
        for f in store.review_queue(status="all", include_info=True, viewer="robin")["items"]
        if f["memory_ids"] == [keep] or f["flag_type"] == "stale_series"
    }
    assert by_type["stale_series"]["detail"]["newest_id"] == newest
    assert store._conn.execute("SELECT COUNT(*) FROM ingest_log WHERE memory_id = ?", (mid,)).fetchone()[0] == 1

    assert store.hard_purge(mid) is True
    assert store.hard_purge(newest) is True
    left = {r[0] for r in store._conn.execute("SELECT id FROM pending_review")}
    assert rid not in left and by_type["stale_series"]["id"] not in left
    assert by_type["stale_dated"]["id"] in left
    assert store._conn.execute("SELECT COUNT(*) FROM ingest_log WHERE memory_id = ?", (mid,)).fetchone()[0] == 0
    for kwargs in ({"viewer": "claude-code", "client_id": "claude-code"}, {}):
        queue = store.review_queue(status="all", include_info=True, **kwargs)
        assert [f["id"] for f in queue["items"]] == [by_type["stale_dated"]["id"]]
        assert "pediatrician" not in json.dumps(queue) and "dentist" not in json.dumps(queue)


# ------------------------------------------------------------------ counts cannot be probed


PROBES = ("9781653500", "9781653501", "9781653502", "9781653503")
HIDDEN_VALUE = "9781653501"


def _probe(tmp_path: Path, value: str) -> tuple[dict, dict]:
    """One probe: a restricted client writes a guess next to a hidden id row and runs the audit.

    Returns what the restricted client sees and the fleet audit totals.
    """
    emb = BowEmbeddings(model_name="bow", enabled=True, _model=None)
    store = MemoryStore(tmp_path / f"probe-{value}.db", emb)
    try:
        store.remember(f"Tessa Marlow Medicaid member id is {HIDDEN_VALUE}", "fact", "juno")
        wrote = store.remember_detailed(
            f"Tessa Marlow Medicaid member id is {value}", "fact", "claude-code", client_id="claude-code"
        )
        audit = store.run_audit(viewer="claude-code", client_id="claude-code")
        queue = store.review_queue(
            status="all", include_info=True, viewer="claude-code", client_id="claude-code"
        )
        stats = store.stats(viewer="claude-code", client_id="claude-code")
        fleet = store.run_audit()
    finally:
        store.close()
    for key in ("started_at", "finished_at"):
        queue["last_run"].pop(key)
    stats.pop("db_size_bytes")
    seen = {"remember": {k: v for k, v in wrote.items() if k != "id"}, "audit": audit,
            "queue": queue, "stats": stats}
    return seen, {"found": fleet["found"], "by_type": fleet["by_type"]}


def test_probe_writes_cannot_learn_hidden_value(tmp_path: Path) -> None:
    runs = {value: _probe(tmp_path, value) for value in PROBES}
    # Unscoped, the totals would tell the right guess apart: no conflict only for it.
    fleet = {value: json.dumps(f, sort_keys=True) for value, (_, f) in runs.items()}
    assert fleet[HIDDEN_VALUE] != fleet[PROBES[0]]
    assert len({fleet[v] for v in PROBES if v != HIDDEN_VALUE}) == 1
    # What the restricted client sees is the same for all four guesses.
    seen = {json.dumps(s, sort_keys=True, default=str) for s, _ in runs.values()}
    assert len(seen) == 1
    one = runs[PROBES[0]][0]
    assert (one["audit"]["found"], one["audit"]["new"], one["audit"]["by_type"]) == (0, 0, {})
    assert one["queue"]["counts"] == {} and one["queue"]["hidden_restricted"] == 0
    assert one["stats"]["pending_review"] == {}


# ------------------------------------------------------------------ source_ref


def test_numeric_chat_id_source_ref_is_accepted(store: MemoryStore) -> None:
    ref = f"chat:{LUHN_CHAT_ID}"
    assert find_secret(ref) == "card number"  # the card check alone would reject it
    assert find_secret(ref, cards=False) is None
    mid = store.remember("Robin asked for the weekly summary", "fact", "juno", source_ref=ref)
    assert _row(store, mid)["source_ref"] == ref
    new = store.supersede(mid, "Robin asked for a daily summary", "juno", source_ref=ref)
    assert _row(store, new)["source_ref"] == ref
    res = store.ingest([_item("Robin asked for a monthly summary", ref, "juno")])
    assert res["imported"] == 1 and res["error"] == 0


def test_secret_in_source_ref_is_rejected(store: MemoryStore) -> None:
    with pytest.raises(SecretFound):
        store.remember("Webhook fired", "fact", "juno", source_ref=KEY_REF)
    ok = store.remember("Webhook fired once", "fact", "juno")
    with pytest.raises(SecretFound):
        store.supersede(ok, "Webhook fired twice", "juno", source_ref=KEY_REF)
    for dry_run in (True, False):
        res = store.ingest([_item("Webhook fired again", KEY_REF, "juno")], dry_run=dry_run)
        assert res["error"] == 1 and "secret" in res["results"][0]["error"]
    # A duplicate outcome would write source_ref to ingest_log, so it is checked there too.
    res = store.ingest([_item("Webhook fired once", KEY_REF, "juno")])
    assert res["error"] == 1
    assert store._conn.execute("SELECT COUNT(*) FROM ingest_log").fetchone()[0] == 0
    assert _count(store) == 1


def test_source_ref_feeds_sensitivity(store: MemoryStore) -> None:
    out = store.remember_detailed("Notes from the call", "fact", "juno", source_ref="file:medical/jonah.md")
    assert out["sensitivity"] == "medical"
    plain = store.remember_detailed("Notes from the other call", "fact", "juno", source_ref="chat:42")
    assert plain["sensitivity"] == "normal"


def test_secrets_scan_reads_source_ref(store: MemoryStore, capsys: pytest.CaptureFixture[str]) -> None:
    from recallkeeper_mcp.cli import cmd_secrets_scan

    store.remember("Chat note one", "fact", "juno", source_ref=f"chat:{LUHN_CHAT_ID}")
    bad = store.remember("Chat note two", "fact", "juno", source_ref="chat:2")
    store._conn.execute("UPDATE memories SET source_ref = ? WHERE id = ?", (KEY_REF, bad))
    store._conn.commit()
    assert cmd_secrets_scan(argparse.Namespace()) == 1
    out = json.loads(capsys.readouterr().out)
    assert out["items"] == [{"id": bad, "looks_like": "API key"}]


# ------------------------------------------------------------------ entity metadata


@pytest.fixture
def described_store(tmp_path: Path) -> MemoryStore:
    """One entity whose only memory is medical, with the fact in its description."""
    mem = MemoryStore(tmp_path / "described.db", BowEmbeddings(model_name="bow", enabled=True, _model=None))
    mem.add_entity(
        "Penicillin", "thing", aliases=["penicillin allergy"],
        description="Owner is anaphylactic; EpiPen in the kitchen drawer",
    )
    mem.remember(
        "Allergy: penicillin causes anaphylaxis, EpiPen in kitchen",
        kind="fact", source_bot="juno", sensitivity="medical",
    )
    install_policies(
        {
            "fleet": FLEET_DEFAULT,
            "pike": _policy("pike", ["pike"]),
            "medcooper": _policy("medcooper", ["pike"], ("medical",)),
        }
    )
    yield mem
    mem.close()


def test_entity_metadata_is_hidden_when_every_memory_is_hidden(described_store: MemoryStore) -> None:
    # Fleet sees the entity and its description.
    fleet = {e["id"]: e for e in described_store.list_entities()}
    assert "penicillin" in fleet and "anaphylactic" in fleet["penicillin"]["description"]

    # A client that may not read the memory must not learn the entity exists at all.
    restricted = described_store.list_entities("pike", "pike")
    assert restricted == []
    assert "anaphylactic" not in json.dumps(restricted)


def test_about_a_hidden_entity_fails_like_a_missing_one(described_store: MemoryStore) -> None:
    with pytest.raises(ValueError) as hidden:
        described_store.about("penicillin", viewer="pike", client_id="pike")
    with pytest.raises(ValueError) as missing:
        described_store.about("does-not-exist", viewer="pike", client_id="pike")
    # Same sentence shape and no hidden detail, so the difference cannot be used to probe for
    # hidden entities. The message echoes the name the caller asked for, which they already know.
    assert str(hidden.value).startswith("Unknown entity ")
    assert str(missing.value).startswith("Unknown entity ")
    assert "anaphylactic" not in str(hidden.value)
    assert "Valid entities: " in str(hidden.value)


def test_unknown_entity_error_does_not_enumerate_hidden_entities(
    described_store: MemoryStore,
) -> None:
    with pytest.raises(ValueError) as exc:
        described_store.about("nope", viewer="pike", client_id="pike")
    assert "penicillin" not in str(exc.value)


def test_a_client_cleared_for_the_class_still_sees_the_entity(described_store: MemoryStore) -> None:
    visible = described_store.list_entities("juno", "medcooper")
    assert [e["id"] for e in visible] == ["penicillin"]
