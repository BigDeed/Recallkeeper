"""Routine updates: a newer memory that restates an item with only a new amount is no conflict."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

from recallkeeper_mcp.client_policy import FLEET_DEFAULT, install_policies
from recallkeeper_mcp.series import (
    amount_labels,
    is_later_update,
    is_routine_update,
    item_words,
    same_item,
    same_labelled_value_changed,
    value_labels,
    wording_similarity,
)
from recallkeeper_mcp.store import MemoryStore

from .test_audit import BowEmbeddings, flags


def row(
    content: str,
    kind: str = "fact",
    created_at: str = "2026-10-01T12:00:00+00:00",
    subject: str | None = None,
) -> dict:
    return {"content": content, "effective_kind": kind, "created_at": created_at, "subject": subject}


WATER_OLD = row("Alder water bill is $82 and is paid by autopay from checking.")
WATER_NEW = row(
    "Alder water bill is $91 and is paid by autopay from checking.",
    created_at="2026-11-02T12:00:00+00:00",
)


def test_item_words_drop_amounts_dates_and_ids() -> None:
    words = item_words("Alder water bill $82.50 due Nov 5th, 12% late fee, call (941) 555-0117")
    assert {"alder", "water", "bill", "due", "late", "fee", "call"} <= words
    assert not any(ch.isdigit() for w in words for ch in w)
    assert "nov" not in words and "5th" not in words


def test_wording_similarity_is_one_for_a_restated_item() -> None:
    jaccard, containment, shared = wording_similarity(WATER_OLD["content"], WATER_NEW["content"])
    assert jaccard == containment == 1.0 and shared >= 3


def test_routine_update_true_for_restated_amount() -> None:
    assert is_routine_update(WATER_OLD, WATER_NEW, ["money"], True)


@pytest.mark.parametrize("differs_on", [["money", "id"], ["percent"], ["money", "percent"], ["email"], []])
def test_only_money_makes_a_routine_update(differs_on: list[str]) -> None:
    assert not is_routine_update(WATER_OLD, WATER_NEW, differs_on, True)


def test_needs_a_shared_entity() -> None:
    assert not is_routine_update(WATER_OLD, WATER_NEW, ["money"], False)


@pytest.mark.parametrize("kind", ["rule", "decision", "preference"])
def test_governed_kinds_are_never_routine(kind: str) -> None:
    assert not is_routine_update({**WATER_OLD, "effective_kind": kind}, WATER_NEW, ["money"], True)
    assert not is_routine_update(WATER_OLD, {**WATER_NEW, "effective_kind": kind}, ["money"], True)


def test_notes_count_as_plain() -> None:
    assert is_routine_update(
        {**WATER_OLD, "effective_kind": "note"}, {**WATER_NEW, "effective_kind": "note"}, ["money"], True
    )


def test_same_day_without_dates_is_not_a_later_update() -> None:
    newer = {**WATER_NEW, "created_at": "2026-10-01T18:00:00+00:00"}
    assert not is_later_update(WATER_OLD, newer)
    assert not is_routine_update(WATER_OLD, newer, ["money"], True)


def test_different_named_dates_count_as_later_even_on_the_same_day() -> None:
    older = row("Alder water bill is $82 due 2026-10-05 paid by autopay from checking.")
    newer = row("Alder water bill is $91 due 2026-11-05 paid by autopay from checking.")
    assert is_later_update(older, newer)
    assert is_routine_update(older, newer, ["money"], True)


def test_same_named_date_on_the_same_day_is_not_an_update() -> None:
    older = row("Alder water bill is $82 due 2026-10-05 paid by autopay from checking.")
    newer = row("Alder water bill is $91 due 2026-10-05 paid by autopay from checking.")
    assert not is_later_update(older, newer)


def test_date_only_created_at_and_naive_timestamps_do_not_crash() -> None:
    older = {**WATER_OLD, "created_at": "2026-10-01"}
    newer = {**WATER_NEW, "created_at": "2026-11-02T08:00:00"}
    assert is_later_update(older, newer)


def test_unparseable_created_at_is_not_a_later_update() -> None:
    assert not is_later_update({**WATER_OLD, "created_at": "soon"}, {**WATER_NEW, "created_at": "later"})


def test_same_subject_is_the_same_item_when_the_labels_name_nothing() -> None:
    a = row("The total is $82.", subject="Alder water bill")
    b = row("Latest statement: the new total is $91 this cycle.", subject="alder water bill")
    assert same_item(a, b)


def test_same_subject_does_not_merge_two_named_payments() -> None:
    a = row("Director role pays about $100 base for the Brookfield office.", subject="Jobs")
    b = row("Analyst role, base $157 at the Riverton office.", subject="Jobs")
    assert not same_item(a, b)


def test_different_wording_is_not_the_same_item() -> None:
    a = row("Alder water bill is $82 and is paid by autopay from checking.")
    b = row("Birch Ln electric service deposit was $140 and was refunded to the savings account.")
    assert not same_item(a, b)


def test_one_word_label_that_is_equal_counts_as_the_same_item() -> None:
    assert same_item(row("Water is $82."), row("Water is $91."))


def test_different_one_word_labels_are_not_the_same_item() -> None:
    assert not same_item(row("Water is $82."), row("Gas is $91."))


# ------------------------------------------------------------------ audit integration


@pytest.fixture
def bow_store(tmp_path: Path) -> MemoryStore:
    emb = BowEmbeddings(model_name="bow", enabled=True, _model=None)
    mem = MemoryStore(tmp_path / "series.db", emb)
    yield mem
    mem.close()


def conflicts(store: MemoryStore) -> list[dict]:
    return [f for f in flags(store) if f["flag_type"] == "conflict"]


def test_audit_skips_a_routine_update_and_counts_it(bow_store: MemoryStore) -> None:
    bow_store.remember(
        WATER_OLD["content"], "fact", "otto", created_at="2026-10-01T12:00:00+00:00"
    )
    bow_store.remember(
        WATER_NEW["content"], "fact", "juno", created_at="2026-11-02T12:00:00+00:00"
    )
    run = bow_store.run_audit()
    assert conflicts(bow_store) == []
    assert run["routine_updates"] == 1
    assert run["found"] == run["new"] == 0 or "conflict" not in run["by_type"]


def test_audit_still_flags_the_same_pair_written_on_one_day(bow_store: MemoryStore) -> None:
    bow_store.remember(WATER_OLD["content"], "fact", "otto", created_at="2026-10-01T09:00:00+00:00")
    bow_store.remember(WATER_NEW["content"], "fact", "juno", created_at="2026-10-01T10:00:00+00:00")
    run = bow_store.run_audit()
    assert len(conflicts(bow_store)) == 1
    assert run["routine_updates"] == 0


def test_audit_still_flags_money_and_id_together(bow_store: MemoryStore) -> None:
    bow_store.remember(
        "Alder water bill invoice 12345678 is $82 and is paid by autopay from checking.",
        "fact", "otto", created_at="2026-10-01T12:00:00+00:00",
    )
    bow_store.remember(
        "Alder water bill invoice 87654321 is $91 and is paid by autopay from checking.",
        "fact", "juno", created_at="2026-11-02T12:00:00+00:00",
    )
    run = bow_store.run_audit()
    found = conflicts(bow_store)
    assert len(found) == 1 and set(found[0]["detail"]["differs_on"]) == {"id", "money"}
    assert run["routine_updates"] == 0


def test_audit_still_flags_a_changed_decision(bow_store: MemoryStore) -> None:
    for text, when in (
        ("Robin decided the Alder water bill budget is $82 paid by autopay from checking.", "2026-10-01"),
        # The same day: on a later day the owner's newer words replace the older decision with
        # no card (test_owner_updates.py).
        ("Robin decided the Alder water bill budget is $91 paid by autopay from checking.", "2026-10-01T18"),
    ):
        bow_store.remember(
            text, "decision", "the-curator", provenance="owner_words", source_ref="c:1",
            created_at=when + ("" if "T" in when else "T12") + ":00:00+00:00",
        )
    bow_store.run_audit()
    found = conflicts(bow_store)
    assert len(found) == 1 and found[0]["severity"] == "high"


def test_old_flag_for_a_routine_update_goes_obsolete(bow_store: MemoryStore) -> None:
    older = bow_store.remember(WATER_OLD["content"], "fact", "otto", created_at="2026-10-01T09:00:00+00:00")
    bow_store.remember(WATER_NEW["content"], "fact", "juno", created_at="2026-10-01T10:00:00+00:00")
    bow_store.run_audit()
    assert len(conflicts(bow_store)) == 1
    # Rewriting the newer memory's date makes the pair a routine update on the next audit.
    bow_store._conn.execute(
        "UPDATE memories SET created_at = '2026-11-02T10:00:00+00:00' WHERE id != ?", (older,)
    )
    run = bow_store.run_audit()
    assert run["routine_updates"] == 1 and run["obsolete"] == 1
    assert bow_store.review_queue(status="obsolete", viewer="robin")["counts"].get("obsolete") == 1


def test_routine_update_count_hides_rows_the_caller_may_not_see(bow_store: MemoryStore) -> None:
    helper = dataclasses.replace(
        FLEET_DEFAULT,
        client_id="helper",
        allowed_bots=frozenset(["claude-code"]),
        owner_words=False,
        sensitivity_read=frozenset(),
    )
    install_policies({"fleet": FLEET_DEFAULT, "helper": helper})
    # A medical word makes both rows medical, which this client may not read.
    old = WATER_OLD["content"].replace("water bill", "doctor water bill")
    new = WATER_NEW["content"].replace("water bill", "doctor water bill")
    bow_store.remember(old, "fact", "juno", created_at="2026-10-01T12:00:00+00:00")
    bow_store.remember(new, "fact", "juno", created_at="2026-11-02T12:00:00+00:00")
    assert bow_store.run_audit(viewer="robin")["routine_updates"] == 1
    assert bow_store.run_audit(viewer="claude-code", client_id="helper")["routine_updates"] == 0


def test_audit_diagnostics_name_the_condition_that_failed(bow_store: MemoryStore) -> None:
    bow_store.remember(WATER_OLD["content"], "fact", "otto", created_at="2026-10-01T09:00:00+00:00")
    bow_store.remember(WATER_NEW["content"], "fact", "juno", created_at="2026-10-01T10:00:00+00:00")
    diag = bow_store.run_audit()["routine_diagnostics"]
    assert diag == {"money_only": 1, "fail:later": 1}


def test_audit_diagnostics_count_a_routine_update(bow_store: MemoryStore) -> None:
    bow_store.remember(WATER_OLD["content"], "fact", "otto", created_at="2026-10-01T12:00:00+00:00")
    bow_store.remember(WATER_NEW["content"], "fact", "juno", created_at="2026-11-02T12:00:00+00:00")
    assert bow_store.run_audit()["routine_diagnostics"] == {"money_only": 1, "routine": 1}


def test_audit_diagnostics_separate_other_value_types(bow_store: MemoryStore) -> None:
    bow_store.remember("Tessa Marlow email address is tessa.old@example.com", "fact", "otto")
    bow_store.remember("Tessa Marlow email address is tessa.new@example.com", "fact", "juno")
    assert bow_store.run_audit()["routine_diagnostics"] == {"other_types": 1}


def test_audit_diagnostics_are_for_the_fleet_client_only(bow_store: MemoryStore) -> None:
    helper = dataclasses.replace(
        FLEET_DEFAULT, client_id="helper", allowed_bots=frozenset(["claude-code"]),
        owner_words=False, sensitivity_read=frozenset(),
    )
    install_policies({"fleet": FLEET_DEFAULT, "helper": helper})
    bow_store.remember(WATER_OLD["content"], "fact", "otto", created_at="2026-10-01T12:00:00+00:00")
    bow_store.remember(WATER_NEW["content"], "fact", "juno", created_at="2026-11-02T12:00:00+00:00")
    assert bow_store.run_audit(viewer="claude-code", client_id="helper")["routine_diagnostics"] == {}


def test_item_near_miss_is_counted_by_wording_band(bow_store: MemoryStore) -> None:
    bow_store.remember(
        "Alder water bill is $82 paid by autopay from the checking account every month.",
        "fact", "otto", created_at="2026-10-01T12:00:00+00:00",
    )
    bow_store.remember(
        "Alder water bill is $91 paid by autopay from the checking account every month, "
        "plus a sewer surcharge and a late notice from the utility district office.",
        "fact", "juno", created_at="2026-11-02T12:00:00+00:00",
    )
    diag = bow_store.run_audit()["routine_diagnostics"]
    assert diag["money_only"] == 1
    assert diag.get("fail:item", 0) + diag.get("routine", 0) == 1


# ------------------------------------------------------------------ labelled amounts


def test_amount_labels_are_the_two_words_before_the_amount() -> None:
    labels = dict(
        amount_labels("Water bill is $82 and the garage door repair quote was $410 from Acme Doors.")
    )
    assert labels["$82"] == frozenset({"water", "bill"})
    assert labels["$410"] == frozenset({"repair", "quote"})


def test_same_labelled_amount_in_long_notes_is_the_same_item() -> None:
    older = "Water bill is $82 and the garage door repair quote was $410 from Acme Doors."
    newer = "Latest statement shows water bill $91 due soon; separately a roof inspection cost $250."
    assert same_labelled_value_changed(older, newer)
    assert is_routine_update(
        row(older), row(newer, created_at="2026-11-02T12:00:00+00:00"), ["money"], True
    )


def test_different_payments_with_generic_shared_words_are_not_one_item() -> None:
    assert not same_labelled_value_changed(
        "Mortgage monthly payment is $2410.", "Car monthly payment is $520."
    )
    assert not same_labelled_value_changed("The water bill is $82.", "The electric bill is $140.")


def test_same_value_under_one_label_is_no_change() -> None:
    assert not same_labelled_value_changed("The water bill is $82.", "The water bill is $82 again.")


def test_audit_demotes_two_different_items_under_one_topic_to_info(bow_store: MemoryStore) -> None:
    bow_store.remember(
        "Alder house utilities: water bill $82 monthly by autopay",
        "fact", "otto", created_at="2026-10-01T12:00:00+00:00",
    )
    bow_store.remember(
        "Alder house utilities: electric bill $140 monthly by autopay",
        "fact", "juno", created_at="2026-11-02T12:00:00+00:00",
    )
    run = bow_store.run_audit()
    found = conflicts(bow_store)
    assert len(found) == 1 and found[0]["severity"] == "info" and found[0]["detail"]["weak"] is True
    assert run["routine_diagnostics"]["weak_info"] == 1
    assert bow_store.review_queue(viewer="robin")["items"] == []  # info is hidden by default


def test_audit_keeps_the_same_labelled_amount_visible_when_written_on_one_day(
    bow_store: MemoryStore,
) -> None:
    bow_store.remember(
        "Alder house utilities: water bill $82 monthly by autopay",
        "fact", "otto", created_at="2026-10-01T09:00:00+00:00",
    )
    bow_store.remember(
        "Alder house utilities: water bill $91 monthly by autopay",
        "fact", "juno", created_at="2026-10-01T10:00:00+00:00",
    )
    bow_store.run_audit()
    found = conflicts(bow_store)
    assert len(found) == 1 and found[0]["severity"] == "medium"


def test_similar_wording_does_not_make_two_named_payments_one_item() -> None:
    assert not same_item(
        row("Alder house utilities: water bill $82 monthly by autopay"),
        row("Alder house utilities: electric bill $140 monthly by autopay"),
    )


def test_wording_still_decides_when_the_labels_name_nothing() -> None:
    older = row("Alder house utilities summary lists the total $82 monthly by autopay from checking")
    newer = row("Alder house utilities summary lists the total $91 monthly by autopay from checking")
    assert same_item(older, newer)


def test_labels_cover_percents_and_ids() -> None:
    kinds = {(k, v) for k, v, _ in value_labels("Loan rate 6.5% and invoice 1234567890 cost $82")}
    assert kinds == {("percent", "6.5%"), ("id", "1234567890"), ("money", "$82")}


def test_audit_demotes_two_different_percents_to_info(bow_store: MemoryStore) -> None:
    bow_store.remember(
        "Alder house bill: loan rate 6.5% fixed by autopay", "fact", "otto",
        created_at="2026-10-01T12:00:00+00:00",
    )
    bow_store.remember(
        "Alder house bill: late fee 5% fixed by autopay", "fact", "juno",
        created_at="2026-11-02T12:00:00+00:00",
    )
    run = bow_store.run_audit()
    found = conflicts(bow_store)
    assert len(found) == 1 and found[0]["severity"] == "info"
    assert run["routine_diagnostics"]["weak_info"] == 1


def test_audit_keeps_one_labelled_percent_that_changed(bow_store: MemoryStore) -> None:
    bow_store.remember(
        "Alder house bill: loan rate 6.5% fixed by autopay", "fact", "otto",
        created_at="2026-10-01T12:00:00+00:00",
    )
    bow_store.remember(
        "Alder house bill: loan rate 6.25% fixed by autopay", "fact", "juno",
        created_at="2026-11-02T12:00:00+00:00",
    )
    bow_store.run_audit()
    found = conflicts(bow_store)
    assert len(found) == 1 and found[0]["severity"] == "medium"
