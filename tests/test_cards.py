"""Review cards: plain-word cards built from the audit's flags, and the one-step answer."""

from __future__ import annotations

import dataclasses
import json
from datetime import date
from itertools import combinations
from pathlib import Path

import pytest

from recallkeeper_mcp import cards as cards_mod
from recallkeeper_mcp.audit import _fingerprint, run_audit
from recallkeeper_mcp.client_policy import FLEET_DEFAULT, install_policies
from recallkeeper_mcp.config import Settings
from recallkeeper_mcp.policy_enforcement import policy_test_override
from recallkeeper_mcp.server import create_mcp_server
from recallkeeper_mcp.store import MemoryStore

from .test_audit import BowEmbeddings, memories_snapshot

CARD_KEYS = {
    "card_id", "type", "topic", "headline", "question", "answers", "likely", "choices",
    "needs_text", "for_bot",
}
TESSA = "Tessa Marlow email address is tessa.{}@example.com"
REMY = "Remy Marlow phone number is 941-301-92{}"


@pytest.fixture
def bow_store(tmp_path: Path) -> MemoryStore:
    emb = BowEmbeddings(model_name="bow", enabled=True, _model=None)
    mem = MemoryStore(tmp_path / "cards.db", emb)
    yield mem
    mem.close()


def day(n: int) -> str:
    return f"2026-10-{n:02d}T12:00:00+00:00"


def cards(store: MemoryStore, **kw) -> list[dict]:
    kw.setdefault("viewer", "robin")
    kw.setdefault("limit", 50)
    return store.review_cards(**kw)["cards"]


def mem(store: MemoryStore, memory_id: str) -> dict:
    return dict(store._conn.execute("SELECT * FROM memories WHERE id = ?", (memory_id,)).fetchone())


def flag_rows(store: MemoryStore) -> list[dict]:
    return [dict(r) for r in store._conn.execute("SELECT * FROM pending_review ORDER BY id")]


def strings(value) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [s for k, v in value.items() if k not in ("card_id", "for_bot") for s in strings(v)]
    if isinstance(value, list):
        return [s for v in value for s in strings(v)]
    return []


def tessa_chain(store: MemoryStore, n: int = 4, bots=("otto", "juno", "abacus", "bram")) -> list[str]:
    ids = [
        store.remember(TESSA.format(f"v{i}"), "fact", bots[i % len(bots)], created_at=day(i + 1))
        for i in range(n)
    ]
    store.run_audit()
    return ids


def add_conflict(store: MemoryStore, a: str, b: str, differs: str = "phone", entity: str | None = "tessa") -> None:
    """A conflict flag between exactly these two memories, as the audit would write it."""
    with store._write_transaction():
        store._conn.execute(
            "INSERT INTO pending_review (fingerprint, flag_type, severity, entity_id, memory_ids, "
            "summary, detail, status, created_at, last_seen_at) "
            "VALUES (?, 'conflict', 'medium', ?, ?, 'test', ?, 'pending', ?, ?)",
            (
                _fingerprint("conflict", [a, b]), entity, json.dumps([a, b]),
                json.dumps({"differs_on": [differs]}), day(20), day(20),
            ),
        )


def plain_rows(store: MemoryStore, n: int) -> list[str]:
    return [
        store.remember(f"Tessa Marlow contact detail number {i}", "fact", "juno", created_at=day(i + 1))
        for i in range(n)
    ]


def card_members(card: dict, ids: list[str]) -> set[str]:
    """Which of these memories a conflict card is about (matched through its card_id)."""
    for size in range(2, len(ids) + 1):
        for combo in combinations(ids, size):
            if cards_mod.card_id_for("conflict", list(combo)) == card["card_id"]:
                return set(combo)
    raise AssertionError("card not made from these memories")


# ------------------------------------------------------------------ grouping


def test_four_memories_flagged_pairwise_give_one_card(bow_store: MemoryStore) -> None:
    ids = tessa_chain(bow_store)
    pending = [f for f in flag_rows(bow_store) if f["flag_type"] == "conflict"]
    assert len(pending) == 6
    out = bow_store.review_cards(viewer="robin")
    assert out["pending_cards"] == 1 and len(out["cards"]) == 1
    card = out["cards"][0]
    assert set(card) == CARD_KEYS
    assert card["type"] == "conflict" and card["topic"] == "Tessa Marlow"
    assert [a["number"] for a in card["answers"]] == [1, 2, 3, 4]
    assert [a["said_by"] for a in card["answers"]] == ["Otto", "Juno", "Abacus", "Bram"]
    assert card["answers"][0]["when"] == "Oct 1, 2026"
    assert card["answers"][0]["source"] == "a bot's note"
    assert "tessa.v0@example.com" in card["answers"][0]["text"]
    assert card["card_id"] == cards_mod.card_id_for("conflict", ids)
    assert len(card["card_id"]) == 13 and card["card_id"].startswith("c")
    keys = [c["key"] for c in card["choices"]]
    assert keys == ["pick_1", "pick_2", "pick_3", "pick_4", "keep_all", "replace"]
    assert card["needs_text"] == ["replace"]
    assert "email address" in card["headline"]


def test_chain_gives_two_cards_and_a_pick_never_touches_the_far_end(store: MemoryStore) -> None:
    a, b, c = plain_rows(store, 3)
    add_conflict(store, a, b, "phone")
    add_conflict(store, b, c, "email")
    found = cards(store)
    assert sorted(card_members(x, [a, b, c]) for x in found) == sorted([{a, b}, {b, c}])
    ab = [x for x in found if card_members(x, [a, b, c]) == {a, b}][0]
    assert "phone number" in ab["headline"] and "email" not in ab["headline"]
    store.answer_card(ab["card_id"], "pick_1", "robin")  # answer 1 is a (the older one)
    assert mem(store, b)["superseded_by"] == a
    assert mem(store, c)["superseded_by"] is None and mem(store, c)["forgotten_at"] is None
    # b is no longer current, so the b-c card drops out (the next audit makes its flag obsolete).
    assert cards(store) == []


def test_four_memory_clique_stays_one_card(store: MemoryStore) -> None:
    ids = plain_rows(store, 4)
    for x, y in combinations(ids, 2):
        add_conflict(store, x, y)
    found = cards(store)
    assert len(found) == 1 and len(found[0]["answers"]) == 4
    assert found[0]["card_id"] == cards_mod.card_id_for("conflict", ids)


def test_four_memories_missing_one_flag_split_into_cliques(store: MemoryStore) -> None:
    a, b, c, d = plain_rows(store, 4)
    for x, y in ((a, b), (a, c), (a, d), (b, c), (b, d)):  # c and d never conflict
        add_conflict(store, x, y)
    groups = [card_members(x, [a, b, c, d]) for x in cards(store)]
    # The greedy split takes a three-memory clique first. Its flags are removed, and the two
    # flags left over share no flag between their far ends, so each is a two-memory card.
    assert sorted(len(g) for g in groups) == [2, 2, 3]
    assert all(not ({c, d} <= g) for g in groups)
    covered = {frozenset(p) for g in groups for p in combinations(sorted(g), 2)}
    assert covered == {frozenset(p) for p in ((a, b), (a, c), (a, d), (b, c), (b, d))}


def test_two_unrelated_pairs_give_two_cards(bow_store: MemoryStore) -> None:
    bow_store.remember(TESSA.format("old"), "fact", "otto", created_at=day(1))
    bow_store.remember(TESSA.format("new"), "fact", "juno", created_at=day(2))
    bow_store.remember(REMY.format("17"), "fact", "otto", created_at=day(3))
    bow_store.remember(REMY.format("18"), "fact", "juno", created_at=day(4))
    bow_store.run_audit()
    found = cards(bow_store)
    assert len(found) == 2
    assert {c["topic"] for c in found} == {"Tessa Marlow", "Remy Marlow"}
    assert len({c["card_id"] for c in found}) == 2
    remy = [c for c in found if c["topic"] == "Remy Marlow"][0]
    assert "phone number" in remy["headline"]


def test_a_memory_on_a_conflict_card_gets_no_second_card(bow_store: MemoryStore) -> None:
    for amount, hour in (("82", "09"), ("91", "10")):
        bow_store.remember(
            f"Alder water bill is ${amount} and is paid by autopay from checking.", "fact", "juno",
            subject="water bill", created_at=f"2026-10-01T{hour}:00:00+00:00",
        )
    bow_store.run_audit()
    assert {f["flag_type"] for f in flag_rows(bow_store)} == {"conflict", "stale_series"}
    out = bow_store.review_cards(viewer="robin")
    assert [c["type"] for c in out["cards"]] == ["conflict"] and out["pending_cards"] == 1
    bow_store.answer_card(out["cards"][0]["card_id"], "pick_2", "robin")
    # The series flag now names a replaced memory, so it never becomes a card.
    assert cards(bow_store) == []


def test_card_id_is_stable_across_runs_and_limit_applies(bow_store: MemoryStore) -> None:
    bow_store.remember(TESSA.format("old"), "fact", "otto", created_at=day(1))
    bow_store.remember(TESSA.format("new"), "fact", "juno", created_at=day(2))
    bow_store.remember(REMY.format("17"), "fact", "otto", created_at=day(3))
    bow_store.remember(REMY.format("18"), "fact", "juno", created_at=day(4))
    bow_store.run_audit()
    first = [c["card_id"] for c in cards(bow_store)]
    bow_store.run_audit()
    assert [c["card_id"] for c in cards(bow_store)] == first
    out = bow_store.review_cards(viewer="robin", limit=1)
    assert len(out["cards"]) == 1 and out["pending_cards"] == 2
    assert out["last_run"] is not None


def test_card_text_has_no_ids_or_flag_words(bow_store: MemoryStore) -> None:
    tessa_chain(bow_store)
    bow_store.import_jsonl_line({"content": "Never pay bills early", "kind": "rule", "source_bot": "otto"})
    bow_store.remember("Soccer signup due 2020-01-01 at the rec center", "fact", "juno")
    bow_store.run_audit()
    all_ids = [r["id"] for r in bow_store._conn.execute("SELECT id FROM memories")]
    rows = flag_rows(bow_store)
    found = cards(bow_store, include_info=True)
    assert {c["type"] for c in found} == {"conflict", "unverified_rule", "stale_dated"}
    for card in found:
        assert "card_id" in card["for_bot"]
        for text in strings(card):
            for mid in all_ids:
                assert mid[:8] not in text, text
            for r in rows:
                assert r["fingerprint"][:8] not in text, text
            low = text.lower()
            assert "flag" not in low and "card_id" not in low, text
            assert "—" not in text and "–" not in text, text
            assert "provenance" not in low and "fingerprint" not in low and "token" not in low, text
            assert card["card_id"] not in text, text


# ------------------------------------------------------------------ likely


def test_likely_is_the_newest_answer(bow_store: MemoryStore) -> None:
    tessa_chain(bow_store, n=3)
    likely = cards(bow_store)[0]["likely"]
    assert likely == {"number": 3, "reason": "Answer 3 is the newest."}


def test_likely_prefers_owner_words_over_a_newer_bot_note(bow_store: MemoryStore) -> None:
    bow_store.remember(TESSA.format("first"), "fact", "otto", created_at=day(1))
    bow_store.remember(TESSA.format("robin"), "fact", "robin", provenance="owner_words",
                       source_ref="chat:1", created_at=day(2))
    bow_store.remember(TESSA.format("bot"), "fact", "juno", created_at=day(3))
    bow_store.run_audit()
    card = cards(bow_store)[0]
    assert card["answers"][1]["source"] == "Robin's own words"
    assert card["likely"] == {
        "number": 2,
        "reason": "Answer 2 is in Robin's own words. The newer answers are not in Robin's own words.",
    }


def test_single_answer_cards_have_no_likely(bow_store: MemoryStore) -> None:
    bow_store.remember("Soccer signup due 2020-01-01 at the rec center", "fact", "juno")
    bow_store.run_audit()
    card = cards(bow_store)[0]
    assert card["type"] == "stale_dated" and card["likely"] is None


# ------------------------------------------------------------------ conflict answers


def test_pick_supersedes_the_others_and_resolves_every_flag(bow_store: MemoryStore) -> None:
    ids = tessa_chain(bow_store)
    card = cards(bow_store)[0]
    out = bow_store.answer_card(card["card_id"], "pick_2", "Juno", note="Robin said so")
    assert out == {
        "card_id": card["card_id"], "choice": "pick_2", "flags_closed": 6, "memories_replaced": 3,
        "summary": "Answer 2 is now the current note. The others are kept in history.",
    }
    assert mem(bow_store, ids[1])["superseded_by"] is None
    for other in (ids[0], ids[2], ids[3]):
        assert mem(bow_store, other)["superseded_by"] == ids[1]
    # The winning memory keeps its own provenance.
    assert mem(bow_store, ids[1])["provenance"] == "bot_inferred"
    for f in flag_rows(bow_store):
        assert f["status"] == "resolved" and f["resolved_by"] == "juno"
        assert f["resolution_note"] == "Card answer: pick_2. Robin said so"
    assert cards(bow_store) == []


def test_keep_all_dismisses_and_changes_no_memory(bow_store: MemoryStore) -> None:
    tessa_chain(bow_store, n=3)
    before = memories_snapshot(bow_store)
    card = cards(bow_store)[0]
    out = bow_store.answer_card(card["card_id"], "keep_all", "robin")
    assert out["flags_closed"] == 3 and out["memories_replaced"] == 0
    assert out["summary"] == "Nothing changed. Recallkeeper stops asking about these notes."
    assert memories_snapshot(bow_store) == before
    for f in flag_rows(bow_store):
        assert (f["status"], f["resolved_by"], f["resolution_note"]) == (
            "dismissed", "robin", "Card answer: keep_all.",
        )


def test_replace_stores_new_wording_that_supersedes_all(bow_store: MemoryStore) -> None:
    ids = tessa_chain(bow_store, n=3)
    card = cards(bow_store)[0]
    with bow_store._write_transaction():
        bow_store._conn.execute(
            "UPDATE memories SET subject = 'tessa email', tags = '[\"contact\"]' WHERE id = ?", (ids[2],)
        )
    new_text = TESSA.format("final")
    out = bow_store.answer_card(card["card_id"], "replace", "robin", new_text=new_text)
    assert out["memories_replaced"] == 3 and out["flags_closed"] == 3
    assert (out["stored_kind"], out["stored_provenance"]) == ("fact", "owner_words")
    new_id = mem(bow_store, ids[0])["superseded_by"]
    assert all(mem(bow_store, i)["superseded_by"] == new_id for i in ids)
    row = mem(bow_store, new_id)
    assert row["content"] == new_text and row["superseded_by"] is None
    assert (row["source_bot"], row["provenance"], row["kind"], row["note"]) == ("robin", "owner_words", "fact", 0)
    assert row["source_ref"] == "review card"
    assert row["subject"] == "tessa email" and json.loads(row["tags"]) == ["contact"]
    assert "tessa" in bow_store.entities_of(new_id)
    assert {f["status"] for f in flag_rows(bow_store)} == {"resolved"}


def test_replace_takes_the_union_of_tags_and_entities(store: MemoryStore) -> None:
    a = store.remember("Tessa Marlow pickup line is 941-555-0117", "fact", "juno", tags=["school"],
                       subject="pickup", created_at=day(1))
    b = store.remember("Remy Marlow pickup line is 941-555-0118", "fact", "otto", tags=["phone"],
                       created_at=day(2))
    add_conflict(store, a, b)
    card = cards(store)[0]
    store.answer_card(card["card_id"], "replace", "robin", new_text="The pickup line is 941-555-0119")
    row = mem(store, mem(store, a)["superseded_by"])
    assert set(json.loads(row["tags"])) == {"school", "phone"}
    assert row["subject"] == "pickup"  # the newest row that has a subject
    assert {"tessa", "remy"} <= set(store.entities_of(row["id"]))


def test_replace_over_a_mixed_card_keeps_the_higher_sensitivity(store: MemoryStore) -> None:
    a = store.remember(TESSA.format("a"), "fact", "otto", created_at=day(1))
    h = store.remember("Tessa Marlow doctor email address is tessa.h@example.com", "fact", "juno",
                       created_at=day(2))
    assert (mem(store, a)["sensitivity"], mem(store, h)["sensitivity"]) == ("normal", "medical")
    add_conflict(store, a, h, "email")
    card = cards(store)[0]
    store.answer_card(card["card_id"], "replace", "robin", new_text=TESSA.format("z"))
    assert mem(store, mem(store, a)["superseded_by"])["sensitivity"] == "medical"


def test_replace_with_the_text_of_a_card_memory(bow_store: MemoryStore) -> None:
    ids = tessa_chain(bow_store, n=3)
    card = cards(bow_store)[0]
    out = bow_store.answer_card(card["card_id"], "replace", "robin", new_text=TESSA.format("v1"))
    current = [i for i in ids if mem(bow_store, i)["superseded_by"] is None]
    assert current == []  # the owner_words copy outranks the bot row with the same text
    winner = mem(bow_store, ids[0])["superseded_by"]
    assert mem(bow_store, winner)["content"] == TESSA.format("v1")
    # All three card rows stopped being current: two superseded by the copy, one by the
    # same-text upgrade that the store made.
    assert out["memories_replaced"] == 3


def test_replace_with_wording_already_saved_changes_nothing(store: MemoryStore) -> None:
    text = "Soccer signup due 2026-11-18 at the rec center"
    mid = store.remember(text, "fact", "robin", provenance="owner_words", source_ref="chat:2")
    run_audit(store, today=date(2026, 11, 20))
    card = cards(store)[0]
    before, flags_before = memories_snapshot(store), flag_rows(store)
    with pytest.raises(ValueError, match="already saved"):
        store.answer_card(card["card_id"], "replace", "robin", new_text=text)
    assert memories_snapshot(store) == before and flag_rows(store) == flags_before
    assert mem(store, mid)["superseded_by"] is None


def test_replace_requires_text_and_rejects_secrets(bow_store: MemoryStore) -> None:
    tessa_chain(bow_store, n=2)
    card = cards(bow_store)[0]
    before = memories_snapshot(bow_store)
    with pytest.raises(ValueError, match="needs new_text"):
        bow_store.answer_card(card["card_id"], "replace", "robin")
    with pytest.raises(ValueError, match="needs new_text"):
        bow_store.answer_card(card["card_id"], "replace", "robin", new_text="   ")
    with pytest.raises(Exception, match="secret"):
        bow_store.answer_card(card["card_id"], "replace", "robin", new_text="password is hunter2hunter2")
    with pytest.raises(Exception, match="secret"):
        bow_store.answer_card(card["card_id"], "keep_all", "robin", note="password is hunter2hunter2")
    with pytest.raises(ValueError, match="only used with"):
        bow_store.answer_card(card["card_id"], "pick_1", "robin", new_text="Something else")
    with pytest.raises(ValueError, match="choice must be one of"):
        bow_store.answer_card(card["card_id"], "pick_9", "robin")
    with pytest.raises(ValueError, match="Valid ids"):
        bow_store.answer_card(card["card_id"], "keep_all", "mystery")
    assert memories_snapshot(bow_store) == before
    assert {f["status"] for f in flag_rows(bow_store)} == {"pending"}


# ------------------------------------------------------------------ rules need Robin's own words


def rule_and_newer_fact(store: MemoryStore) -> tuple[str, str]:
    rule = store.remember("Tessa Marlow school pickup line is 941-555-0117", "rule", "robin",
                          provenance="owner_words", source_ref="chat:3", created_at=day(1))
    fact = store.remember("Tessa Marlow school pickup line is 941-555-0118", "fact", "juno",
                          created_at=day(2))
    add_conflict(store, rule, fact)
    return rule, fact


def test_replace_keeps_the_rule_kind_over_a_newer_fact(store: MemoryStore) -> None:
    rule, fact = rule_and_newer_fact(store)
    card = cards(store)[0]
    out = store.answer_card(card["card_id"], "replace", "robin",
                            new_text="Tessa Marlow school pickup line is 941-555-0119")
    assert (out["stored_kind"], out["stored_provenance"]) == ("rule", "owner_words")
    row = mem(store, mem(store, fact)["superseded_by"])
    assert (row["kind"], row["note"], row["provenance"]) == ("rule", 0, "owner_words")
    assert mem(store, rule)["superseded_by"] == row["id"]


@pytest.mark.parametrize("setup", ["conflict", "unverified_rule"])
def test_rule_replace_without_owner_words_right_changes_nothing(store: MemoryStore, setup: str) -> None:
    if setup == "conflict":
        rule_and_newer_fact(store)
        card = cards(store)[0]
    else:
        store.import_jsonl_line({"content": "Never pay bills early", "kind": "rule", "source_bot": "otto"})
        store.run_audit()
        card = cards(store, include_info=True)[0]
    before, flags_before = memories_snapshot(store), flag_rows(store)
    with pytest.raises(ValueError, match="needs Robin's own words"):
        store.answer_card(card["card_id"], "replace", "robin", new_text="Pay bills on the due date",
                          provenance="bot_inferred")
    assert memories_snapshot(store) == before and flag_rows(store) == flags_before


# ------------------------------------------------------------------ errors and history


def test_answering_twice_and_unknown_cards_fail_alike(bow_store: MemoryStore) -> None:
    tessa_chain(bow_store, n=2)
    card = cards(bow_store)[0]
    bow_store.answer_card(card["card_id"], "keep_all", "robin")
    with pytest.raises(ValueError) as twice:
        bow_store.answer_card(card["card_id"], "keep_all", "robin")
    with pytest.raises(ValueError) as unknown:
        bow_store.answer_card("c000000000000", "keep_all", "robin")
    assert str(twice.value) == str(unknown.value) == "No such card"


def test_error_mid_answer_rolls_everything_back(
    bow_store: MemoryStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    tessa_chain(bow_store, n=3)
    card = cards(bow_store)[0]
    mems, flags_before = memories_snapshot(bow_store), flag_rows(bow_store)

    def boom(*args, **kwargs):
        raise RuntimeError("injected")

    monkeypatch.setattr(cards_mod, "_close_flags", boom)
    for choice, text in (("pick_1", None), ("replace", "Tessa Marlow email address is k@example.com")):
        with pytest.raises(RuntimeError, match="injected"):
            bow_store.answer_card(card["card_id"], choice, "robin", new_text=text)
        assert memories_snapshot(bow_store) == mems
        assert flag_rows(bow_store) == flags_before
    assert not bow_store._conn.in_transaction


def test_error_after_a_forget_rolls_back(store: MemoryStore, monkeypatch: pytest.MonkeyPatch) -> None:
    mid, card = stale_dated_card(store)
    mems, flags_before = memories_snapshot(store), flag_rows(store)
    original = MemoryStore.forget

    def forget_then_fail(self, *args, **kwargs):
        original(self, *args, **kwargs)
        raise RuntimeError("injected after forget")

    monkeypatch.setattr(MemoryStore, "forget", forget_then_fail)
    with pytest.raises(RuntimeError, match="injected after forget"):
        store.answer_card(card["card_id"], "outdated", "robin")
    assert memories_snapshot(store) == mems and flag_rows(store) == flags_before
    assert mem(store, mid)["forgotten_at"] is None


def test_later_audit_does_not_reopen_an_answered_card(bow_store: MemoryStore) -> None:
    tessa_chain(bow_store, n=3)
    bow_store.remember(REMY.format("17"), "fact", "otto", created_at=day(10))
    bow_store.remember(REMY.format("18"), "fact", "juno", created_at=day(11))
    bow_store.run_audit()
    tessa, remy = sorted(cards(bow_store), key=lambda c: c["topic"] != "Tessa Marlow")
    bow_store.answer_card(tessa["card_id"], "pick_3", "robin")
    bow_store.answer_card(remy["card_id"], "keep_all", "robin")
    statuses = [(f["id"], f["status"]) for f in flag_rows(bow_store)]
    run = bow_store.run_audit()
    assert run["pending_total"] == 0 and run["new"] == 0
    assert cards(bow_store) == []
    assert [(f["id"], f["status"]) for f in flag_rows(bow_store)] == statuses


# ------------------------------------------------------------------ other card types


def test_stale_series_card_and_keep_newest(bow_store: MemoryStore) -> None:
    ids = [
        bow_store.remember(
            f"Garden log run {i}: nothing new", "event", "outlook", subject="garden log",
            created_at=f"2026-11-0{i + 1}T10:00:00+00:00",
        )
        for i in range(3)
    ]
    bow_store.run_audit()
    card = [c for c in cards(bow_store) if c["type"] == "stale_series"][0]
    assert card["topic"] == "garden log"
    assert [a["said_by"] for a in card["answers"]] == ["Outlook"] * 3
    assert card["likely"]["number"] == 3
    assert [c["key"] for c in card["choices"]] == ["keep_newest", "keep_all"]
    assert card["needs_text"] == []
    assert card["card_id"] == cards_mod.card_id_for("stale_series", ids)
    out = bow_store.answer_card(card["card_id"], "keep_newest", "robin")
    assert (out["flags_closed"], out["memories_replaced"]) == (1, 2)
    assert [mem(bow_store, i)["superseded_by"] for i in ids] == [ids[2], ids[2], None]
    bow_store.run_audit()
    assert [c for c in cards(bow_store) if c["type"] == "stale_series"] == []


def test_keep_newest_keeps_the_row_the_audit_named(store: MemoryStore) -> None:
    # Equal timestamps, so the card orders its rows by id and the last row has the largest id.
    # The flag names the row with the SMALLEST id as newest, so only detail["newest_id"] can
    # make keep_newest keep it.
    ids = sorted(
        store.remember(f"Garden log run {i}: nothing new", "event", "outlook",
                       subject="garden log", created_at="2026-11-01T10:00:00+00:00")
        for i in range(3)
    )
    newest, older = ids[0], ids[1:]
    with store._write_transaction():
        store._conn.execute(
            "INSERT INTO pending_review (fingerprint, flag_type, severity, entity_id, memory_ids, "
            "summary, detail, status, created_at, last_seen_at) "
            "VALUES (?, 'stale_series', 'low', NULL, ?, 'test', ?, 'pending', ?, ?)",
            (
                _fingerprint("stale_series", older), json.dumps(older),
                json.dumps({"subject": "garden log", "source_bot": "outlook", "newest_id": newest,
                            "count": 2}),
                day(20), day(20),
            ),
        )
    card = cards(store)[0]
    assert card["type"] == "stale_series" and len(card["answers"]) == 3
    out = store.answer_card(card["card_id"], "keep_newest", "robin")
    assert out["memories_replaced"] == 2
    assert mem(store, newest)["superseded_by"] is None
    assert all(mem(store, i)["superseded_by"] == newest for i in older)


def test_stale_dated_card_on_a_rule_says_rule(store: MemoryStore) -> None:
    mid = store.remember("Soccer signup due 2026-11-18 at the rec center", "rule", "robin",
                         provenance="owner_words", source_ref="chat:4")
    run_audit(store, today=date(2026, 11, 20))
    card = cards(store)[0]
    assert card["type"] == "stale_dated"
    assert card["headline"].startswith("A rule about") and card["question"] == "Is this rule still true?"
    results = {c["key"]: c["result"] for c in card["choices"]}
    assert results["outdated"] == "Recallkeeper forgets the rule. It stays in history."
    assert "current rule" in results["replace"]
    out = store.answer_card(card["card_id"], "outdated", "robin")
    assert out["summary"] == "Recallkeeper forgot the rule. It is still in history."
    assert mem(store, mid)["forgotten_at"] is not None


def test_stale_dated_and_unverified_rule_on_one_memory_give_one_card(store: MemoryStore) -> None:
    store.import_jsonl_line({"content": "Pay the soccer signup fee due 2026-11-18", "kind": "rule",
                             "source_bot": "otto"})
    run_audit(store, today=date(2026, 11, 20))
    assert {f["flag_type"] for f in flag_rows(store)} == {"stale_dated", "unverified_rule"}
    out = store.review_cards(viewer="robin", include_info=True)
    assert [c["type"] for c in out["cards"]] == ["stale_dated"] and out["pending_cards"] == 1
    store.answer_card(out["cards"][0]["card_id"], "outdated", "robin")
    assert store.review_cards(viewer="robin", include_info=True)["cards"] == []


def test_stale_series_keep_all(bow_store: MemoryStore) -> None:
    for i in range(2):
        bow_store.remember(f"Survey watch run {i}: nothing new", "event", "outlook",
                           subject="survey watch", created_at=f"2026-11-0{i + 1}T10:00:00+00:00")
    bow_store.run_audit()
    card = [c for c in cards(bow_store) if c["type"] == "stale_series"][0]
    before = memories_snapshot(bow_store)
    bow_store.answer_card(card["card_id"], "keep_all", "robin")
    assert memories_snapshot(bow_store) == before
    bow_store.run_audit()
    assert [c for c in cards(bow_store) if c["type"] == "stale_series"] == []


def stale_dated_card(store: MemoryStore) -> tuple[str, dict]:
    mid = store.remember("Soccer signup due 2026-11-18 at the rec center", "fact", "juno")
    run_audit(store, today=date(2026, 11, 20))
    return mid, [c for c in cards(store) if c["type"] == "stale_dated"][0]


def test_stale_dated_card_text_and_still_true(bow_store: MemoryStore) -> None:
    mid, card = stale_dated_card(bow_store)
    assert "Nov 18, 2026" in card["headline"] and "passed" in card["headline"]
    assert [c["key"] for c in card["choices"]] == ["still_true", "outdated", "replace"]
    assert card["needs_text"] == ["replace"]
    out = bow_store.answer_card(card["card_id"], "still_true", "robin")
    assert out["summary"] == "Nothing changed. Recallkeeper stops asking about this fact."
    assert card["headline"].startswith("A fact about") and card["question"] == "Is this fact still true?"
    assert mem(bow_store, mid)["forgotten_at"] is None
    assert flag_rows(bow_store)[0]["status"] == "dismissed"


def test_stale_dated_outdated_forgets(bow_store: MemoryStore) -> None:
    mid, card = stale_dated_card(bow_store)
    out = bow_store.answer_card(card["card_id"], "outdated", "robin")
    row = mem(bow_store, mid)
    assert row["forgotten_at"] is not None and row["forget_source_bot"] == "robin"
    assert "review card" in row["forget_reason"]
    assert out["memories_replaced"] == 1
    assert flag_rows(bow_store)[0]["status"] == "resolved"


def test_stale_dated_replace(bow_store: MemoryStore) -> None:
    mid, card = stale_dated_card(bow_store)
    bow_store.answer_card(card["card_id"], "replace", "robin", new_text="Soccer signup moved to spring")
    new_id = mem(bow_store, mid)["superseded_by"]
    assert new_id and mem(bow_store, new_id)["content"] == "Soccer signup moved to spring"


def rule_card(store: MemoryStore) -> tuple[str, dict]:
    mid = store.import_jsonl_line({"content": "Never pay bills early", "kind": "rule", "source_bot": "otto"})
    store.run_audit()
    assert cards(store) == []  # info cards are hidden by default
    return mid, [c for c in cards(store, include_info=True) if c["type"] == "unverified_rule"][0]


def test_unverified_rule_keep_as_is_and_forget(bow_store: MemoryStore) -> None:
    mid, card = rule_card(bow_store)
    assert card["answers"][0]["source"] == "imported"
    assert card["headline"].startswith("Otto saved a rule about")
    assert [c["key"] for c in card["choices"]] == ["keep_as_is", "replace", "forget"]
    keep = card["choices"][0]
    assert keep["label"] == "Keep it as it is"
    assert keep["result"] == (
        "Nothing changes. It stays a rule that is not in Robin's own words. "
        "Recallkeeper stops asking about this rule."
    )
    assert card["choices"][2]["result"] == "Recallkeeper forgets the rule. It stays in history."
    before = memories_snapshot(bow_store)
    bow_store.answer_card(card["card_id"], "keep_as_is", "robin")
    assert memories_snapshot(bow_store) == before
    assert flag_rows(bow_store)[0]["status"] == "dismissed"
    bow_store.resolve_review(flag_rows(bow_store)[0]["id"], "reopen", "", "robin")
    card = cards(bow_store, include_info=True)[0]
    bow_store.answer_card(card["card_id"], "forget", "robin")
    assert mem(bow_store, mid)["forgotten_at"] is not None


def test_unverified_rule_replace_keeps_the_rule_kind(bow_store: MemoryStore) -> None:
    mid, card = rule_card(bow_store)
    bow_store.answer_card(card["card_id"], "replace", "robin", new_text="Never pay a bill before it is due")
    row = mem(bow_store, mem(bow_store, mid)["superseded_by"])
    assert (row["kind"], row["note"], row["provenance"]) == ("rule", 0, "owner_words")


# ------------------------------------------------------------------ visibility


def install_helper() -> None:
    helper = dataclasses.replace(
        FLEET_DEFAULT,
        client_id="helper",
        allowed_bots=frozenset(["claude-code"]),
        owner_words=False,
        sensitivity_read=frozenset(),
    )
    install_policies({"fleet": FLEET_DEFAULT, "helper": helper})


def test_hidden_cards_never_appear_and_fail_like_missing(bow_store: MemoryStore) -> None:
    install_helper()
    # A medical word makes both rows medical, which the helper client may not read.
    bow_store.remember("Tessa Marlow doctor email address is tessa.old@example.com", "fact", "juno",
                       created_at=day(1))
    bow_store.remember("Tessa Marlow doctor email address is tessa.new@example.com", "fact", "juno",
                       created_at=day(2))
    bow_store.remember(REMY.format("17"), "fact", "otto", created_at=day(3))
    bow_store.remember(REMY.format("18"), "fact", "juno", created_at=day(4))
    bow_store.run_audit()
    owner_cards = cards(bow_store)
    assert len(owner_cards) == 2
    hidden = [c for c in owner_cards if c["topic"] == "Tessa Marlow"][0]
    seen = bow_store.review_cards(viewer="claude-code", client_id="helper")
    assert seen["pending_cards"] == 1
    assert [c["topic"] for c in seen["cards"]] == ["Remy Marlow"]
    assert hidden["card_id"] not in json.dumps(seen)
    assert "tessa" not in json.dumps(seen).lower()
    # last_run counts only the flags this client may see.
    fleet_run = bow_store.review_cards(viewer="robin")["last_run"]
    assert (fleet_run["flags_found"], seen["last_run"]["flags_found"]) == (2, 1)
    # The fleet token without a privileged viewer does not see it either.
    assert [c["topic"] for c in cards(bow_store, viewer=None)] == ["Remy Marlow"]
    with pytest.raises(ValueError) as hid:
        bow_store.answer_card(hidden["card_id"], "keep_all", "claude-code", client_id="helper")
    with pytest.raises(ValueError) as missing:
        bow_store.answer_card("c111111111111", "keep_all", "claude-code", client_id="helper")
    assert str(hid.value) == str(missing.value) == "No such card"
    assert {f["status"] for f in flag_rows(bow_store)} == {"pending"}


def test_card_built_from_visible_flags_only(bow_store: MemoryStore) -> None:
    install_helper()
    a = bow_store.remember(TESSA.format("a"), "fact", "otto", created_at=day(1))
    b = bow_store.remember(TESSA.format("b"), "fact", "juno", created_at=day(2))
    h = bow_store.remember("Tessa Marlow doctor email address is tessa.h@example.com", "fact", "juno",
                           created_at=day(3))
    assert mem(bow_store, h)["sensitivity"] == "medical"
    bow_store.run_audit()
    hidden_flags = [f["id"] for f in flag_rows(bow_store) if h in json.loads(f["memory_ids"])]
    assert hidden_flags
    assert len(cards(bow_store)[0]["answers"]) == 3  # robin sees all three on one card
    seen = cards(bow_store, viewer="claude-code", client_id="helper")
    assert len(seen) == 1 and len(seen[0]["answers"]) == 2
    assert seen[0]["card_id"] == cards_mod.card_id_for("conflict", [a, b])
    assert "tessa.h" not in json.dumps(seen)
    out = bow_store.answer_card(seen[0]["card_id"], "pick_1", "claude-code", client_id="helper")
    assert out["flags_closed"] == 1
    assert mem(bow_store, b)["superseded_by"] == a
    assert mem(bow_store, h)["superseded_by"] is None and mem(bow_store, h)["forgotten_at"] is None
    statuses = {f["id"]: f["status"] for f in flag_rows(bow_store)}
    assert all(statuses[i] == "pending" for i in hidden_flags)


def test_flag_naming_a_replaced_memory_is_no_card(bow_store: MemoryStore) -> None:
    ids = tessa_chain(bow_store, n=2)
    card = cards(bow_store)[0]
    bow_store.supersede(ids[0], TESSA.format("other"), "juno")
    assert cards(bow_store) == []
    with pytest.raises(ValueError, match="No such card"):
        bow_store.answer_card(card["card_id"], "pick_2", "robin")


# ------------------------------------------------------------------ review_queue unchanged


def test_review_queue_and_resolve_review_still_work(bow_store: MemoryStore) -> None:
    tessa_chain(bow_store, n=2)
    bow_store.remember(REMY.format("17"), "fact", "otto", created_at=day(10))
    bow_store.remember(REMY.format("18"), "fact", "juno", created_at=day(11))
    bow_store.run_audit()
    queue = bow_store.review_queue(viewer="robin")
    assert set(queue) == {"items", "counts", "hidden_restricted", "last_run"}
    assert queue["counts"] == {"pending": 2}
    remy = [i for i in queue["items"] if i["entity"] == "remy"][0]
    assert bow_store.resolve_review(remy["id"], "dismissed", "fine", "robin") == {
        "id": remy["id"], "status": "dismissed",
    }
    assert len(cards(bow_store)) == 1  # the dismissed flag no longer makes a card
    tessa = cards(bow_store)[0]
    bow_store.answer_card(tessa["card_id"], "pick_1", "robin")
    resolved = bow_store.review_queue(viewer="robin", status="resolved")["items"]
    assert len(resolved) == 1 and resolved[0]["resolution_note"] == "Card answer: pick_1."
    assert bow_store.review_queue(viewer="robin")["counts"] == {"dismissed": 1, "resolved": 1}


# ------------------------------------------------------------------ MCP tools


@pytest.fixture
def mcp(store: MemoryStore, tmp_data: Path):
    settings = Settings(
        data_dir=tmp_data, token_file=tmp_data / "token", host="127.0.0.1", port=47996,
        max_content_bytes=2048, rate_limit_per_minute=1000,
    )
    return create_mcp_server(settings, store)


async def call(mcp, policy, name: str, args: dict) -> dict:
    with policy_test_override(policy):
        res = await mcp.call_tool(name, args)
    return res[1] if isinstance(res, tuple) else res


NO_OWNER_WORDS = dataclasses.replace(FLEET_DEFAULT, client_id="noownerwords", owner_words=False)
ONLY_CLAUDE = dataclasses.replace(
    FLEET_DEFAULT, client_id="onlyclaude", allowed_bots=frozenset({"claude-code"}), owner_words=False,
)


@pytest.mark.parametrize(("policy", "expected"), [(FLEET_DEFAULT, "owner_words"), (NO_OWNER_WORDS, "bot_inferred")])
async def test_replace_over_mcp_respects_owner_words_right(mcp, store: MemoryStore, policy, expected) -> None:
    install_policies({"fleet": FLEET_DEFAULT, "noownerwords": NO_OWNER_WORDS})
    mid, _ = stale_dated_card(store)
    listed = await call(mcp, policy, "review_cards", {"as_bot": "robin"})
    assert listed["pending_cards"] == 1
    card = listed["cards"][0]
    out = await call(mcp, policy, "answer_card", {
        "card_id": card["card_id"], "choice": "replace", "answered_by": "robin",
        "new_text": "Soccer signup moved to spring",
    })
    assert out["flags_closed"] == 1 and out["memories_replaced"] == 1
    assert out["stored_provenance"] == expected and out["stored_kind"] == "fact"
    if expected == "bot_inferred":
        assert out["summary"] == "It was saved as a bot's note, not as Robin's own words."
    new_id = mem(store, mid)["superseded_by"]
    assert mem(store, new_id)["provenance"] == expected


async def test_rule_replace_over_mcp_without_owner_words_right_fails(mcp, store: MemoryStore) -> None:
    install_policies({"fleet": FLEET_DEFAULT, "noownerwords": NO_OWNER_WORDS})
    _, card = rule_card(store)
    before, flags_before = memories_snapshot(store), flag_rows(store)
    with pytest.raises(Exception, match="needs Robin's own words"):
        await call(mcp, NO_OWNER_WORDS, "answer_card", {
            "card_id": card["card_id"], "choice": "replace", "answered_by": "robin",
            "new_text": "Never pay a bill before it is due",
        })
    assert memories_snapshot(store) == before and flag_rows(store) == flags_before


async def test_answer_card_rejects_a_bot_outside_the_token(mcp, store: MemoryStore) -> None:
    install_policies({"fleet": FLEET_DEFAULT, "onlyclaude": ONLY_CLAUDE})
    _, card = stale_dated_card(store)
    with pytest.raises(Exception, match="may not use answered_by"):
        await call(mcp, ONLY_CLAUDE, "answer_card",
                   {"card_id": card["card_id"], "choice": "still_true", "answered_by": "juno"})
    assert {f["status"] for f in flag_rows(store)} == {"pending"}


async def test_answer_card_over_mcp_rejects_oversize_text(mcp, store: MemoryStore) -> None:
    _, card = stale_dated_card(store)
    with pytest.raises(Exception, match="exceeds"):
        await call(mcp, FLEET_DEFAULT, "answer_card", {
            "card_id": card["card_id"], "choice": "replace", "answered_by": "robin",
            "new_text": "a" * 3000,
        })


# ------------------------------------------------------------------ no ids anywhere


def all_strings(value, skip=("card_id",)) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [s for k, v in value.items() if k not in skip for s in all_strings(v, skip)]
    if isinstance(value, list):
        return [s for v in value for s in all_strings(v, skip)]
    return []


def test_no_card_or_answer_string_holds_a_memory_id(store: MemoryStore) -> None:
    import re

    uuid = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", re.IGNORECASE)
    store.remember("Soccer signup due 2026-11-18 at the rec center", "fact", "juno")
    store.import_jsonl_line({"content": "Never pay bills early", "kind": "rule", "source_bot": "otto"})
    run_audit(store, today=date(2026, 11, 20))
    # Conflict flags are added after the audit, which would mark them obsolete.
    a = store.remember(TESSA.format("a"), "fact", "otto", created_at=day(1))
    b = store.remember(TESSA.format("b"), "fact", "juno", created_at=day(2))
    add_conflict(store, a, b, "email")
    c = store.remember(REMY.format("17"), "fact", "otto", created_at=day(3))
    h = store.remember("Remy Marlow doctor phone number is 941-555-0118", "fact", "juno", created_at=day(4))
    add_conflict(store, c, h, entity="remy")
    seen: list = []
    results: list = []
    answers = {
        "Tessa Marlow": ("replace", TESSA.format("a")),  # same text: the store warns with an id
        "Remy Marlow": ("replace", "Remy Marlow phone number is 941-555-0119"),  # medical warning
    }
    while True:
        listed = store.review_cards(viewer="robin", include_info=True, limit=50)
        seen.append(listed["cards"])
        if not listed["cards"]:
            break
        card = listed["cards"][0]
        choice, text = answers.get(card["topic"], (card["choices"][0]["key"], None))
        results.append(store.answer_card(card["card_id"], choice, "robin", new_text=text))
    assert len(results) == 4
    assert any(r.get("warnings") for r in results)
    warnings = [w for r in results for w in r.get("warnings", [])]
    assert any("another memory" in w for w in warnings)  # the id warning, cleaned
    assert any("medical" in w for w in warnings)  # the sensitivity warning is kept
    ids = [r[0] for r in store._conn.execute("SELECT id FROM memories")]
    for text in all_strings(seen) + all_strings(results):
        assert not uuid.search(text), text
        for mid in ids:
            assert mid[:8] not in text, text
