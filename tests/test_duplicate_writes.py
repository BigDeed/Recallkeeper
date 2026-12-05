"""A write whose text matches a visible row reports and stores what is really there.

A request with more authority (owner_words over a bot row, a real kind over a note, a robin
rule or decision over another robin kind) becomes a new row that supersedes the old one and
keeps its subject, tags and dates. Anything else merges into the stored row: the class can
only go up, tags are added, an empty subject or source_ref is filled only by a write with at
least the row's authority, and the response names the stored kind, provenance and class. A
token other than fleet does not change a row of a bot it may not write as. A row the writer
may not see is never a duplicate.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest

from recallkeeper_mcp.client_policy import FLEET_DEFAULT, install_policies
from recallkeeper_mcp.config import Settings
from recallkeeper_mcp.policy_enforcement import policy_test_override
from recallkeeper_mcp.server import create_mcp_server
from recallkeeper_mcp.store import MemoryStore


@pytest.fixture(autouse=True)
def _policies(_install_token_policies: None) -> None:
    install_policies(
        {
            "fleet": FLEET_DEFAULT,
            "claude-code": dataclasses.replace(
                FLEET_DEFAULT,
                client_id="claude-code",
                allowed_bots=frozenset({"claude-code"}),
                owner_words=False,
                sensitivity_read=frozenset(),
            ),
        }
    )


def _row(store: MemoryStore, memory_id: str) -> dict:
    return dict(store._conn.execute("SELECT * FROM memories WHERE id = ?", (memory_id,)).fetchone())


def _count(store: MemoryStore) -> int:
    return store._conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]


def _link_sources(store: MemoryStore, memory_id: str) -> dict[str, str]:
    return {
        r[0]: r[1]
        for r in store._conn.execute(
            "SELECT entity_id, source FROM memory_entities WHERE memory_id = ?", (memory_id,)
        )
    }


# ------------------------------------------------------------------ more authority: new row


def test_owner_words_decision_over_bot_fact_is_a_new_row(store: MemoryStore) -> None:
    fact = store.remember_detailed("Bedtime for the girls is 8pm", "fact", "juno")
    out = store.remember_detailed(
        "bedtime for the girls is 8pm", "decision", "juno",
        provenance="owner_words", source_ref="chat:42",
    )
    assert out["duplicate"] is False and out["id"] != fact["id"]
    assert (out["kind"], out["provenance"]) == ("decision", "owner_words")
    assert _row(store, fact["id"])["superseded_by"] == out["id"]
    assert [d["id"] for d in store.decisions()] == [out["id"]]
    assert f"supersedes {fact['id']} (fact, bot_inferred), which has the same text" in out["warnings"]
    stored = _row(store, out["id"])
    assert (stored["kind"], stored["note"], stored["provenance"]) == ("decision", 0, "owner_words")


def test_upgraded_row_keeps_manual_class_explicit_date_and_links(store: MemoryStore) -> None:
    first = store.remember_detailed(
        "The blue paint went on the fence", "fact", "juno",
        event_date="2026-05-01", entities=["ex7"],
    )
    store.set_sensitivity(first["id"], "medical", "juno")
    out = store.remember_detailed(
        "The blue paint went on the fence", "rule", "robin", source_ref="chat:7"
    )
    assert out["duplicate"] is False and out["kind"] == "rule"
    stored = _row(store, out["id"])
    assert (stored["sensitivity"], stored["sensitivity_source"]) == ("medical", "manual:juno")
    assert out["sensitivity"] == "medical"
    assert (stored["event_date"], stored["event_date_source"]) == ("2026-05-01", "explicit")
    assert (out["event_date"], out["event_date_source"]) == ("2026-05-01", "explicit")
    assert _link_sources(store, out["id"]) == {"ex7": "inherited"}
    assert out["entities"] == ["ex7"]
    assert _row(store, first["id"])["superseded_by"] == out["id"]


def test_upgrade_takes_the_higher_requested_class_and_own_date(store: MemoryStore) -> None:
    first = store.remember_detailed("Jonah naps at noon", "fact", "juno", event_date="2026-05-01")
    out = store.remember_detailed(
        "Jonah naps at noon", "rule", "robin", source_ref="chat:8",
        sensitivity="medical", event_date="2026-06-01",
    )
    assert out["id"] != first["id"]
    stored = _row(store, out["id"])
    assert (stored["sensitivity"], stored["sensitivity_source"]) == ("medical", "explicit")
    assert (stored["event_date"], stored["event_date_source"]) == ("2026-06-01", "explicit")


def test_note_upgrade_still_supersedes_the_note(store: MemoryStore) -> None:
    note = store.remember_detailed("Claude prefers short commits", "rule", "juno")
    assert note["kind"] == "note"
    up = store.remember_detailed("Claude prefers short commits", "preference", "juno")
    assert up["duplicate"] is False and up["kind"] == "preference"
    assert _row(store, note["id"])["superseded_by"] == up["id"]


def test_lateral_kind_change_needs_supersedes_id(store: MemoryStore) -> None:
    fact = store.remember_detailed("Juno likes the morning digest", "fact", "juno")
    same = store.remember_detailed("Juno likes the morning digest", "preference", "juno")
    assert same["id"] == fact["id"] and same["kind"] == "fact" and same["duplicate"] is True
    assert _row(store, fact["id"])["kind"] == "fact"
    moved = store.remember_detailed(
        "Juno likes the morning digest", "preference", "juno", supersedes_id=fact["id"]
    )
    assert moved["id"] != fact["id"] and moved["kind"] == "preference"
    assert _row(store, fact["id"])["superseded_by"] == moved["id"]


# ------------------------------------------------------------------ same or less: in place


def test_bot_rule_over_fact_reports_the_stored_fact(store: MemoryStore) -> None:
    fact = store.remember_detailed("Trash goes out on Thursday night", "fact", "juno")
    out = store.remember_detailed("Trash goes out on Thursday night", "rule", "pike")
    assert out["id"] == fact["id"] and out["duplicate"] is True
    assert (out["kind"], out["provenance"], out["downgraded_from"]) == ("fact", "bot_inferred", None)
    assert out["warnings"] == [
        f"already stored as {fact['id']} (fact, bot_inferred); changed: nothing"
    ]
    assert not any("stored as a note" in w for w in out["warnings"])
    stored = _row(store, fact["id"])
    assert (stored["kind"], stored["note"], stored["source_bot"]) == ("fact", 0, "juno")
    assert store.decisions() == [] and _count(store) == 1


def test_duplicate_of_a_note_reports_the_note(store: MemoryStore) -> None:
    note = store.remember_detailed("Pay the water bill by the 3rd", "rule", "juno")
    again = store.remember_detailed("Pay the water bill by the 3rd", "rule", "juno")
    assert again["id"] == note["id"] and again["duplicate"] is True
    assert (again["kind"], again["provenance"], again["downgraded_from"]) == (
        "note", "bot_inferred", "rule"
    )


def test_bot_fact_over_owner_rule_keeps_the_rule(store: MemoryStore) -> None:
    rule = store.remember_detailed("No bot pays a bill alone", "rule", "robin", source_ref="chat:1")
    out = store.remember_detailed("No bot pays a bill alone", "fact", "abacus")
    assert out["id"] == rule["id"]
    assert (out["kind"], out["provenance"]) == ("rule", "owner_words")
    assert [d["id"] for d in store.decisions()] == [rule["id"]]


def test_medical_raise_on_duplicate_hides_row_from_anonymous_recall(store: MemoryStore) -> None:
    first = store.remember_detailed("Jonah has swim class on Saturday", "fact", "juno")
    assert first["sensitivity"] == "normal"
    assert [r["id"] for r in store.recall("swim class")] == [first["id"]]
    out = store.remember_detailed(
        "Jonah has swim class on Saturday", "fact", "pike", sensitivity="medical"
    )
    assert out["id"] == first["id"] and out["sensitivity"] == "medical"
    assert out["warnings"][0].endswith("changed: sensitivity normal to medical")
    stored = _row(store, first["id"])
    assert (stored["sensitivity"], stored["sensitivity_source"]) == ("medical", "explicit")
    assert store.recall("swim class") == []
    assert [r["id"] for r in store.recall("swim class", viewer="juno")] == [first["id"]]


def test_auto_class_from_new_source_ref_raises_in_place(store: MemoryStore) -> None:
    first = store.remember_detailed("Notes from the call", "fact", "juno")
    out = store.remember_detailed(
        "Notes from the call", "fact", "juno", source_ref="file:medical/jonah.md"
    )
    assert out["id"] == first["id"] and out["sensitivity"] == "medical"
    stored = _row(store, first["id"])
    assert (stored["sensitivity"], stored["sensitivity_source"]) == ("medical", "auto")
    assert stored["source_ref"] == "file:medical/jonah.md"


def test_lower_sensitivity_request_is_ignored(store: MemoryStore) -> None:
    first = store.remember_detailed("Jonah pediatrician is Meadowlark", "fact", "juno")
    assert first["sensitivity"] == "medical"
    out = store.remember_detailed(
        "Jonah pediatrician is Meadowlark", "fact", "juno", sensitivity="normal"
    )
    assert out["id"] == first["id"] and out["sensitivity"] == "medical"
    assert out["warnings"][0].endswith("changed: nothing")
    assert any("sensitivity normal ignored: the stored row is medical" in w for w in out["warnings"])
    stored = _row(store, first["id"])
    assert (stored["sensitivity"], stored["sensitivity_source"]) == ("medical", "auto")


def test_subject_and_source_ref_fill_and_tag_union(store: MemoryStore) -> None:
    first = store.remember_detailed(
        "Soccer practice moved to Tuesday", "fact", "juno", tags=["sports"]
    )
    out = store.remember_detailed(
        "Soccer practice moved to Tuesday", "fact", "pike",
        subject="soccer", tags=["sports", "schedule"], source_ref="chat:9",
    )
    assert out["id"] == first["id"]
    assert out["warnings"] == [
        f"already stored as {first['id']} (fact, bot_inferred); "
        "changed: subject, source_ref, tags +schedule"
    ]
    stored = _row(store, first["id"])
    assert stored["subject"] == "soccer" and stored["source_ref"] == "chat:9"
    assert json.loads(stored["tags"]) == ["sports", "schedule"]
    # The new subject and tags are searchable.
    assert [r["id"] for r in store.recall("schedule", subject="soccer")] == [first["id"]]
    # A different subject is not applied; the response only warns.
    again = store.remember_detailed(
        "Soccer practice moved to Tuesday", "fact", "pike",
        subject="weekly plans", source_ref="chat:10",
    )
    assert again["warnings"][0].endswith("changed: nothing")
    assert "subject 'weekly plans' not applied: the stored row keeps subject 'soccer'" in again["warnings"]
    stored = _row(store, first["id"])
    assert stored["subject"] == "soccer" and stored["source_ref"] == "chat:9"


def test_new_explicit_entities_and_supersedes_are_reported(store: MemoryStore) -> None:
    canonical = store.remember_detailed("Pizza night is Friday", "fact", "juno")
    old = store.remember_detailed("Pizza night was Thursday", "fact", "juno")
    out = store.remember_detailed(
        "pizza night is friday", "fact", "juno", entities=["ex7"], supersedes_id=old["id"]
    )
    assert out["id"] == canonical["id"] and out["entities"] == ["ex7"]
    assert out["warnings"][0].endswith(f"changed: entities +ex7, supersedes {old['id']}")
    assert _row(store, old["id"])["superseded_by"] == canonical["id"]


def test_duplicate_response_has_the_same_keys_as_a_new_row(store: MemoryStore) -> None:
    new = store.remember_detailed("Key set probe", "fact", "juno")
    dup = store.remember_detailed("Key set probe", "fact", "juno")
    assert dup["duplicate"] is True and set(dup) == set(new)


async def test_tool_duplicate_responses_keep_the_key_set(store: MemoryStore, tmp_data: Path) -> None:
    settings = Settings(
        data_dir=tmp_data, token_file=tmp_data / "token", host="127.0.0.1", port=47997,
        max_content_bytes=65536, rate_limit_per_minute=1000,
    )
    mcp = create_mcp_server(settings, store)

    async def call(name: str, args: dict) -> dict:
        with policy_test_override(FLEET_DEFAULT):
            res = await mcp.call_tool(name, args)
        return res[1] if isinstance(res, tuple) else res

    text = "Tool level duplicate probe"
    new = await call("remember", {"content": text, "kind": "fact", "source_bot": "juno"})
    dup = await call("remember", {"content": text, "kind": "rule", "source_bot": "pike"})
    same = await call("supersede", {"old_id": new["id"], "new_content": text, "source_bot": "juno"})
    for out in (dup, same):
        assert set(out) == set(new) and all(isinstance(v, str) for v in out.values())
        assert out["id"] == new["id"] and out["duplicate"] == "true"
        assert (out["kind"], out["provenance"], out["downgraded_from"]) == ("fact", "bot_inferred", "")
        assert out["warnings"] == f"already stored as {new['id']} (fact, bot_inferred); changed: nothing"


# ------------------------------------------------------------------ supersede with the same text


def test_supersede_same_text_with_rule_and_owner_words_upgrades(store: MemoryStore) -> None:
    fact = store.remember_detailed("No screens at dinner", "fact", "juno", entities=["ex7"])
    out = store.supersede_detailed(
        fact["id"], "No screens at dinner", "juno",
        kind="rule", provenance="owner_words", source_ref="chat:3",
    )
    assert out["id"] != fact["id"] and out["duplicate"] is False
    assert (out["kind"], out["provenance"]) == ("rule", "owner_words")
    assert _row(store, fact["id"])["superseded_by"] == out["id"]
    assert [d["id"] for d in store.decisions()] == [out["id"]]
    assert "ex7" in out["entities"]


def test_supersede_same_text_same_kind_is_a_noop(store: MemoryStore) -> None:
    fact = store.remember_detailed("No screens at dinner", "fact", "juno")
    out = store.supersede_detailed(fact["id"], "No screens at dinner", "juno")
    assert out["id"] == fact["id"] and out["duplicate"] is True
    assert out["warnings"] == [
        f"already stored as {fact['id']} (fact, bot_inferred); changed: nothing"
    ]
    assert _row(store, fact["id"])["superseded_by"] is None and _count(store) == 1


def test_supersede_same_text_by_bot_does_not_demote_a_owner_rule(store: MemoryStore) -> None:
    rule = store.remember_detailed("No screens at dinner", "rule", "robin", source_ref="chat:4")
    out = store.supersede_detailed(rule["id"], "No screens at dinner", "juno", kind="fact")
    assert out["id"] == rule["id"] and (out["kind"], out["provenance"]) == ("rule", "owner_words")
    assert _row(store, rule["id"])["superseded_by"] is None


# ------------------------------------------------------------------ G1: hidden rows


def test_identical_text_to_hidden_row_gets_own_row_and_names_nothing(store: MemoryStore) -> None:
    hidden = store.remember_detailed(
        "Jonah pediatrician is Meadowlark", "fact", "juno", subject="jonah", tags=["kids"]
    )
    assert hidden["sensitivity"] == "medical"
    before = _row(store, hidden["id"])
    # A non-privileged fleet bot, with more authority than the hidden row.
    fleet = store.remember_detailed(
        "Jonah pediatrician is Meadowlark", "decision", "pike",
        provenance="owner_words", source_ref="chat:5",
    )
    # A restricted token, asking for a higher class and adding metadata.
    restricted = store.remember_detailed(
        "jonah pediatrician is  meadowlark", "fact", "claude-code",
        sensitivity="id", subject="other", tags=["extra"], client_id="claude-code",
    )
    for out in (fleet, restricted):
        assert out["duplicate"] is False and out["id"] != hidden["id"]
        text = json.dumps(out)
        assert hidden["id"] not in text and "already stored" not in text and "supersedes" not in text
    assert _row(store, hidden["id"]) == before
    assert _row(store, fleet["id"])["source_bot"] == "pike"
    assert _row(store, restricted["id"])["source_bot"] == "claude-code"


# ------------------------------------------------------------------ a manual class wins over auto


def test_auto_class_does_not_undo_a_manual_lowering(store: MemoryStore) -> None:
    first = store.remember_detailed("Jonah pediatrician is Meadowlark", "fact", "juno")
    assert first["sensitivity"] == "medical"
    store.set_sensitivity(first["id"], "normal", as_bot="juno", reason="clinic name only")
    out = store.remember_detailed("Jonah pediatrician is Meadowlark", "fact", "pike")
    assert out["id"] == first["id"] and out["sensitivity"] == "normal"
    assert any("sensitivity kept at normal: it was set by hand" in w for w in out["warnings"])
    stored = _row(store, first["id"])
    assert (stored["sensitivity"], stored["sensitivity_source"]) == ("normal", "manual:juno")


def test_explicit_request_still_raises_a_manual_class(store: MemoryStore) -> None:
    first = store.remember_detailed("Jonah pediatrician is Meadowlark", "fact", "juno")
    store.set_sensitivity(first["id"], "normal", as_bot="juno", reason="clinic name only")
    out = store.remember_detailed(
        "Jonah pediatrician is Meadowlark", "fact", "juno", sensitivity="medical"
    )
    assert out["id"] == first["id"] and out["sensitivity"] == "medical"
    stored = _row(store, first["id"])
    assert (stored["sensitivity"], stored["sensitivity_source"]) == ("medical", "explicit")


def test_upgrade_keeps_a_manual_class(store: MemoryStore) -> None:
    first = store.remember_detailed("Jonah pediatrician is Meadowlark", "fact", "juno")
    store.set_sensitivity(first["id"], "normal", as_bot="juno", reason="clinic name only")
    out = store.remember_detailed(
        "Jonah pediatrician is Meadowlark", "decision", "robin", provenance="owner_words",
        source_ref="chat:1",
    )
    assert out["duplicate"] is False and out["id"] != first["id"]
    stored = _row(store, out["id"])
    assert (stored["sensitivity"], stored["sensitivity_source"]) == ("normal", "manual:juno")


# ------------------------------------------------------------------ review fixes (G3-P1 round 2)

APPOINTMENT = "Jonah appointment Tuesday at 3"
MEDICAL_META = {
    "subject": "Jonah ADHD diagnosis follow-up",
    "tags": ["pediatric-psychiatry"],
    "source_ref": "file:medical/jonah.md",
}


def _manual_normal(store: MemoryStore, text: str = APPOINTMENT) -> str:
    mid = store.remember_detailed(text, "fact", "juno")["id"]
    store.set_sensitivity(mid, "normal", as_bot="juno", reason="calendar only")
    assert _row(store, mid)["sensitivity_source"] == "manual:juno"
    return mid


def test_h1_merge_added_medical_metadata_raises_a_manual_class(store: MemoryStore) -> None:
    mid = _manual_normal(store)
    out = store.remember_detailed(APPOINTMENT, "fact", "pike", **MEDICAL_META)
    assert out["id"] == mid and out["sensitivity"] == "medical"
    assert "sensitivity normal to medical" in out["warnings"][0]
    stored = _row(store, mid)
    assert (stored["sensitivity"], stored["sensitivity_source"]) == ("medical", "auto")
    assert stored["subject"] == MEDICAL_META["subject"]
    assert store.recall("appointment") == []


def test_h1_merge_text_alone_keeps_the_manual_class(store: MemoryStore) -> None:
    mid = _manual_normal(store, "Jonah pediatrician is Meadowlark")
    out = store.remember_detailed(
        "Jonah pediatrician is Meadowlark", "fact", "pike", subject="kids", tags=["calendar"]
    )
    assert out["id"] == mid and out["sensitivity"] == "normal"
    assert any("sensitivity kept at normal" in w for w in out["warnings"])
    assert _row(store, mid)["sensitivity_source"] == "manual:juno"


def test_h1_upgrade_added_medical_metadata_raises_a_manual_class(store: MemoryStore) -> None:
    mid = _manual_normal(store)
    out = store.remember_detailed(
        APPOINTMENT, "decision", "robin", subject=MEDICAL_META["subject"], source_ref="chat:1"
    )
    assert out["id"] != mid and out["sensitivity"] == "medical"
    stored = _row(store, out["id"])
    assert (stored["sensitivity"], stored["sensitivity_source"]) == ("medical", "auto")
    assert [r["id"] for r in store.recall("appointment")] == []
    assert [r["id"] for r in store.recall("appointment", viewer="juno")] == [out["id"]]


def test_l7_merged_metadata_is_classified_together(store: MemoryStore) -> None:
    first = store.remember_detailed("Open enrollment paperwork", "fact", "juno", tags=["health"])
    assert first["sensitivity"] == "normal"
    out = store.remember_detailed("Open enrollment paperwork", "fact", "juno", tags=["insurance"])
    assert out["id"] == first["id"] and out["sensitivity"] == "medical"
    stored = _row(store, first["id"])
    assert (stored["sensitivity"], stored["sensitivity_source"]) == ("medical", "auto")
    assert json.loads(stored["tags"]) == ["health", "insurance"]


def test_m1_upgrade_keeps_subject_and_tags(store: MemoryStore) -> None:
    bot = store.remember_detailed(
        "Bedtime for the girls is 8pm", "decision", "juno",
        subject="kids", tags=["bedtime", "school-nights"], source_ref="chat:juno-1",
    )
    assert bot["kind"] == "note"
    out = store.remember_detailed(
        "Bedtime for the girls is 8pm", "decision", "robin", tags=["family"], source_ref="chat:robin-9"
    )
    assert out["id"] != bot["id"] and out["kind"] == "decision"
    stored = _row(store, out["id"])
    assert stored["subject"] == "kids" and stored["source_ref"] == "chat:robin-9"
    assert json.loads(stored["tags"]) == ["bedtime", "school-nights", "family"]
    assert [d["id"] for d in store.decisions(subject="kids")] == [out["id"]]
    assert [r["id"] for r in store.recall("bedtime", tags=["school-nights"])] == [out["id"]]


def test_m1_upgrade_does_not_take_a_bot_source_ref_into_owner_words(store: MemoryStore) -> None:
    bot = store.remember_detailed(
        "Bedtime for the girls is 8pm", "fact", "juno", source_ref="chat:juno-1"
    )
    out = store.remember_detailed("Bedtime for the girls is 8pm", "decision", "robin")
    assert out["id"] != bot["id"]
    assert _row(store, out["id"])["source_ref"] is None
    assert any("owner_words without source_ref" in w for w in out["warnings"])


def test_m1_lateral_change_keeps_the_same_authority_source_ref(store: MemoryStore) -> None:
    fact = store.remember_detailed("Juno likes the morning digest", "fact", "juno", source_ref="chat:7")
    out = store.remember_detailed(
        "Juno likes the morning digest", "preference", "juno", supersedes_id=fact["id"]
    )
    assert out["id"] != fact["id"] and _row(store, out["id"])["source_ref"] == "chat:7"


def test_m2_lower_authority_write_does_not_fill_subject_or_source_ref(store: MemoryStore) -> None:
    rule = store.remember_detailed("No bot pays a bill alone", "rule", "robin")
    out = store.remember_detailed(
        "No bot pays a bill alone", "fact", "pike",
        source_ref="chat:pike-guess", subject="pike speculation", tags=["unverified"],
    )
    assert out["id"] == rule["id"] and (out["kind"], out["provenance"]) == ("rule", "owner_words")
    assert out["warnings"][0].endswith("changed: tags +unverified")
    assert (
        "subject, source_ref not applied: the stored row (rule, owner_words) outranks this write"
        in out["warnings"]
    )
    stored = _row(store, rule["id"])
    assert stored["source_ref"] is None and stored["subject"] is None
    assert json.loads(stored["tags"]) == ["unverified"]


def test_m3_upgrade_keeps_a_write_time_or_inferred_year_date(store: MemoryStore) -> None:
    tooth = store.remember_detailed(
        "Jonah lost his first tooth", "event", "juno", created_at="2026-02-10T12:00:00Z"
    )
    photo = store.remember_detailed(
        "School photo day is Oct 3", "event", "juno", created_at="2025-09-01T12:00:00Z"
    )
    dated = store.remember_detailed("Closing happened on 2026-08-01", "event", "juno")
    assert (tooth["event_date"], tooth["event_date_source"]) == ("2026-02-10", "created_at")
    assert (photo["event_date"], photo["event_date_source"]) == ("2025-10-03", "text_inferred_year")
    assert dated["event_date_source"] == "text"
    for old, ref in ((tooth, "chat:2"), (photo, "chat:3"), (dated, "chat:4")):
        text = _row(store, old["id"])["content"]
        new = store.remember_detailed(text, "event", "robin", source_ref=ref)
        assert new["id"] != old["id"]
        assert (new["event_date"], new["event_date_source"]) == (
            old["event_date"], old["event_date_source"]
        )
        stored = _row(store, new["id"])
        assert (stored["event_date"], stored["event_date_source"]) == (
            old["event_date"], old["event_date_source"]
        )


def test_m3_upgrade_with_its_own_date_uses_it(store: MemoryStore) -> None:
    old = store.remember_detailed(
        "Jonah lost his first tooth", "event", "juno", created_at="2026-02-10T12:00:00Z"
    )
    new = store.remember_detailed(
        "Jonah lost his first tooth", "event", "robin", source_ref="c:1", event_date="2026-02-09"
    )
    assert new["id"] != old["id"]
    assert (new["event_date"], new["event_date_source"]) == ("2026-02-09", "explicit")


def test_m4_owner_decision_over_owner_fact_is_a_new_row(store: MemoryStore) -> None:
    fact = store.remember_detailed("Kids eat dinner at 6", "fact", "robin", source_ref="chat:4")
    out = store.remember_detailed("Kids eat dinner at 6", "decision", "robin", source_ref="chat:5")
    assert out["id"] != fact["id"] and out["kind"] == "decision"
    assert _row(store, fact["id"])["superseded_by"] == out["id"]
    assert [d["id"] for d in store.decisions()] == [out["id"]]
    # A robin fact over the robin decision merges; the decision stays.
    back = store.remember_detailed("Kids eat dinner at 6", "fact", "robin", source_ref="chat:6")
    assert back["id"] == out["id"] and back["kind"] == "decision"


def test_m4_authority_ranks() -> None:
    from recallkeeper_mcp.store import _authority

    assert _authority("bot_inferred", 1) == 0
    assert _authority("bot_inferred", 0, "rule") == 1  # an admin import kept as a rule
    assert _authority("owner_words", 1, "fact") == 2
    assert _authority("owner_words", 0, "fact") == 3
    assert _authority("owner_words", 0, "preference") == 3
    assert _authority("owner_words", 0, "decision") == _authority("owner_words", 0, "rule") == 4
    assert _authority("owner_words", 0) == 3


def test_m4_ingest_agrees_on_owner_decision_over_owner_fact(store: MemoryStore) -> None:
    fact = store.remember_detailed("Kids eat dinner at 6", "fact", "robin", source_ref="chat:4")
    res = store.ingest([{
        "content": "Kids eat dinner at 6", "source_ref": "chat:robin-77", "source_bot": "robin",
        "provenance": "owner_words", "kind": "decision",
    }])
    item = res["results"][0]
    assert item["outcome"] == "imported" and item["supersedes"] == fact["id"]
    assert [d["id"] for d in store.decisions()] == [item["id"]]


def test_restricted_token_does_not_change_another_bots_row(store: MemoryStore) -> None:
    rule = store.remember_detailed("No bot pays a bill alone", "rule", "robin", source_ref="chat:1")
    before = _row(store, rule["id"])
    links_before = _link_sources(store, rule["id"])
    out = store.remember_detailed(
        "No bot pays a bill alone", "fact", "claude-code", sensitivity="id",
        subject="bills", tags=["extra"], entities=["ex7"], event_date="2026-01-01",
        client_id="claude-code",
    )
    assert out["id"] == rule["id"] and out["duplicate"] is True
    assert (out["kind"], out["provenance"], out["sensitivity"]) == ("rule", "owner_words", "normal")
    assert out["warnings"] == [
        f"already stored as {rule['id']} (rule, owner_words); changed: nothing",
        "not modified: the stored row was written by robin, and this token may not write as robin",
    ]
    assert _row(store, rule["id"]) == before and _link_sources(store, rule["id"]) == links_before
    assert [d["id"] for d in store.decisions()] == [rule["id"]]
    assert [d["id"] for d in store.decisions(viewer="pike")] == [rule["id"]]
    # The fleet token keeps the full merge.
    fleet = store.remember_detailed("No bot pays a bill alone", "fact", "pike", tags=["bills"])
    assert fleet["warnings"][0].endswith("changed: tags +bills")


def test_restricted_token_still_merges_into_its_own_bots_row(store: MemoryStore) -> None:
    own = store.remember_detailed(
        "Claude keeps commits small", "fact", "claude-code", client_id="claude-code"
    )
    out = store.remember_detailed(
        "Claude keeps commits small", "fact", "claude-code", tags=["style"], client_id="claude-code"
    )
    assert out["id"] == own["id"] and out["warnings"][0].endswith("changed: tags +style")


def test_l1_explicit_event_date_on_merge(store: MemoryStore) -> None:
    first = store.remember_detailed("Tessa started the new job", "event", "juno")
    assert first["event_date_source"] == "created_at"
    out = store.remember_detailed(
        "Tessa started the new job", "event", "juno", event_date="2026-03-02"
    )
    assert out["id"] == first["id"]
    assert (out["event_date"], out["event_date_source"]) == ("2026-03-02", "explicit")
    assert out["warnings"][0].endswith("changed: event_date")
    stored = _row(store, first["id"])
    assert (stored["event_date"], stored["event_date_source"]) == ("2026-03-02", "explicit")
    again = store.remember_detailed(
        "Tessa started the new job", "event", "juno", event_date="2026-04-01"
    )
    assert again["event_date"] == "2026-03-02" and again["warnings"][0].endswith("changed: nothing")
    assert (
        "event_date 2026-04-01 not applied: the stored row has explicit event_date 2026-03-02"
        in again["warnings"]
    )
    same = store.remember_detailed(
        "Tessa started the new job", "event", "juno", event_date="2026-03-02"
    )
    assert same["warnings"] == [
        f"already stored as {first['id']} (event, bot_inferred); changed: nothing"
    ]


def test_l1_lower_authority_event_date_is_not_applied(store: MemoryStore) -> None:
    robin = store.remember_detailed("Tessa started the new job", "event", "robin", source_ref="c:1")
    out = store.remember_detailed(
        "Tessa started the new job", "event", "pike", event_date="2026-03-02"
    )
    assert out["id"] == robin["id"] and out["event_date_source"] == "created_at"
    assert (
        "event_date not applied: the stored row (event, owner_words) outranks this write"
        in out["warnings"]
    )


def test_l2_upgrade_warns_against_the_final_class(store: MemoryStore) -> None:
    _manual_normal(store, "Jonah pediatrician is Meadowlark")
    out = store.remember_detailed(
        "Jonah pediatrician is Meadowlark", "decision", "robin", source_ref="c:1",
        sensitivity="normal",
    )
    assert out["sensitivity"] == "normal"
    assert not any("ignored" in w for w in out["warnings"])
    raised = store.remember_detailed("Jonah has soccer", "fact", "juno", sensitivity="medical")
    up = store.remember_detailed(
        "Jonah has soccer", "decision", "robin", source_ref="c:2", sensitivity="normal"
    )
    assert up["id"] != raised["id"] and up["sensitivity"] == "medical"
    assert any(
        "sensitivity normal ignored: the row it replaces is medical" in w for w in up["warnings"]
    )


def test_l4_duplicate_match_prefers_the_highest_authority(store: MemoryStore) -> None:
    # Two live rows with the same text: pike's medical row is hidden from abacus, so abacus
    # gets its own row, written later but with more authority.
    low = store.remember_detailed("Jonah has a fever tonight", "fact", "pike")
    high = store.remember_detailed(
        "Jonah has a fever tonight", "fact", "abacus", provenance="owner_words", source_ref="c:1"
    )
    assert low["id"] != high["id"]
    # A privileged bot sees both and merges into the owner_words row.
    merged = store.remember_detailed("Jonah has a fever tonight", "fact", "juno")
    assert merged["id"] == high["id"] and merged["provenance"] == "owner_words"
    up = store.remember_detailed("Jonah has a fever tonight", "decision", "robin", source_ref="c:2")
    assert _row(store, high["id"])["superseded_by"] == up["id"]
    assert _row(store, low["id"])["superseded_by"] is None


def test_l4_ties_go_to_the_oldest_row(store: MemoryStore) -> None:
    newer = store.remember_detailed(
        "Jonah has a fever tonight", "fact", "pike", created_at="2026-02-01T00:00:00Z"
    )
    older = store.remember_detailed(
        "Jonah has a fever tonight", "fact", "abacus", created_at="2026-01-01T00:00:00Z"
    )
    assert newer["id"] != older["id"]
    up = store.remember_detailed("Jonah has a fever tonight", "fact", "robin", source_ref="c:3")
    assert _row(store, older["id"])["superseded_by"] == up["id"]
    assert _row(store, newer["id"])["superseded_by"] is None


def test_l5_supersede_onto_existing_text_reports_inherited_entities(store: MemoryStore) -> None:
    existing = store.remember_detailed("Pizza night is Friday", "fact", "juno")
    old = store.remember_detailed("Pizza night was Thursday", "fact", "juno", entities=["ex7"])
    out = store.supersede_detailed(old["id"], "Pizza night is Friday", "juno")
    assert out["id"] == existing["id"] and out["entities"] == ["ex7"]
    assert out["warnings"][0].endswith(f"changed: entities +ex7, supersedes {old['id']}")
    assert _link_sources(store, existing["id"]) == {"ex7": "inherited"}
    assert _row(store, old["id"])["superseded_by"] == existing["id"]
