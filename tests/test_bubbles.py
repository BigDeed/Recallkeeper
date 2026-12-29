"""The managed bubble compiler: core packing, eligible-only ranking,
fallback and conflict semantics (see bubbles.py and MemoryStore.bubble).

Bots and the owner come from the invented test profile: robin is the
owner, pike, otto and bram are ordinary bots.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from recallkeeper_mcp.bubbles import compact_size
from recallkeeper_mcp.client_policy import FLEET_DEFAULT, ClientPolicy, install_policies
from recallkeeper_mcp.scopes import ScopeError, WriteScope
from recallkeeper_mcp.store import MemoryStore

from .test_audit import BowEmbeddings


@pytest.fixture
def bow_store(tmp_path: Path) -> MemoryStore:
    mem = MemoryStore(tmp_path / "bubbles.db", BowEmbeddings(model_name="bow", enabled=True, _model=None))
    yield mem
    mem.close()

PROJECT = WriteScope("project", "garden")
OTHER_PROJECT = WriteScope("project", "lab")


def _ago(days: float) -> str:
    return (datetime.now(timezone.utc) - timedelta(days=days)).replace(microsecond=0).isoformat()


def _bubble(store: MemoryStore, **kw):
    args = {"project": "garden", "topic": "tomato seedlings", "viewer": "otto", "client_id": "fleet"}
    args.update(kw)
    return store.bubble(**args)


def _owner_rule(store: MemoryStore, text: str, kind: str = "rule", days_ago: float = 30, **kw) -> str:
    return store.remember(
        text, kind, "robin", provenance="owner_words", source_ref="chat:1",
        created_at=_ago(days_ago), **kw,
    )


def _project(store: MemoryStore, text: str, bot: str = "pike", **kw) -> str:
    return store.remember_detailed(text, kw.pop("kind", "fact"), bot, write_scope=PROJECT, **kw)["id"]


def _texts(items: list[dict]) -> list[str]:
    return [i["text"] for i in items]


# ------------------------------------------------------------------ the shape


def test_empty_bubble_shape_and_no_internal_references(store: MemoryStore) -> None:
    out = _bubble(store)
    assert set(out) == {"version", "status", "core", "details", "follow_up", "mode", "cursor"}
    assert out["version"] == 1 and out["status"] == "empty"
    assert out["core"] == [] and out["details"] == [] and out["follow_up"] is None
    assert out["mode"] == "full" and len(out["cursor"]) == 16
    _project(store, "Water the tomato seedlings twice a week")
    _owner_rule(store, "Never water the seedlings at night")
    out = _bubble(store)
    assert out["status"] == "ok" and out["version"] == 1
    assert set(out) == {"version", "status", "core", "details", "follow_up", "mode", "cursor"}
    assert out["mode"] == "full" and len(out["cursor"]) == 16
    for item in [*out["core"], *out["details"]]:
        assert set(item) <= {"text", "kind", "source", "provenance", "when", "tags", "unresolved", "expires_at"}
        assert {"text", "kind", "source", "provenance", "when"} <= set(item)
    assert compact_size(out) <= 2000


def test_bubble_needs_a_valid_project(store: MemoryStore) -> None:
    with pytest.raises(ScopeError):
        _bubble(store, project="")
    with pytest.raises(ScopeError):
        _bubble(store, project="Not OK")
    with pytest.raises(ScopeError):
        _bubble(store, project=None)


def test_bubble_is_read_only_and_deterministic(store: MemoryStore) -> None:
    _project(store, "Water the tomato seedlings twice a week")
    before = store._conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
    first = _bubble(store)
    assert _bubble(store) == first
    assert store._conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0] == before


# ------------------------------------------------------------------ core packing


def test_core_keeps_old_owner_rules_and_decisions(store: MemoryStore) -> None:
    """Stable governed material is not a recency contest: a rule from
    long before every project row still leads, rules before decisions."""
    _owner_rule(store, "Never water the seedlings at night", "rule", days_ago=90, tags=["global"])
    _owner_rule(store, "Seedlings go out in May not April", "decision", days_ago=80, subject="tomato seedlings")
    for n in range(6):
        _project(store, f"Tomato seedlings note number {n} about watering cans", created_at=_ago(n))
    out = _bubble(store)
    assert _texts(out["core"]) == [
        "Never water the seedlings at night",
        "Seedlings go out in May not April",
    ]
    assert [i["kind"] for i in out["core"]] == ["rule", "decision"]


def test_shared_owner_rules_apply_but_shared_notes_do_not(store: MemoryStore) -> None:
    _owner_rule(store, "Always label the seed trays", tags=["global"])
    store.remember("A shared tomato fact that is not governed", "fact", "pike")
    store.remember("A shared note about tomato seedlings", "fact", "pike", tags=["blocker"])
    out = _bubble(store)
    assert _texts(out["core"]) == ["Always label the seed trays"]
    assert "A shared tomato fact that is not governed" not in _texts(out["details"])
    assert "A shared note about tomato seedlings" not in _texts(out["details"])


def test_project_owner_decision_is_core(store: MemoryStore) -> None:
    mid = store.remember_detailed(
        "Beds are numbered from the gate", "decision", "robin", write_scope=PROJECT,
        provenance="owner_words", source_ref="chat:9",
    )["id"]
    assert mid
    out = _bubble(store, topic="beds")
    assert _texts(out["core"]) == ["Beds are numbered from the gate"]


def test_budget_packs_whole_items_and_reports_partial(store: MemoryStore) -> None:
    _owner_rule(store, "Rule one: " + "keep the gate shut " * 10, tags=["global"])
    _owner_rule(store, "Rule two: " + "label every tray " * 10, days_ago=20, tags=["global"])
    _owner_rule(store, "Rule three: " + "water before noon " * 10, days_ago=10, tags=["global"])
    out = _bubble(store, budget=512)
    assert compact_size(out) <= 512
    assert out["status"] == "partial" and out["follow_up"]
    assert "recall" in out["follow_up"]
    # Nothing was cut in half: every shown text is a stored text verbatim.
    stored = {r[0] for r in store._conn.execute("SELECT content FROM memories")}
    assert all(i["text"] in stored for i in out["core"])


def test_budget_is_clamped_to_the_contract_range(store: MemoryStore) -> None:
    _project(store, "Water the tomato seedlings twice a week")
    assert compact_size(_bubble(store, budget=10)) <= 512
    big = _bubble(store, budget=10**9)
    assert compact_size(big) <= 8192


# ------------------------------------------------------------------ eligibility first


def test_only_normal_project_rows_for_any_viewer(store: MemoryStore) -> None:
    keep = _project(store, "Water the tomato seedlings twice a week")
    _project(store, "Tomato seedlings clinic appointment", sensitivity="medical")
    store.remember_detailed("Tomato seedlings private note", "fact", "pike", write_scope=WriteScope("private"))
    store.remember_detailed(
        "Tomato seedlings session note", "fact", "pike",
        write_scope=WriteScope("session", "run-1", _ago(-1)),
    )
    _owner_rule(store, "A medical tomato rule should not show", sensitivity="medical")
    for viewer in ("otto", "robin", "juno"):
        out = _bubble(store, viewer=viewer)
        assert [i["text"] for i in out["details"]] == ["Water the tomato seedlings twice a week"]
        assert out["core"] == []
    assert keep


def test_hidden_rows_change_nothing(store: MemoryStore) -> None:
    """Ordering, coverage and flags are computed after eligibility, so
    adding rows the gate excludes leaves the bubble byte-identical."""
    _project(store, "The tomato seedlings budget is $50", subject="seedling budget")
    _owner_rule(store, "Spend at most $50 on seedlings", "decision")
    before = _bubble(store, topic="seedling budget")
    _project(store, "The tomato seedlings budget is $999", subject="seedling budget", sensitivity="medical")
    store.remember_detailed(
        "The tomato seedlings budget is $999", "fact", "pike", write_scope=WriteScope("private"),
        subject="seedling budget",
    )
    old = _project(store, "The tomato seedlings budget was $10", subject="seedling budget")
    store.supersede(old, "The tomato seedlings budget is $999", "pike")
    expired = store.remember_detailed(
        "The tomato seedlings budget is $999", "fact", "pike",
        write_scope=WriteScope("project", "garden", _ago(1)), subject="seedling budget",
    )["id"]
    assert expired
    after = _bubble(store, topic="seedling budget")
    assert after == before
    assert all(not i["unresolved"] for i in [*after["core"], *after["details"]])


def test_expired_and_other_project_rows_are_out(store: MemoryStore) -> None:
    store.remember_detailed(
        "Water the tomato seedlings in the lab", "fact", "otto", write_scope=OTHER_PROJECT,
    )
    store.remember_detailed(
        "Water the tomato seedlings yesterday", "fact", "pike",
        write_scope=WriteScope("project", "garden", _ago(1)),
    )
    assert _bubble(store)["status"] == "empty"


# ------------------------------------------------------------------ ranking and fallback


def test_keyword_ranking_over_project_rows(store: MemoryStore) -> None:
    _project(store, "Water the tomato seedlings twice a week", created_at=_ago(5))
    _project(store, "Tomato seedlings tomato seedlings tomato feeding plan", created_at=_ago(4))
    _project(store, "The shed door sticks in winter", created_at=_ago(3))
    out = _bubble(store)
    assert out["details"]
    assert "The shed door sticks in winter" not in _texts(out["details"])


def test_like_fallback_for_a_partial_word(store: MemoryStore) -> None:
    """Embeddings are disabled in this fixture, so a partial word reaches
    the LIKE fallback exactly as in recall."""
    _project(store, "The Harborlight lantern is charged")
    out = _bubble(store, topic="Harborl")
    assert _texts(out["details"]) == ["The Harborlight lantern is charged"]


def test_semantic_ranking_uses_only_eligible_rows(bow_store: MemoryStore) -> None:
    _project(bow_store, "Tomato seedlings watering schedule for spring")
    for n in range(6):
        _project(bow_store, f"Unrelated ledger entry kappa{n} zeta{n} omega{n}")
    out = _bubble(bow_store)
    assert _texts(out["details"]) == ["Tomato seedlings watering schedule for spring"]
    # A hidden row that matches far better must not move the ranking or
    # the statistics: the bubble stays byte-identical.
    _project(
        bow_store, "Tomato seedlings watering schedule tomato seedlings watering",
        sensitivity="medical",
    )
    assert _bubble(bow_store) == out


def test_no_topic_match_is_empty_not_invented(store: MemoryStore) -> None:
    _project(store, "Water the tomato seedlings twice a week")
    out = _bubble(store, topic="quantum plumbing")
    assert out["details"] == [] and out["status"] == "empty"
    assert out["core"] == []


def test_priority_tags_surface_without_a_topic_match(store: MemoryStore) -> None:
    _project(store, "Finish the cold frame before frost", tags=["goal"])
    _project(store, "The gate hinge is broken", tags=["blocker"])
    _project(store, "Mulching with straw rotted the stems", tags=["failed-attempt"])
    _project(store, "Order more seed trays", tags=["next-step"])
    _project(store, "An ordinary tomato note", tags=["misc"])
    out = _bubble(store, topic="quantum plumbing")
    assert [i["tags"][0] for i in out["details"]] == ["goal", "blocker", "failed-attempt", "next-step"]


# ------------------------------------------------------------------ conflicts


def test_explicit_conflicting_project_evidence_is_unresolved(store: MemoryStore) -> None:
    """Pending flags come from shared-only audits, so two project rows
    that disagree on a value must be caught from the rows themselves."""
    _project(store, "The seedling budget is $50 this spring", subject="seedling budget")
    _project(store, "The seedling budget is $80 this spring", subject="seedling budget")
    out = _bubble(store, topic="seedling budget")
    assert len(out["details"]) == 2
    assert all(i["unresolved"] for i in out["details"])
    assert out["follow_up"] and "ask" in out["follow_up"]


def test_complementary_rows_on_one_subject_are_not_a_conflict(store: MemoryStore) -> None:
    _project(store, "Water the seedlings in the morning", subject="seedling care")
    _project(store, "Feed the seedlings once a week", subject="seedling care")
    out = _bubble(store, topic="seedlings")
    assert out["details"] and all(not i["unresolved"] for i in out["details"])


def test_pending_flag_marks_only_wholly_eligible_conflicts(store: MemoryStore) -> None:
    a = _project(store, "The lantern battery lasts all night", subject="lantern")
    b = _project(store, "The lantern battery lasts all week", subject="lantern")
    hidden = store.remember_detailed(
        "A private lantern note", "fact", "pike", write_scope=WriteScope("private"), subject="lantern",
    )["id"]

    def flag(ids: list[str]) -> None:
        store._conn.execute(
            "INSERT INTO pending_review (fingerprint, flag_type, severity, memory_ids, summary,"
            " detail, status, created_at, last_seen_at) VALUES (?, 'conflict', 'medium', ?, 'x', '{}',"
            " 'pending', ?, ?)",
            (f"fp-{'-'.join(sorted(ids))}", json.dumps(ids), _ago(0), _ago(0)),
        )
        store._conn.commit()

    flag([a, hidden])
    out = _bubble(store, topic="lantern")
    assert all(not i["unresolved"] for i in out["details"])
    flag([a, b])
    out = _bubble(store, topic="lantern")
    assert all(i["unresolved"] for i in out["details"])


def test_shared_rules_must_apply_to_the_project(store: MemoryStore) -> None:
    """Shared is a visibility class, not a relevance claim: an unrelated
    shared decision and a shared rule with no subject stay out, while a
    rule on the topic's subject and a project-tagged rule join, after
    project rows."""
    _owner_rule(store, "The car gets serviced every spring", "decision", subject="car care")
    _owner_rule(store, "Always wash hands before handling seeds", "rule")
    _owner_rule(store, "Tomato seedlings need light all day", "rule", subject="tomato seedlings")
    _owner_rule(store, "Compost goes on the north bed", "rule", subject="soil", tags=["garden"])
    store.remember_detailed(
        "Beds are numbered from the gate", "decision", "robin", write_scope=PROJECT,
        provenance="owner_words", source_ref="chat:9",
    )
    out = _bubble(store)
    assert _texts(out["core"]) == [
        "Beds are numbered from the gate",
        "Tomato seedlings need light all day",
        "Compost goes on the north bed",
    ]


def test_item_carries_its_expiry(store: MemoryStore) -> None:
    expires = _ago(-5)
    store.remember_detailed(
        "Water the tomato seedlings twice a week", "fact", "pike",
        write_scope=WriteScope("project", "garden", expires),
    )
    out = _bubble(store)
    assert out["details"][0]["expires_at"] == expires


def test_unresolved_survives_the_conflicting_row_not_fitting(store: MemoryStore) -> None:
    pad = " with careful notes on every tray and bed and row"
    _project(store, "The seedling budget is $50" + pad * 4, subject="seedling budget")
    _project(store, "The seedling budget is $80" + pad * 4, subject="seedling budget")
    out = _bubble(store, topic="seedling budget", budget=512)
    assert out["status"] == "partial"
    assert len([*out["core"], *out["details"]]) == 1
    assert (out["core"] or out["details"])[0]["unresolved"]


def test_denial_only_partial_has_no_misleading_follow_up(store: MemoryStore) -> None:
    _owner_rule(store, "Never water the seedlings at night")
    out = _bubble(store, topic="tomato " * 2000, denied=frozenset({"recall"}))
    assert out["status"] == "partial"
    assert out["follow_up"] is None
    assert compact_size(out) <= 2000


def test_follow_up_drops_control_characters(store: MemoryStore) -> None:
    _project(store, "The seedling budget is $50 this spring", subject="seedling budget", tags=["blocker"])
    _project(store, "The seedling budget is $80 this spring", subject="seedling budget", tags=["blocker"])
    out = _bubble(store, topic="seedling\x00\x1f budget\x7f " + "x" * 500)
    assert out["follow_up"] is not None
    assert all(c.isprintable() or c == " " for c in out["follow_up"])
    assert len(out["follow_up"]) < 160 and compact_size(out) <= 512 + 1500


def test_expiry_boundary_is_exact(store: MemoryStore) -> None:
    now = datetime.now(timezone.utc).replace(microsecond=0)
    fmt = lambda dt: dt.isoformat()  # noqa: E731
    for label, when in (("past", now - timedelta(seconds=1)), ("at", now), ("future", now + timedelta(seconds=30))):
        store.remember_detailed(
            f"Water the tomato seedlings {label}", "fact", "pike",
            write_scope=WriteScope("project", "garden", fmt(when)),
        )
    out = _bubble(store)
    assert _texts(out["details"]) == ["Water the tomato seedlings future"]


def test_blank_subject_shared_decision_needs_a_tag(store: MemoryStore) -> None:
    _owner_rule(store, "Always label the seed trays", "rule")
    _owner_rule(store, "Buy the blue trays not the red ones", "decision")
    _owner_rule(store, "Buy the green trays", "decision", tags=["garden"])
    out = _bubble(store)
    assert _texts(out["core"]) == ["Buy the green trays"]


def test_ranked_overflow_is_partial(store: MemoryStore) -> None:
    for n in range(55):
        _project(store, f"Tomato seedlings watering note {n} for the spring beds")
    out = _bubble(store, budget=8192)
    assert out["status"] == "partial" and out["details"]
    assert len(out["details"]) <= 48  # the sentinel row itself is truncated


def test_sentinel_row_marks_a_conflict_without_being_shown(store: MemoryStore) -> None:
    topic = "seedling budget tomato watering spring"
    _project(store, f"{topic} is $50", subject="seedling budget")
    for n in range(47):
        _project(store, f"{topic} filler {n} for the beds")
    _project(store, "Seedling is $80", subject="seedling budget")
    out = _bubble(store, topic=topic, budget=8192)
    assert out["status"] == "partial"
    assert "Seedling is $80" not in _texts(out["details"])
    partner = [i for i in out["details"] if i["text"].endswith("is $50")]
    assert partner and partner[0]["unresolved"]


def test_a_fitting_core_rule_survives_its_follow_up(store: MemoryStore) -> None:
    _owner_rule(store, "Critical rule: " + "keep the gate shut and label every tray. " * 5, tags=["global"])
    _owner_rule(store, "Second rule: " + "a much longer rule that cannot also fit here. " * 12, days_ago=20, tags=["global"])
    out = _bubble(store, budget=512)
    assert compact_size(out) <= 512
    assert len(out["core"]) == 1 and out["core"][0]["text"].startswith("Critical rule:")
    assert out["follow_up"] == "Run recall."


def test_shared_subject_match_is_exact(store: MemoryStore) -> None:
    _owner_rule(store, "Feed the beds weekly", "rule", subject="garden, beds")
    _owner_rule(store, "Feed only in spring", "rule", subject="garden")
    out = _bubble(store)  # project garden, topic "tomato seedlings"
    assert _texts(out["core"]) == ["Feed only in spring"]


def test_denied_decisions_neither_show_nor_rank(store: MemoryStore) -> None:
    _project(store, "Water the tomato seedlings twice a week")
    before = _bubble(store, denied=frozenset({"decisions"}))
    store.remember_detailed(
        "Tomato seedlings tomato seedlings tomato seedlings decision", "decision", "robin",
        write_scope=PROJECT, provenance="owner_words", source_ref="chat:9",
    )
    after = _bubble(store, denied=frozenset({"decisions"}))
    assert after == before
    assert after["core"] == []
    assert all("decision" not in i["text"] for i in after["details"])


def test_review_cards_denial_skips_pending_flags(store: MemoryStore) -> None:
    a = _project(store, "The lantern battery lasts all night", subject="lantern")
    b = _project(store, "The lantern battery lasts all week", subject="lantern")
    store._conn.execute(
        "INSERT INTO pending_review (fingerprint, flag_type, severity, memory_ids, summary,"
        " detail, status, created_at, last_seen_at) VALUES ('fp-lantern', 'conflict', 'medium', ?,"
        " 'x', '{}', 'pending', ?, ?)",
        (json.dumps([a, b]), _ago(0), _ago(0)),
    )
    store._conn.commit()
    out = _bubble(store, topic="lantern", denied=frozenset({"review_cards"}))
    assert out["details"] and all(not i["unresolved"] for i in out["details"])


# ------------------------------------------------------------------ denials and policy


def test_denied_parts_are_left_out(store: MemoryStore) -> None:
    _owner_rule(store, "Never water the seedlings at night", tags=["global"])
    _project(store, "Water the tomato seedlings twice a week")
    out = _bubble(store, denied=frozenset({"decisions"}))
    assert out["core"] == [] and out["details"]
    out = _bubble(store, denied=frozenset({"recall"}))
    assert out["core"] and out["details"] == []
    assert _bubble(store, denied=frozenset({"brief"}))["status"] == "unavailable"
    assert _bubble(store, denied=frozenset({"recall", "decisions"}))["status"] == "unavailable"


def test_project_the_token_may_not_use_is_refused(store: MemoryStore) -> None:
    _project(store, "Water the tomato seedlings twice a week")
    install_policies({
        "fleet": FLEET_DEFAULT,
        "gardener": ClientPolicy(
            client_id="gardener", allowed_bots=frozenset({"bram"}), owner_words=False,
            sensitivity_read=frozenset(), write=True, tools_denied=frozenset(),
            projects=frozenset({"lab"}),
        ),
    })
    try:
        with pytest.raises(ValueError, match="may not use project"):
            _bubble(store, viewer="bram", client_id="gardener")
    finally:
        install_policies({"fleet": FLEET_DEFAULT})


# ------------------------------------------------------------------ phase 2: cursor, trails, overlap


def test_bubble_cursor_is_stable_16_hex_and_since_short_circuits(bow_store: MemoryStore) -> None:
    _owner_rule(bow_store, "Never water the seedlings at night")
    _project(bow_store, "Water the tomato seedlings twice a week")
    first = _bubble(bow_store)
    second = _bubble(bow_store)
    assert first["mode"] == "full" and second["mode"] == "full"
    assert first["cursor"] == second["cursor"] and len(first["cursor"]) == 16
    assert first["cursor"] == first["cursor"].lower()
    assert set(first["cursor"]) <= set("0123456789abcdef")

    again = _bubble(bow_store, since=first["cursor"])
    assert again["mode"] == "unchanged"
    assert again["cursor"] == first["cursor"]
    assert again["core"] == [] and again["details"] == []
    assert again["status"] == first["status"]
    assert again["follow_up"] is None
    assert compact_size(again) < compact_size(first)


def test_bad_or_mismatched_since_rebuilds_full(bow_store: MemoryStore) -> None:
    _project(bow_store, "Water the tomato seedlings twice a week")
    first = _bubble(bow_store)
    for bad in ("not-a-cursor", "0" * 15, "0" * 64, ""):
        out = _bubble(bow_store, since=bad)
        assert out["mode"] == "full"
        assert out["details"]
    _owner_rule(bow_store, "Never water the seedlings at night", tags=["global"])
    changed = _bubble(bow_store, since=first["cursor"])
    assert changed["mode"] == "full"
    assert changed["cursor"] != first["cursor"]
    assert any("night" in i["text"] for i in changed["core"])


def test_cursor_changes_when_conflict_flips_unresolved_under_tight_budget(store: MemoryStore) -> None:
    topic = "seedling budget tomato watering spring"
    _project(store, f"{topic} is $50", subject="seedling budget")
    for n in range(47):
        _project(store, f"{topic} filler {n} for the beds")
    first = _bubble(store, topic=topic, budget=8192)
    partner_before = [i for i in first["details"] if i["text"].endswith("is $50")]
    assert partner_before and not partner_before[0]["unresolved"]

    # Adding one contradicting row past the pool flips unresolved=True on the
    # already-packed item without appearing in details itself.
    _project(store, "Seedling is $80", subject="seedling budget")
    after = _bubble(store, topic=topic, budget=8192, since=first["cursor"])
    assert after["mode"] == "full"
    assert after["cursor"] != first["cursor"]
    assert "Seedling is $80" not in _texts(after["details"])
    partner_after = [i for i in after["details"] if i["text"].endswith("is $50")]
    assert partner_after and partner_after[0]["unresolved"]


def test_unavailable_bubble_has_empty_cursor_and_never_matches_since(store: MemoryStore) -> None:
    out = _bubble(store, denied=frozenset({"brief"}), since="")
    assert out["status"] == "unavailable"
    assert out["mode"] == "full"
    assert out["cursor"] == ""


def test_rejected_path_outranks_topic_filler_and_keeps_retry_when(bow_store: MemoryStore) -> None:
    _owner_rule(bow_store, "Never water the seedlings at night")
    _project(
        bow_store,
        "Do not repeat: soak. Retry when: the tray is dry. Night soak burned the tomatoes.",
        tags=["rejected-path"],
    )
    _project(bow_store, "The greenhouse fan hummed at noon")
    out = _bubble(bow_store, topic="fan")
    texts = _texts(out["details"])
    assert any("Do not repeat: soak" in t for t in texts)
    assert any("Retry when: the tray is dry" in t for t in texts)
    assert "rejected-path" in out["details"][0]["tags"]


def test_outgoing_overlap_includes_tagged_foreign_project_row(bow_store: MemoryStore) -> None:
    _owner_rule(bow_store, "Never water the seedlings at night")
    _project(bow_store, "Water the tomato seedlings twice a week", tags=["applies-to-lab"])
    bow_store.remember_detailed(
        "Lab soil stays at forty units", "fact", "pike", write_scope=OTHER_PROJECT,
        tags=["goal"],
    )
    out = _bubble(bow_store, project="garden")
    assert any("forty units" in t for t in _texts(out["details"]))


def test_incoming_overlap_includes_foreign_row_tagged_applies_to_project_without_leaking_siblings(
    bow_store: MemoryStore,
) -> None:
    _project(bow_store, "Water the tomato seedlings twice a week")
    bow_store.remember_detailed(
        "Lab valve pressure limit applies to garden beds",
        "fact", "pike", write_scope=OTHER_PROJECT, tags=["applies-to-garden"],
    )
    bow_store.remember_detailed(
        "Lab owner rule for garden frost covers",
        "rule", "robin", write_scope=OTHER_PROJECT, provenance="owner_words",
        source_ref="chat:lab-1", tags=["applies-to-garden"],
    )
    bow_store.remember_detailed(
        "Lab untagged sibling secret target nine",
        "fact", "pike", write_scope=OTHER_PROJECT, tags=["goal"],
    )
    out = _bubble(bow_store, project="garden")
    core_texts = _texts(out["core"])
    detail_texts = _texts(out["details"])
    assert "Lab owner rule for garden frost covers" in core_texts
    assert "Lab valve pressure limit applies to garden beds" in detail_texts
    assert all("sibling secret target nine" not in t for t in [*core_texts, *detail_texts])


def test_overlap_skips_foreign_project_the_token_cannot_use(bow_store: MemoryStore) -> None:
    install_policies({
        "fleet": FLEET_DEFAULT,
        "narrow": ClientPolicy(
            client_id="narrow", allowed_bots=frozenset({"otto", "pike", "robin"}),
            owner_words=False, sensitivity_read=frozenset(), write=True,
            tools_denied=frozenset(), projects=frozenset({"garden"}),
        ),
    })
    try:
        _project(bow_store, "Water the tomato seedlings twice a week", tags=["applies-to-lab"])
        bow_store.remember_detailed(
            "Lab outgoing goal stays at forty units", "fact", "pike",
            write_scope=OTHER_PROJECT, tags=["goal"],
        )
        bow_store.remember_detailed(
            "Lab incoming note tagged for garden", "fact", "pike",
            write_scope=OTHER_PROJECT, tags=["applies-to-garden"],
        )
        bow_store.remember_detailed(
            "Lab incoming rule tagged for garden", "rule", "robin",
            write_scope=OTHER_PROJECT, provenance="owner_words",
            source_ref="chat:lab-2", tags=["applies-to-garden"],
        )
        out = _bubble(bow_store, client_id="narrow")
        blob = " ".join(_texts([*out["core"], *out["details"]]))
        assert "forty units" not in blob
        assert "Lab incoming note" not in blob
        assert "Lab incoming rule" not in blob
    finally:
        install_policies({"fleet": FLEET_DEFAULT})


def test_similar_name_without_tag_does_not_overlap(bow_store: MemoryStore) -> None:
    bow_store.remember_detailed(
        "North garden uses plot=north", "fact", "pike",
        write_scope=WriteScope("project", "north-garden"), tags=["next-step"],
    )
    bow_store.remember_detailed(
        "Lab uses plot=lab", "fact", "pike",
        write_scope=WriteScope("project", "north-garden-lab"), tags=["next-step"],
    )
    out = _bubble(bow_store, project="north-garden", topic="bed layout")
    blob = " ".join(_texts([*out["core"], *out["details"]]))
    assert "plot=north" in blob
    assert "plot=lab" not in blob


# ------------------------------------------------------------------ phase 3


def test_legacy_shared_rows_bridge_behind_native_project_rows(bow_store: MemoryStore) -> None:
    native = _project(bow_store, "Native garden watering note", tags=["next-step"])
    assert native
    bow_store.remember(
        "Legacy shared garden note by subject", "fact", "pike", subject="garden",
        created_at=_ago(40),
    )
    bow_store.remember(
        "Legacy shared garden blocker by tag", "fact", "otto", tags=["garden", "blocker"],
        created_at=_ago(35),
    )
    bow_store.remember(
        "Unrelated shared household note about porch paint", "fact", "juno",
        subject="porch", created_at=_ago(1),
    )
    out = _bubble(bow_store, project="garden", topic="watering")
    details = _texts(out["details"])
    assert "Native garden watering note" in details
    assert "Legacy shared garden blocker by tag" in details
    assert "Legacy shared garden note by subject" in details
    assert all("porch paint" not in t for t in details)
    # Native project row leads the legacy rows.
    assert details.index("Native garden watering note") < details.index("Legacy shared garden note by subject")


def test_legacy_shared_hidden_rows_do_not_change_bubble_or_cursor(tmp_path: Path) -> None:
    emb = BowEmbeddings(model_name="bow", enabled=True, _model=None)
    full = MemoryStore(tmp_path / "full-legacy.db", emb)
    plain = MemoryStore(tmp_path / "plain-legacy.db", emb)
    install_policies({
        "fleet": FLEET_DEFAULT,
        "restricted": ClientPolicy(
            client_id="restricted", allowed_bots=frozenset({"claude-code"}),
            owner_words=False, sensitivity_read=frozenset(), write=True,
            tools_denied=frozenset(), projects=None,
        ),
    })
    try:
        for s, inc in ((full, True), (plain, False)):
            _project(s, "Garden tomato hose note", created_at=_ago(10))
            s.remember("Legacy visible garden note", "fact", "pike", subject="garden", created_at=_ago(20))
            if inc:
                s.remember(
                    "Legacy medical garden note", "fact", "juno",
                    subject="garden", sensitivity="medical", created_at=_ago(5),
                )
        a = _bubble(full, viewer="claude-code", client_id="restricted")
        b = _bubble(plain, viewer="claude-code", client_id="restricted")
        assert a == b
        assert all("medical" not in t for t in _texts(a["details"]))
    finally:
        install_policies({"fleet": FLEET_DEFAULT})
        full.close()
        plain.close()


def test_stale_next_steps_capped_at_three_while_conflicts_survive(bow_store: MemoryStore) -> None:
    for i in range(6):
        _project(
            bow_store, f"Next step {i} for garden beds",
            tags=["next-step"], created_at=_ago(6 - i),
        )
    out = _bubble(bow_store, project="garden", topic="beds", budget=8192)
    step_texts = [i["text"] for i in out["details"] if "next-step" in i["tags"]]
    assert len(step_texts) == 3
    assert step_texts == [
        "Next step 5 for garden beds",
        "Next step 4 for garden beds",
        "Next step 3 for garden beds",
    ]
    assert out["status"] == "ok"

    # Older conflicting next-steps must never be pruned away.
    _project(
        bow_store, "Old step A costs $40", subject="old cost",
        tags=["next-step"], created_at=_ago(30),
    )
    _project(
        bow_store, "Old step B costs $90", subject="old cost",
        tags=["next-step"], created_at=_ago(29),
    )
    out2 = _bubble(bow_store, project="garden", topic="beds", budget=8192)
    texts2 = _texts(out2["details"])
    assert "Old step A costs $40" in texts2
    assert "Old step B costs $90" in texts2


def test_remember_warns_on_duplicate_active_goal_or_next_step(bow_store: MemoryStore) -> None:
    first_goal = bow_store.remember_detailed(
        "Goal for garden: grow tomatoes", "fact", "pike",
        write_scope=PROJECT, subject="tomatoes", tags=["goal"],
    )
    second_goal = bow_store.remember_detailed(
        "Goal for garden: grow peppers", "fact", "pike",
        write_scope=PROJECT, subject="tomatoes", tags=["goal"],
    )
    assert any(first_goal["id"] in w and "goal" in w for w in second_goal["warnings"])

    first_step = bow_store.remember_detailed(
        "Next step for garden: water beds", "fact", "pike",
        write_scope=PROJECT, subject="garden", tags=["next-step"],
    )
    second_step = bow_store.remember_detailed(
        "Next step for garden: stake vines", "fact", "pike",
        write_scope=PROJECT, subject="garden", tags=["next-step"],
    )
    assert any(first_step["id"] in w and "next-step" in w for w in second_step["warnings"])


def test_open_conflict_review_card_surfaces_in_follow_up_and_cursor(store: MemoryStore) -> None:
    a = _project(store, "The lantern battery lasts all night", subject="lantern")
    b = _project(store, "The lantern battery lasts all week", subject="lantern")
    store._conn.execute(
        "INSERT INTO pending_review (fingerprint, flag_type, severity, memory_ids, summary,"
        " detail, status, created_at, last_seen_at) VALUES ('fp-card', 'conflict', 'medium', ?,"
        " 'x', '{}', 'pending', ?, ?)",
        (json.dumps([a, b]), _ago(0), _ago(0)),
    )
    store._conn.commit()
    allowed = _bubble(store, topic="lantern")
    assert allowed["follow_up"] is not None and "review_cards" in allowed["follow_up"]
    denied = _bubble(store, topic="lantern", denied=frozenset({"review_cards"}))
    assert denied["follow_up"] is None or "review_cards" not in denied["follow_up"]

    store._conn.execute("UPDATE pending_review SET status = 'resolved' WHERE fingerprint = 'fp-card'")
    store._conn.commit()
    after = _bubble(store, topic="lantern", since=allowed["cursor"])
    assert after["mode"] == "full"
    assert after["cursor"] != allowed["cursor"]
    assert after["follow_up"] is None or "review_cards" not in after["follow_up"]
