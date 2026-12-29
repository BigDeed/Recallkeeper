"""Bubble handoff space: shared rules without a subject, a reserved share
for details, and the current-state priority tag.

All data is invented (garden project), following tests/test_bubbles.py.
"""

from __future__ import annotations

from recallkeeper_mcp.bubbles import compact_size
from recallkeeper_mcp.store import MemoryStore

from .test_bubbles import _bubble, _owner_rule, _project, _texts


# ------------------------------------------------------------------ shared rules without a subject


def test_subjectless_shared_rule_does_not_apply_to_every_bubble(store: MemoryStore) -> None:
    _owner_rule(store, "Always reply to letters within two days", "rule")
    _project(store, "Goal: finish the cold frame", tags=["goal"])
    out = _bubble(store)
    assert "Always reply to letters within two days" not in _texts(out["core"])


def test_subjectless_shared_rule_still_applies_when_tagged_or_matched(store: MemoryStore) -> None:
    _owner_rule(store, "Global rule for every project", "rule", tags=["global"])
    _owner_rule(store, "Rule tagged for the garden", "rule", tags=["garden"], days_ago=29)
    _owner_rule(store, "Rule about the garden", "rule", subject="garden", days_ago=28)
    _owner_rule(store, "Rule about tomato seedlings", "rule", subject="tomato seedlings", days_ago=27)
    _owner_rule(store, "Rule tagged for another project", "rule", tags=["lab"], days_ago=26)
    out = _bubble(store)
    assert _texts(out["core"]) == [
        "Global rule for every project",
        "Rule tagged for the garden",
        "Rule about the garden",
        "Rule about tomato seedlings",
    ]


def test_project_rule_without_subject_is_still_core(store: MemoryStore) -> None:
    store.remember_detailed(
        "Keep the garden gate shut", "rule", "robin", provenance="owner_words", source_ref="chat:2",
        write_scope=__import__("recallkeeper_mcp.scopes", fromlist=["WriteScope"]).WriteScope("project", "garden"),
    )
    out = _bubble(store)
    assert _texts(out["core"]) == ["Keep the garden gate shut"]


# ------------------------------------------------------------------ budget share for details


_places = ["south","north","east","west","front","back","upper","lower","left","right","sunny","shady","inner","outer","far","near","old","new","side","main"]
plants = ["tomatoes","beans","peas","carrots","lettuce","onions","squash","radishes","spinach","kale","beets","peppers","cucumbers","melons","turnips","leeks","chard","basil","mint","dill"]


def _fill_core(store: MemoryStore, n: int = 14) -> None:
    topics = [
        "keep the gate shut", "label every seed tray", "water before noon", "wear gloves when pruning",
        "store bulbs in the shed", "rake the north path", "cover seedlings before frost",
        "oil the wheelbarrow", "check the rain barrel", "tie up the bean poles", "sweep the potting bench",
        "note frost dates in the log", "wash the clay pots", "stack the empty crates",
    ]
    for i in range(n):
        _owner_rule(
            store, f"Global rule {i}: {topics[i]}. " + f"Everyone {topics[i]} on schedule. " * 4,
            "rule", tags=["global"], days_ago=60 - i,
        )


def _fill_details(store: MemoryStore) -> None:
    _project(store, "Goal: " + "finish the raised beds before spring. " * 3, tags=["goal"])
    _project(store, "Current state: " + "two beds are built and one is planned. " * 3, tags=["current-state"])
    _project(store, "Blocker: " + "the lumber delivery is late this week. " * 3, tags=["blocker"])
    _project(store, "Next step: " + "order the remaining boards on Monday. " * 3, tags=["next-step"])


def test_large_core_leaves_about_half_the_budget_for_details(store: MemoryStore) -> None:
    _fill_core(store)
    _fill_details(store)
    out = _bubble(store, budget=4096)
    assert compact_size(out) <= 4096
    assert out["core"], "some core still shows"
    shown = _texts(out["details"])
    assert any(t.startswith("Goal:") for t in shown)
    assert any(t.startswith("Blocker:") for t in shown)
    assert out["status"] == "partial"


def test_small_details_let_core_use_the_rest(store: MemoryStore) -> None:
    _fill_core(store)
    _project(store, "Goal: finish the beds", tags=["goal"])
    out = _bubble(store, budget=4096)
    assert _texts(out["details"]) == ["Goal: finish the beds"]
    # Core takes well more than half once details leave room.
    core_only = compact_size({**out, "details": []})
    assert core_only > 4096 // 2
    assert len(out["core"]) >= 6


def test_small_core_lets_details_use_the_rest(store: MemoryStore) -> None:
    _owner_rule(store, "Global short rule", "rule", tags=["global"])
    for i in range(20):
        _project(store, f"Tomato seedlings: plant the {plants[i]} along the {_places[i]} fence before the weekend market")
    out = _bubble(store, budget=4096)
    assert _texts(out["core"]) == ["Global short rule"]
    assert len(out["details"]) >= 8
    assert compact_size({**out, "core": []}) > 4096 // 2


def test_budget_share_never_exceeds_budget_at_minimum(store: MemoryStore) -> None:
    _fill_core(store, 6)
    _fill_details(store)
    out = _bubble(store, budget=512)
    assert compact_size(out) <= 512


# ------------------------------------------------------------------ current-state priority tag


def test_current_state_is_a_priority_tag(store: MemoryStore) -> None:
    _project(store, "Current state: two beds are built", tags=["current-state"])
    _project(store, "Finish the cold frame before frost", tags=["goal"])
    _project(store, "The gate hinge is broken", tags=["blocker"])
    out = _bubble(store, topic="quantum plumbing")
    tags = [i["tags"][0] for i in out["details"]]
    assert "current-state" in tags
    assert tags.index("goal") < tags.index("current-state") < tags.index("blocker")


def test_current_state_does_not_change_project_brief(store: MemoryStore) -> None:
    from datetime import datetime, timedelta, timezone

    old = (datetime.now(timezone.utc) - timedelta(days=30)).replace(microsecond=0).isoformat()
    _project(store, "Current state: an old status line", tags=["current-state"], created_at=old)
    from recallkeeper_mcp.scopes import call_scope

    with call_scope("garden", None):
        brief = store.brief(viewer="otto", client_id="fleet")
    assert "an old status line" not in str(brief.get("recent"))
