from __future__ import annotations

import pytest

from recallkeeper_mcp.dates import (
    extract_event_date_detail,
    resolve_event_date,
)
from recallkeeper_mcp.migrations import applied_versions, rollback_migration
from recallkeeper_mcp.store import MemoryStore


def test_explicit_year_date_is_text() -> None:
    assert extract_event_date_detail("Iris enrolled on 2026-09-02 at Oakbank") == ("2026-09-02", "text")
    assert extract_event_date_detail("Closed on March 3, 2025") == ("2025-03-03", "text")


def test_month_day_takes_write_year() -> None:
    got = extract_event_date_detail("Remy had her checkup on Nov 4", "2026-11-05T10:00:00+00:00")
    assert got == ("2026-11-04", "text_inferred_year")
    assert extract_event_date_detail("Remy had her checkup on Nov 4", None) is None


def test_not_event_cues_are_skipped() -> None:
    assert extract_event_date_detail("Payment due Dec 1, 2026", "2026-11-05T10:00:00+00:00") is None
    assert extract_event_date_detail("Deadline Dec 1", "2026-11-05T10:00:00+00:00") is None
    assert resolve_event_date("Payment due Dec 1, 2026", "2026-11-05T10:00:00+00:00") == (
        "2026-11-05",
        "created_at",
    )


def test_lowercase_may_and_word_prefixes_are_not_dates() -> None:
    created = "2026-11-05T10:00:00+00:00"
    assert extract_event_date_detail("you may 5 times retry", created) is None
    assert extract_event_date_detail("Marking 3 items", created) is None
    assert extract_event_date_detail("Sold 12 units", created) is None


def test_explicit_wins_and_is_validated() -> None:
    assert resolve_event_date("on Nov 4, 2026", "2026-11-05T00:00:00+00:00", "2025-01-02") == (
        "2025-01-02",
        "explicit",
    )
    with pytest.raises(ValueError, match="YYYY-MM-DD"):
        resolve_event_date("x", "2026-11-05T00:00:00+00:00", "11/04/2026")


def seed(store: MemoryStore) -> dict[str, str]:
    ids = {}
    ids["enroll"] = store.remember(
        "Iris enrolled at Oakbank on 2026-09-02", "event", "juno", created_at="2026-10-01T12:00:00+00:00"
    )
    ids["checkup"] = store.remember(
        "Iris had her piano recital on Oct 14", "event", "juno", created_at="2026-10-15T12:00:00+00:00"
    )
    ids["nodate"] = store.remember(
        "Iris likes the blue backpack", "fact", "juno", created_at="2026-10-20T12:00:00+00:00"
    )
    ids["other"] = store.remember(
        "Wrench rotated the tires on 2026-10-10", "event", "wrench", created_at="2026-10-11T12:00:00+00:00"
    )
    return ids


def test_write_sets_event_date_and_source(store: MemoryStore) -> None:
    ids = seed(store)
    got = {r["id"]: (r["event_date"], r["event_date_source"]) for r in store._conn.execute("SELECT * FROM memories")}
    assert got[ids["enroll"]] == ("2026-09-02", "text")
    assert got[ids["checkup"]] == ("2026-10-14", "text_inferred_year")
    assert got[ids["nodate"]] == ("2026-10-20", "created_at")


def test_remember_reports_event_date_and_accepts_explicit(store: MemoryStore) -> None:
    out = store.remember_detailed("Closing happened", "event", "juno", event_date="2026-08-01")
    assert (out["event_date"], out["event_date_source"]) == ("2026-08-01", "explicit")
    with pytest.raises(ValueError):
        store.remember_detailed("Bad date", "event", "juno", event_date="soon")
    dup = store.remember_detailed("Closing happened", "event", "juno")
    assert dup["duplicate"] and dup["event_date"] == "2026-08-01"


def test_timeline_orders_by_event_date(store: MemoryStore) -> None:
    ids = seed(store)
    out = store.timeline()
    assert [e["id"] for e in out["events"]] == [
        ids["enroll"], ids["other"], ids["checkup"], ids["nodate"],
    ]
    assert out["match"] == {"entity": None, "by": "all"}
    assert out["events"][1]["event_date_source"] == "text"


def test_timeline_range_is_inclusive(store: MemoryStore) -> None:
    ids = seed(store)
    out = store.timeline(from_date="2026-10-10", to_date="2026-10-14")
    assert [e["id"] for e in out["events"]] == [ids["other"], ids["checkup"]]
    assert out["from_date"] == "2026-10-10" and out["to_date"] == "2026-10-14"


def test_timeline_subject_by_entity(store: MemoryStore) -> None:
    ids = seed(store)
    out = store.timeline("Iris")
    assert out["match"]["entity"] == "iris"
    assert "entity" in out["match"]["by"]
    assert ids["other"] not in [e["id"] for e in out["events"]]
    assert len(out["events"]) == 3


def test_timeline_subject_field_and_text_fallback(store: MemoryStore) -> None:
    a = store.remember("Saw the quote", "fact", "juno", subject="roof-quote")
    b = store.remember("Zebracorp sent a proposal", "fact", "juno")
    by_subject = store.timeline("roof-quote")
    assert [e["id"] for e in by_subject["events"]] == [a]
    by_text = store.timeline("zebracorp")
    assert by_text["match"]["by"] == "subject+text"
    assert [e["id"] for e in by_text["events"]] == [b]


def test_timeline_hides_forgotten_and_superseded(store: MemoryStore) -> None:
    old = store.remember("Iris starts school on 2026-08-20", "event", "juno")
    new = store.supersede(old, "Iris starts school on 2026-08-27", "juno")
    gone = store.remember("Iris lost a tooth on 2026-09-01", "event", "juno")
    store.forget(gone, "wrong", "juno")
    assert [e["id"] for e in store.timeline("Iris")["events"]] == [new]
    both = store.timeline("Iris", include_superseded=True)
    assert {e["id"] for e in both["events"]} == {old, new}


def test_timeline_limit_and_truncated(store: MemoryStore) -> None:
    for i in range(5):
        store.remember(f"Event number {i} on 2026-01-0{i + 1}", "event", "juno")
    out = store.timeline(limit=3)
    assert out["count"] == 5 and out["truncated"] is True and len(out["events"]) == 3


def test_timeline_bad_dates(store: MemoryStore) -> None:
    with pytest.raises(ValueError, match="YYYY-MM-DD"):
        store.timeline(from_date="yesterday")
    with pytest.raises(ValueError, match="after"):
        store.timeline(from_date="2026-02-01", to_date="2026-01-01")


def test_recall_items_carry_event_date(store: MemoryStore) -> None:
    store.remember("Iris enrolled at Oakbank on 2026-09-02", "event", "juno")
    item = store.recall("Oakbank")[0]
    assert item["event_date"] == "2026-09-02" and item["event_date_source"] == "text"


def test_migration_6_backfills_and_rolls_back(store: MemoryStore) -> None:
    ids = seed(store)
    explicit = store.remember_detailed("Pinned date", "event", "juno", event_date="2020-02-02")["id"]
    for version in sorted(applied_versions(store._conn), reverse=True):
        if version < 6:
            break
        rollback_migration(store._conn, version)
    rows = {r["id"]: r["event_date"] for r in store._conn.execute("SELECT id, event_date FROM memories")}
    assert rows[ids["enroll"]] is None
    assert rows[explicit] == "2020-02-02"
