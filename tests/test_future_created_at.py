"""A created_at in the future is replaced by the write time, so it cannot outrank later words."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from recallkeeper_mcp.store import MemoryStore


def _created(store: MemoryStore, mid: str) -> datetime:
    row = store._conn.execute("SELECT created_at FROM memories WHERE id = ?", (mid,)).fetchone()
    return datetime.fromisoformat(row["created_at"])


def test_a_far_future_created_at_is_stored_as_the_write_time(store: MemoryStore) -> None:
    before = datetime.now(timezone.utc)
    out = store.remember_detailed(
        "The team lunch moved to the second floor.", "fact", "pike", created_at="2031-06-01T09:00:00Z"
    )
    after = datetime.now(timezone.utc)
    assert before - timedelta(seconds=1) <= _created(store, out["id"]) <= after + timedelta(seconds=1)
    assert any("is in the future" in w for w in out["warnings"])


def test_a_created_at_within_a_day_ahead_is_kept(store: MemoryStore) -> None:
    soon = (datetime.now(timezone.utc) + timedelta(hours=12)).replace(microsecond=0)
    out = store.remember_detailed(
        "The book club meets in the library annex.", "fact", "pike", created_at=soon.isoformat()
    )
    assert _created(store, out["id"]) == soon
    assert not any("is in the future" in w for w in out["warnings"])


def test_a_past_created_at_is_kept(store: MemoryStore) -> None:
    out = store.remember_detailed(
        "The garden plot is number 14.", "fact", "pike", created_at="2025-03-02T10:00:00+00:00"
    )
    assert _created(store, out["id"]) == datetime(2025, 3, 2, 10, tzinfo=timezone.utc)
    assert not any("is in the future" in w for w in out["warnings"])
