from __future__ import annotations

import pytest

from recallkeeper_mcp.store import MemoryStore


def _active_count(store: MemoryStore) -> int:
    return store._conn.execute(
        "SELECT COUNT(*) FROM memories WHERE forgotten_at IS NULL AND superseded_by IS NULL"
    ).fetchone()[0]


def test_remember_bad_supersedes_id_rolls_back(store: MemoryStore) -> None:
    with pytest.raises(ValueError, match="Memory not found"):
        store.remember(
            "Fresh fact after failed supersede",
            "fact",
            "recallkeeper",
            supersedes_id="does-not-exist",
        )
    second = store.remember("Only this row should survive", "fact", "recallkeeper")
    assert _active_count(store) == 1
    assert store._conn.execute(
        "SELECT id FROM memories WHERE forgotten_at IS NULL AND superseded_by IS NULL"
    ).fetchone()[0] == second


def test_supersede_medical_visibility_marks_not_found(store: MemoryStore) -> None:
    med = store.remember("Jonah pediatrician is Dr. Rare", "fact", "juno")
    with pytest.raises(ValueError, match=f"Memory not found: {med}"):
        store.remember(
            "Updated pediatrician name",
            "fact",
            "pike",
            supersedes_id=med,
        )
    row = store._conn.execute("SELECT superseded_by FROM memories WHERE id = ?", (med,)).fetchone()
    assert row[0] is None


def test_mark_superseded_raises_if_already_superseded(store: MemoryStore) -> None:
    old = store.remember("Version one", "fact", "juno")
    new = store.remember("Version two", "fact", "juno", supersedes_id=old)
    with pytest.raises(ValueError, match="superseded"):
        store.remember("Version three", "fact", "juno", supersedes_id=old)


def test_duplicate_with_supersedes_id_still_supersedes(store: MemoryStore) -> None:
    canonical = store.remember("Pizza topping is pepperoni", "fact", "juno")
    old = store.remember("Pizza topping was mushroom", "fact", "juno")
    dup = store.remember_detailed(
        "pizza topping is pepperoni",
        "fact",
        "juno",
        supersedes_id=old,
    )
    assert dup["duplicate"] is True
    assert dup["id"] == canonical
    superseded = store._conn.execute(
        "SELECT superseded_by FROM memories WHERE id = ?", (old,)
    ).fetchone()[0]
    assert superseded == canonical


def test_history_breaks_on_cycle(store: MemoryStore) -> None:
    a = store.remember("Cycle A", "fact", "juno")
    b = store.remember("Cycle B", "fact", "juno")
    store._conn.execute("UPDATE memories SET superseded_by = ? WHERE id = ?", (b, a))
    store._conn.execute("UPDATE memories SET superseded_by = ? WHERE id = ?", (a, b))
    store._conn.commit()
    chain = store.history(a, viewer="juno")
    assert 1 <= len(chain) <= 3


def test_visible_clause_uses_bound_params(store: MemoryStore) -> None:
    clause, params = store._visible_clause("pike", "fleet")
    assert "?" in clause
    # Every value is bound, never interpolated: no author or class name appears in the SQL.
    assert "pike" not in clause
    assert "normal" not in clause
    assert "pike" in params
    # Normal rows are always readable, so the class is part of the clause or the param list.
    assert "normal" in params or "normal" in clause


def test_visibility_helpers_require_client_id(store: MemoryStore) -> None:
    """No private visibility helper may silently fall back to the fleet rules."""
    mid = store.remember("Helper probe", "fact", "juno")
    row = store._conn.execute("SELECT * FROM memories WHERE id = ?", (mid,)).fetchone()
    with pytest.raises(TypeError):
        store._visible_clause("pike")  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        store._can_view(row, "pike")  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        store._mark_superseded(mid, mid, "juno")  # type: ignore[call-arg]


def test_recall_tag_percent_literal(store: MemoryStore) -> None:
    store.remember("Tagged memory", "fact", "juno", tags=["50%"])
    store.remember("Other memory", "fact", "juno", tags=["plain"])
    hits = store.recall("memory", tags=["50%"], viewer="juno", limit=10)
    assert len(hits) == 1
    assert hits[0]["tags"] == ["50%"]


def test_backup_to_sets_mode_600(store: MemoryStore, tmp_path) -> None:
    import os

    store.remember("backup probe", "fact", "recallkeeper")
    dest = tmp_path / "backup.db"
    store.backup_to(dest)
    assert dest.exists()
    if os.name != "nt":
        assert dest.stat().st_mode & 0o777 == 0o600