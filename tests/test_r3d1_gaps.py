"""R3-d1 item 14: behaviors that the review's mutation test could break with no test failing
(tests_perf_security F3). Each test here fails when its guarded line is removed."""

from __future__ import annotations

from datetime import date

import pytest

from recallkeeper_mcp.secrets_guard import SecretFound
from recallkeeper_mcp.store import MemoryStore
from recallkeeper_mcp.summaries import run_summaries

from .test_audit import BowEmbeddings

TODAY = date(2026, 11, 18)
NOW = "2026-11-18T02:30:00+00:00"


@pytest.fixture
def folded(tmp_path):
    s = MemoryStore(tmp_path / "f.db", BowEmbeddings(model_name="bow", enabled=True, _model=None), allow_create=True)
    s.add_entity("Harbor Water", "org", [], "")
    ids = [s.remember(f"The Harbor Water bill this month came to ${80 + i}", "fact", "juno",
                      created_at=f"2026-0{i + 1}-03T12:00:00+00:00") for i in range(7)]
    ids.append(s.remember("The Harbor Water bill this month came to $99", "fact", "juno",
                          created_at="2026-11-10T12:00:00+00:00"))
    yield s, ids
    s.close()


def test_remembering_a_folded_original_makes_a_new_row(folded) -> None:
    """Mutation X1: the duplicate check must leave out rows folded into a summary."""
    s, ids = folded
    run_summaries(s, TODAY, NOW)
    hidden = {r[0] for r in s._conn.execute("SELECT id FROM memories WHERE hidden_by IS NOT NULL")}
    assert ids[0] in hidden
    out = s.remember_detailed("The Harbor Water bill this month came to $80", "fact", "pike")
    assert out["duplicate"] is False and out["id"] not in hidden
    assert ids[0] not in str(out)


def test_entity_counts_leave_out_folded_rows(folded) -> None:
    """Mutation X2: entities() counts change by the fold only (originals out, summary in)."""
    s, ids = folded

    def count() -> int:
        return next(e["memories"] for e in s.list_entities() if e["id"] == "harbor-water")

    before = count()
    out = run_summaries(s, TODAY, NOW)
    assert out["folded"] == 7
    assert count() == before - 7 + 1


def test_forget_reason_goes_through_the_secrets_check(store: MemoryStore) -> None:
    """Mutation X7: the reason is stored in forget_reason and in rejected_values.reason."""
    mid = store.remember("The porch light code word is blue", "fact", "juno")
    with pytest.raises(SecretFound):
        store.forget(mid, "wrong, the api key is sk-live-abcdefghijklmnopqrstuvwxyz12", "juno", rejected=True)
    row = store._conn.execute("SELECT forgotten_at, forget_reason FROM memories WHERE id = ?", (mid,)).fetchone()
    assert row["forgotten_at"] is None and row["forget_reason"] is None
    assert store._conn.execute("SELECT COUNT(*) FROM rejected_values").fetchone()[0] == 0
    assert store._conn.execute("SELECT COUNT(*) FROM auto_changes").fetchone()[0] == 0
