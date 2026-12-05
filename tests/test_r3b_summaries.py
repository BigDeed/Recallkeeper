"""R3-b item 3: summaries and hidden originals (rules only, no model)."""

from __future__ import annotations

import json
from datetime import date, timezone

import pytest

from recallkeeper_mcp.store import MemoryStore
from recallkeeper_mcp.summaries import SUMMARY_CHARS, run_summaries

from .test_audit import BowEmbeddings

TODAY = date(2026, 11, 18)
NOW = "2026-11-18T02:30:00+00:00"
MONTHS = ["01", "02", "03", "04", "05", "06", "07"]


@pytest.fixture
def bow(tmp_path):
    s = MemoryStore(tmp_path / "sum.db", BowEmbeddings(model_name="bow", enabled=True, _model=None), allow_create=True)
    s.add_entity("Harbor Water", "org", [], "")
    yield s
    s.close()


def _series(store: MemoryStore, months=MONTHS, newest="2026-11-10") -> list[str]:
    ids = []
    for i, m in enumerate(months):
        ids.append(store.remember(
            f"The Harbor Water bill this month came to ${80 + i}", "fact", "juno",
            created_at=f"2026-{m}-03T12:00:00+00:00",
        ))
    if newest:
        ids.append(store.remember(
            "The Harbor Water bill this month came to $99", "fact", "juno", created_at=f"{newest}T12:00:00+00:00",
        ))
    return ids


def _hidden(store: MemoryStore) -> dict[str, str]:
    return {r[0]: r[1] for r in store._conn.execute("SELECT id, hidden_by FROM memories WHERE hidden_by IS NOT NULL")}


def test_fold_hides_older_members_and_keeps_them_findable(bow: MemoryStore) -> None:
    ids = _series(bow)
    out = run_summaries(bow, TODAY, NOW)
    assert (out["built"], out["folded"]) == (1, 7)
    hidden = _hidden(bow)
    assert set(hidden) == set(ids[:-1])
    sid = next(iter(set(hidden.values())))
    row = dict(bow._conn.execute("SELECT * FROM memories WHERE id = ?", (sid,)).fetchone())
    assert row["source_bot"] == "system" and row["note"] == 1 and json.loads(row["tags"]) == ["summary"]
    assert row["sensitivity"] == "normal" and row["written_by"] == "system"
    assert len(row["content"]) <= SUMMARY_CHARS and "kept in history" in row["content"]
    assert row["event_date"] == "2026-07-03"
    # Left out of recall by default, back with include_hidden; history and timeline show them.
    found = {r["id"] for r in bow.recall("Harbor Water bill", limit=20)}
    assert ids[-1] in found and sid in found and not found & set(ids[:-1])
    assert set(ids[:-1]) <= {r["id"] for r in bow.recall("Harbor Water bill", limit=20, include_hidden=True)}
    assert bow.history(ids[0])[0]["id"] == ids[0]
    assert set(ids) <= {e["id"] for e in bow.timeline(limit=100)["events"]}
    # ask quotes the newest member, never the summary as the current value.
    ans = bow.ask("how much was the Harbor Water bill", today=TODAY, tz=timezone.utc)
    assert ans["current"]["id"] == ids[-1] and "from_summary" not in ans
    assert ans["earlier_total"] == 0
    receipt = bow.receipts(kind="summary_built")["receipts"][0]
    assert set(receipt["ref"]["folded"]) == set(ids[:-1]) and receipt["ref"]["summary_id"] == sid
    assert sid not in receipt["description"]


def test_quiet_night_does_nothing_and_rerun_is_idempotent(bow: MemoryStore) -> None:
    _series(bow)
    run_summaries(bow, TODAY, NOW)
    before = bow._conn.total_changes
    assert run_summaries(bow, TODAY, NOW)["quiet"] == 1
    assert bow._conn.total_changes == before
    bow.remember("An unrelated note about the porch light", "fact", "juno")
    again = run_summaries(bow, TODAY, NOW)
    assert again["quiet"] == 0 and again["built"] == 0 and again["unchanged"] >= 1


def test_ask_on_a_summary_says_so_and_caps_confidence(bow: MemoryStore) -> None:
    ids = _series(bow)
    run_summaries(bow, TODAY, NOW)
    bow.forget(ids[-1], "test", "juno")
    ans = bow.ask("how much did the Harbor Water bill come to", today=TODAY, tz=timezone.utc)
    assert ans["from_summary"] is True and ans["originals"] == 7
    assert ans["confidence"] in ("fairly sure", "not sure")
    assert "original notes are kept" in ans["why"]


def test_growing_series_rebuilds_and_undo_order(bow: MemoryStore) -> None:
    ids = _series(bow, newest="2026-07-30")
    first = run_summaries(bow, TODAY, NOW)
    assert first["built"] == 1 and first["folded"] == 7
    old_sid = _hidden(bow)[ids[0]]
    new_top = bow.remember("The Harbor Water bill this month came to $101", "fact", "juno",
                           created_at="2026-11-15T12:00:00+00:00")
    second = run_summaries(bow, TODAY, "2026-11-19T02:30:00+00:00")
    assert second["rebuilt"] == 1 and second["folded"] == 1
    hidden = _hidden(bow)
    new_sid = hidden[ids[0]]
    assert new_sid != old_sid and set(hidden) == set(ids) and new_top not in hidden
    assert bow._conn.execute("SELECT superseded_by FROM memories WHERE id = ?", (old_sid,)).fetchone()[0] == new_sid
    receipts = bow.receipts(kind="summary_built")["receipts"]
    newer, older = receipts[0], receipts[1]
    assert newer["ref"]["replaces"] == old_sid
    with pytest.raises(ValueError, match="newer summary"):
        bow.undo(older["ref"]["receipt_id"])
    out = bow.undo(newer["ref"]["receipt_id"])
    assert "8 original notes are back" in out["summary"]
    assert _hidden(bow) == {}
    assert bow._conn.execute("SELECT forgotten_at FROM memories WHERE id = ?", (new_sid,)).fetchone()[0]
    # The owner undid it: the scope is never folded again.
    bow.remember("A new unrelated note", "fact", "juno")
    third = run_summaries(bow, TODAY, "2026-11-20T02:30:00+00:00")
    assert third["built"] == 0 and third["rebuilt"] == 0 and third["disabled"] == 1


def test_never_fold_recently_used_flagged_or_governed_rows(bow: MemoryStore) -> None:
    ids = _series(bow)
    with bow._write_transaction(touches_memories=False):
        for mid in ids[:4]:
            bow._conn.execute("INSERT INTO memory_use VALUES (?, '2026-10-01T00:00:00+00:00', 1)", (mid,))
    out = run_summaries(bow, TODAY, NOW)
    assert out["built"] == 0 and out["too_few"] == 1  # 3 old rows are left: fewer than 4
    # A flag on two normal rows blocks them too; a rule never joins a series.
    bow._conn.execute("DELETE FROM memory_use")
    bow._conn.execute(
        "INSERT INTO pending_review (fingerprint, flag_type, severity, memory_ids, summary, status, created_at, last_seen_at) "
        "VALUES ('f1', 'conflict', 'medium', ?, 's', 'pending', 'x', 'x')", (json.dumps(ids[:4]),),
    )
    bow._conn.commit()
    bow.remember("touch the store so the watermark moves", "fact", "juno")
    assert run_summaries(bow, TODAY, NOW)["built"] == 0


def test_private_rows_and_flags_with_private_rows_change_nothing(tmp_path) -> None:
    """A medical member and a conflict flag between a normal row and a medical row: the fold is
    the same as on a store without the medical rows."""
    emb = BowEmbeddings(model_name="bow", enabled=True, _model=None)
    results = []
    for name, private in (("full", True), ("plain", False)):
        s = MemoryStore(tmp_path / f"{name}.db", emb, allow_create=True)
        try:
            s.add_entity("Harbor Water", "org", [], "")
            from .invariance import stable_ids

            with stable_ids(s):
                ids = _series(s)
                if private:
                    med = s.remember("The Harbor Water bill this month came to $77 for the clinic",
                                     "fact", "juno", sensitivity="medical", created_at="2026-02-10T12:00:00+00:00")
                    s._conn.execute(
                        "INSERT INTO pending_review (fingerprint, flag_type, severity, memory_ids, summary, "
                        "status, created_at, last_seen_at) VALUES ('f', 'conflict', 'medium', ?, 's', 'pending', 'x', 'x')",
                        (json.dumps([ids[0], med]),),
                    )
                    s._conn.commit()
                out = run_summaries(s, TODAY, NOW)
            results.append((out["built"], out["folded"], sorted(_hidden(s).items()),
                            [r["ref"] for r in s.receipts(viewer="claude-code")["receipts"]]))
        finally:
            s.close()
    assert results[0] == results[1]
    assert results[0][0] == 1


def test_purging_a_summary_brings_the_originals_back(bow: MemoryStore) -> None:
    ids = _series(bow)
    run_summaries(bow, TODAY, NOW)
    sid = _hidden(bow)[ids[0]]
    bow.hard_purge(sid)
    assert _hidden(bow) == {}


def test_cli_upkeep_and_nightly_ingest_run_the_job(tmp_data, monkeypatch, capsys) -> None:
    import sys

    from recallkeeper_mcp import cli
    from recallkeeper_mcp.embeddings import EmbeddingService

    monkeypatch.setattr(
        EmbeddingService, "create", classmethod(lambda cls, **kw: cls(model_name="x", enabled=False, _model=None))
    )
    s = MemoryStore(tmp_data / "recallkeeper.db", EmbeddingService(model_name="x", enabled=False), allow_create=True)
    s.close()

    def run(*argv: str) -> tuple[int, dict]:
        monkeypatch.setattr(sys, "argv", ["recallkeeper", *argv])
        with pytest.raises(SystemExit) as ei:
            cli.main()
        return int(ei.value.code or 0), json.loads(capsys.readouterr().out.strip().splitlines()[-1])

    code, out = run("upkeep")
    assert code == 0 and "summaries" in out
    (tmp_data / "inbox").mkdir()
    code, out = run("ingest-inbox")
    assert code == 0 and "summaries" in out["upkeep"]
    code, out = run("ingest-inbox", "--no-upkeep")
    assert "upkeep" not in out


def test_audit_never_flags_a_summary(bow: MemoryStore) -> None:
    ids = _series(bow)
    run_summaries(bow, TODAY, NOW)
    sid = _hidden(bow)[ids[0]]
    bow.run_audit()
    for r in bow._conn.execute("SELECT memory_ids, detail FROM pending_review WHERE status = 'pending'"):
        assert sid not in r["memory_ids"] and sid not in r["detail"]
