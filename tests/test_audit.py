from __future__ import annotations

import argparse
import json
import re
import zlib
from datetime import date
from pathlib import Path

import numpy as np
import pytest

from recallkeeper_mcp.audit import differing_types, typed_tokens
from recallkeeper_mcp.embeddings import EmbeddingService
from recallkeeper_mcp.store import MemoryStore


class BowEmbeddings(EmbeddingService):
    """Deterministic bag-of-words vectors so similar sentences have high cosine."""

    def embed(self, texts: list[str]) -> list[np.ndarray]:
        out = []
        for text in texts:
            vec = np.zeros(128, dtype=np.float32)
            for word in re.findall(r"[a-z0-9]+", text.lower()):
                vec[zlib.crc32(word.encode()) % 128] += 1.0
            out.append(vec)
        return out


@pytest.fixture
def bow_store(tmp_path: Path) -> MemoryStore:
    emb = BowEmbeddings(model_name="bow", enabled=True, _model=None)
    mem = MemoryStore(tmp_path / "audit.db", emb)
    yield mem
    mem.close()


def memories_snapshot(store: MemoryStore) -> list[tuple]:
    return [tuple(r) for r in store._conn.execute("SELECT * FROM memories ORDER BY id")]


def flags(store: MemoryStore, **kw) -> list[dict]:
    return store.review_queue(status="all", include_info=True, limit=200, viewer="robin", **kw)["items"]


def test_typed_tokens() -> None:
    t = typed_tokens(
        "Call (941) 555-0117 or mail A@B.com, paid $1,200.50 at 11.75% on 2026-11-05, id 9781653500"
    )
    assert t["phone"] == {"9415550117"}
    assert t["email"] == {"a@b.com"}
    assert t["money"] == {"$1200.50"}
    assert t["percent"] == {"11.75%"}
    assert t["date"] == {"2026-11-05"}
    assert t["id"] == {"9781653500"}


def test_differing_types_rules() -> None:
    assert differing_types("mail a@x.com", "mail b@y.com") == ["email"]
    assert differing_types("mail a@x.com", "mail a@x.com and b@y.com") == []
    assert differing_types("on 2026-01-01", "on 2026-02-02") == []
    assert differing_types("costs $5", "costs $6") == ["money"]


def test_value_conflict_flagged(bow_store: MemoryStore) -> None:
    bow_store.remember("Tessa Marlow email address is tessa.old@example.com", "fact", "otto")
    bow_store.remember("Tessa Marlow email address is tessa.new@example.com", "fact", "juno")
    bow_store.run_audit()
    conflicts = [f for f in flags(bow_store) if f["flag_type"] == "conflict"]
    assert len(conflicts) == 1
    assert conflicts[0]["detail"]["differs_on"] == ["email"]
    assert conflicts[0]["entity"] == "tessa"
    assert len(conflicts[0]["memory_ids"]) == 2


def test_different_people_with_same_template_do_not_conflict(bow_store: MemoryStore) -> None:
    bow_store.remember("Iris Marlow Medicaid ID is 9781653501 coverage start", "fact", "juno")
    bow_store.remember("Remy Marlow Medicaid ID is 0289277806 coverage start", "fact", "juno")
    bow_store.run_audit()
    assert [f for f in flags(bow_store) if f["flag_type"] == "conflict"] == []


def test_reversal_flagged(bow_store: MemoryStore, monkeypatch: pytest.MonkeyPatch) -> None:
    # Bag-of-words vectors are cruder than the real model, so relax the threshold for this test.
    monkeypatch.setattr("recallkeeper_mcp.audit.REVERSAL_COSINE", 0.5)
    bow_store.remember(
        "Norda EX7 connection stays read-only: status and trips only, no start, until Robin asks.",
        "decision", "the-curator", provenance="owner_words", source_ref="c:1",
        created_at="2026-10-31T00:00:00+00:00",
    )
    bow_store.remember(
        "Norda EX7 connection status and trips: Robin asks and explicitly answered yes, so the "
        "remote start is enabled.",
        "decision", "wrench", provenance="owner_words", source_ref="c:2",
        # The same day: on a later day the owner's newer words replace the older decision with
        # no card (test_owner_updates.py).
        created_at="2026-10-31T09:00:00+00:00",
    )
    bow_store.run_audit()
    found = [f for f in flags(bow_store) if f["flag_type"] == "conflict"]
    assert found and found[0]["detail"]["differs_on"] == ["reversal"]
    assert found[0]["severity"] == "high"


def test_stale_dated(bow_store: MemoryStore) -> None:
    bow_store.remember("Medicaid income proof due 2026-11-18 or coverage can end", "fact", "juno")
    from recallkeeper_mcp.audit import run_audit

    run_audit(bow_store, today=date(2026, 11, 10))
    assert [f for f in flags(bow_store) if f["flag_type"] == "stale_dated"] == []
    run_audit(bow_store, today=date(2026, 11, 20))
    stale = [f for f in flags(bow_store) if f["flag_type"] == "stale_dated"]
    assert len(stale) == 1 and stale[0]["detail"]["days_ago"] == 2
    assert stale[0]["detail"]["cue"] == "due"


def test_flag_detail_refreshed_on_later_run(bow_store: MemoryStore) -> None:
    """A flag that is found again keeps its id and status, and its detail follows the new run."""
    bow_store.remember("Soccer signup due 2026-11-18 at the rec center", "fact", "juno")
    from recallkeeper_mcp.audit import run_audit

    run_audit(bow_store, today=date(2026, 11, 20))
    first = [f for f in flags(bow_store) if f["flag_type"] == "stale_dated"]
    run_audit(bow_store, today=date(2026, 11, 25))
    second = [f for f in flags(bow_store) if f["flag_type"] == "stale_dated"]
    assert [f["id"] for f in first] == [f["id"] for f in second]
    assert (first[0]["detail"]["days_ago"], second[0]["detail"]["days_ago"]) == (2, 7)


def test_stale_event(bow_store: MemoryStore) -> None:
    from recallkeeper_mcp.audit import run_audit

    bow_store.remember("Amos planned dinners", "event", "amos", created_at="2026-01-01T00:00:00+00:00")
    bow_store.remember("Fresh event today", "event", "amos", created_at="2026-11-09T00:00:00+00:00")
    run_audit(bow_store, today=date(2026, 11, 11))
    stale = [f for f in flags(bow_store) if f["flag_type"] == "stale_event"]
    assert len(stale) == 1 and stale[0]["detail"]["age_days"] > 60


def test_stale_series(bow_store: MemoryStore) -> None:
    for i, day in enumerate(("01", "02", "03")):
        bow_store.remember(
            f"Survey watch run {i}: nothing new", "event", "outlook", subject="survey watch",
            created_at=f"2026-11-{day}T10:00:00+00:00",
        )
    bow_store.remember("Other bot log", "event", "bram", subject="survey watch")
    bow_store.run_audit()
    series = [f for f in flags(bow_store) if f["flag_type"] == "stale_series"]
    assert len(series) == 1
    assert series[0]["detail"]["count"] == 2 and series[0]["detail"]["source_bot"] == "outlook"


def test_unverified_rule_hidden_unless_asked(bow_store: MemoryStore) -> None:
    bow_store.import_jsonl_line({"content": "Old rule", "kind": "rule", "source_bot": "otto"})
    bow_store.run_audit()
    assert bow_store.review_queue(viewer="robin")["items"] == []
    shown = bow_store.review_queue(viewer="robin", include_info=True)["items"]
    assert [f["flag_type"] for f in shown] == ["unverified_rule"]
    only = bow_store.review_queue(viewer="robin", flag_type="unverified_rule")["items"]
    assert len(only) == 1


def test_audit_is_idempotent_and_never_modifies_memories(bow_store: MemoryStore) -> None:
    bow_store.remember("Tessa Marlow email address is tessa.old@example.com", "fact", "otto")
    bow_store.remember("Tessa Marlow email address is tessa.new@example.com", "fact", "juno")
    bow_store.import_jsonl_line({"content": "Old rule", "kind": "rule", "source_bot": "otto"})
    before = memories_snapshot(bow_store)
    first = bow_store.run_audit()
    second = bow_store.run_audit()
    assert first["new"] == first["found"] > 0
    assert second["new"] == 0 and second["found"] == first["found"]
    assert memories_snapshot(bow_store) == before
    item = bow_store.review_queue(viewer="robin")["items"][0]
    bow_store.resolve_review(item["id"], "dismissed", "fine", "robin")
    bow_store.resolve_review(item["id"], "reopen", "", "robin")
    assert memories_snapshot(bow_store) == before


def test_dismissed_stays_dismissed_across_runs(bow_store: MemoryStore) -> None:
    bow_store.remember("Tessa Marlow email address is tessa.old@example.com", "fact", "otto")
    bow_store.remember("Tessa Marlow email address is tessa.new@example.com", "fact", "juno")
    bow_store.run_audit()
    item = bow_store.review_queue(viewer="robin")["items"][0]
    out = bow_store.resolve_review(item["id"], "dismissed", "both are fine", "Robin")
    assert out == {"id": item["id"], "status": "dismissed"}
    bow_store.run_audit()
    assert bow_store.review_queue(viewer="robin")["items"] == []
    row = bow_store.review_queue(viewer="robin", status="dismissed")["items"][0]
    assert row["resolved_by"] == "robin" and row["resolution_note"] == "both are fine"


def test_flag_goes_obsolete_when_memory_changes(bow_store: MemoryStore) -> None:
    old = bow_store.remember("Tessa Marlow email address is tessa.old@example.com", "fact", "otto")
    bow_store.remember("Tessa Marlow email address is tessa.new@example.com", "fact", "juno")
    bow_store.run_audit()
    assert len(bow_store.review_queue(viewer="robin")["items"]) == 1
    bow_store.forget(old, "outdated", "juno")
    result = bow_store.run_audit()
    assert result["obsolete"] == 1
    assert bow_store.review_queue(viewer="robin")["items"] == []
    assert len(bow_store.review_queue(viewer="robin", status="obsolete")["items"]) == 1


def test_resolve_validates_input(bow_store: MemoryStore) -> None:
    bow_store.import_jsonl_line({"content": "Old rule", "kind": "rule", "source_bot": "otto"})
    bow_store.run_audit()
    rid = bow_store.review_queue(viewer="robin", include_info=True)["items"][0]["id"]
    with pytest.raises(ValueError, match="Valid ids"):
        bow_store.resolve_review(rid, "dismissed", "", "mystery")
    with pytest.raises(ValueError, match="resolution must be"):
        bow_store.resolve_review(rid, "delete", "", "robin")
    with pytest.raises(ValueError, match="No such review item"):
        bow_store.resolve_review(9999, "dismissed", "", "robin")
    with pytest.raises(ValueError, match="status must be"):
        bow_store.review_queue(viewer="robin", status="weird")


def test_cli_audit_command(tmp_data: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from recallkeeper_mcp.cli import cmd_audit

    seed = MemoryStore(tmp_data / "recallkeeper.db", EmbeddingService(model_name="x", enabled=False))
    seed.import_jsonl_line({"content": "Old rule", "kind": "rule", "source_bot": "otto"})
    seed.close()
    assert cmd_audit(argparse.Namespace(trigger="test")) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["found"] == 1 and out["by_type"] == {"unverified_rule": 1}


def test_audit_tables_roll_back(bow_store: MemoryStore) -> None:
    from recallkeeper_mcp.migrations import applied_versions, rollback_migration

    for version in sorted(applied_versions(bow_store._conn), reverse=True):
        if version < 4:
            break
        rollback_migration(bow_store._conn, version)
    names = {r[0] for r in bow_store._conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert "pending_review" not in names and "audit_runs" not in names
