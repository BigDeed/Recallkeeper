"""Tests for v1.2.0 Wave 2C: as-of cues, bi-temporal search, graph boost, and reranking."""

from __future__ import annotations

import dataclasses
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pytest

from recallkeeper_mcp import cues, embeddings
from recallkeeper_mcp.client_policy import FLEET_DEFAULT, install_policies
from recallkeeper_mcp.scopes import WriteScope
from recallkeeper_mcp.store import MemoryStore


def _ensure_validity_columns(store: MemoryStore) -> None:
    cols = {str(r[1]) for r in store._conn.execute("PRAGMA table_info(memories)")}
    if "valid_from" not in cols:
        store._conn.execute("ALTER TABLE memories ADD COLUMN valid_from TEXT")
    if "valid_until" not in cols:
        store._conn.execute("ALTER TABLE memories ADD COLUMN valid_until TEXT")
    store._conn.commit()


def test_as_of_cue_variants_quoted_ignore_and_date_range_preserved() -> None:
    today = date(2026, 6, 15)

    c_iso = cues.as_of_cue("What was the budget as of 2026-03-10?", today)
    assert c_iso is not None
    assert c_iso.day == date(2026, 3, 10)
    assert c_iso.without_phrase("What was the budget as of 2026-03-10?") == "What was the budget ?"

    c_mdy = cues.as_of_cue("Policy effective on May 1, 2026 for billing", today)
    assert c_mdy is not None and c_mdy.day == date(2026, 5, 1)

    c_my = cues.as_of_cue("Pricing valid on March 2026", today)
    assert c_my is not None and c_my.day == date(2026, 3, 31)

    c_yest = cues.as_of_cue("State as of yesterday", today)
    assert c_yest is not None and c_yest.day == date(2026, 6, 14)

    c_lm = cues.as_of_cue("Plan as of last month", today)
    assert c_lm is not None and c_lm.day == date(2026, 5, 31)

    c_ly = cues.as_of_cue("Rule as of last year", today)
    assert c_ly is not None and c_ly.day == date(2025, 12, 31)

    # Lowercase "may" is not matched as the month May.
    assert cues.as_of_cue("rule effective on may 2026", today) is None
    # Invalid calendar dates return None cleanly.
    assert cues.as_of_cue("status as of 2026-02-30", today) is None
    # Quoted cues are ignored.
    assert cues.as_of_cue('Note says "as of 2026-03-10" in text', today) is None
    # Curly quotes are ignored too.
    assert cues.as_of_cue("Note says \u201cas of 2026-03-10\u201d in text", today) is None

    # Existing date_range() behavior remains unchanged.
    dr = cues.date_range("What happened last month?", today)
    assert dr is not None
    assert dr.start == date(2026, 5, 1) and dr.end == date(2026, 5, 31)


def test_bitemporal_active_expiry_and_as_of_queries_and_virtual_tag(store: MemoryStore) -> None:
    _ensure_validity_columns(store)
    today = date.today()
    yesterday_iso = (today - timedelta(days=1)).isoformat()
    tomorrow_iso = (today + timedelta(days=1)).isoformat()
    next_month_iso = (today + timedelta(days=30)).isoformat()

    expired = store.remember(
        "Temporary promo rate $19",
        kind="fact",
        source_bot="robin",
        subject="promo",
        created_at="2026-01-05T10:00:00+00:00",
    )
    store._conn.execute(
        "UPDATE memories SET valid_from = ?, valid_until = ? WHERE id = ?",
        ("2026-01-05", yesterday_iso, expired),
    )
    store._conn.commit()

    future_valid = store.remember(
        "Future promo rate $29",
        kind="fact",
        source_bot="robin",
        subject="promo",
        created_at="2026-01-06T10:00:00+00:00",
    )
    store._conn.execute(
        "UPDATE memories SET valid_from = ?, valid_until = ? WHERE id = ?",
        (tomorrow_iso, next_month_iso, future_valid),
    )
    store._conn.commit()

    old_rule = store.remember(
        "Deploy window is Fridays",
        kind="rule",
        source_bot="robin",
        subject="deploy-window",
        provenance="owner_words",
        created_at="2026-01-10T10:00:00+00:00",
    )
    new_rule = store.supersede(
        old_rule,
        "Deploy window is Tuesdays",
        source_bot="robin",
        provenance="owner_words",
    )
    store._conn.execute(
        "UPDATE memories SET created_at = ?, event_date = ? WHERE id = ?",
        ("2026-03-01T10:00:00+00:00", "2026-03-01", new_rule),
    )
    store._conn.commit()
    folded_note = store.remember(
        "Deploy window folded note",
        kind="fact",
        source_bot="robin",
        subject="deploy-window",
        created_at="2026-01-15T10:00:00+00:00",
    )
    summary_id = store.remember(
        "Deploy summary",
        kind="fact",
        source_bot="system",
        tags=["summary"],
        created_at="2026-02-01T10:00:00+00:00",
    )
    store._conn.execute(
        "UPDATE memories SET hidden_by = ? WHERE id = ?", (summary_id, folded_note)
    )
    store._conn.commit()

    # Default active recall hides valid_until < today, keeps future valid_from and active new_rule.
    active_ids = {r["id"] for r in store.recall("promo", viewer="robin")}
    assert expired not in active_ids
    assert future_valid in active_ids

    # Virtual tag as-of:YYYY-MM-DD recovers expired and superseded-later rows and strips virtual tag.
    jan_promo = store.recall("promo", tags=["as-of:2026-02-01"], viewer="robin")
    jan_promo_ids = {r["id"] for r in jan_promo}
    assert expired in jan_promo_ids
    assert future_valid not in jan_promo_ids

    with pytest.raises(ValueError):
        store.recall("promo", tags=["as-of:not-a-date"], viewer="robin")
    with pytest.raises(ValueError):
        store.recall("promo", tags=["as-of:2026-02-01"], as_of="2026-03-01", viewer="robin")

    # Point-in-time recall / decisions / timeline / ask recover old_rule and hide folded_note.
    pit_recall_ids = {
        r["id"] for r in store.recall("Deploy window", viewer="robin", as_of="2026-02-15")
    }
    assert old_rule in pit_recall_ids
    assert new_rule not in pit_recall_ids
    assert folded_note not in pit_recall_ids

    dec_feb = {
        d["id"] for d in store.decisions(subject="deploy-window", viewer="robin", as_of="2026-02-15")
    }
    dec_now = {d["id"] for d in store.decisions(subject="deploy-window", viewer="robin")}
    assert dec_feb == {old_rule}
    assert dec_now == {new_rule}

    tl_feb = {
        e["id"]
        for e in store.timeline(subject="deploy-window", viewer="robin", as_of="2026-02-15")["events"]
    }
    assert old_rule in tl_feb
    assert new_rule not in tl_feb
    assert folded_note not in tl_feb

    # ask() automatically extracts "as of February 15, 2026" cue and recovers old_rule.
    ans_feb = store.ask(
        "What is the deploy window as of February 15, 2026?",
        viewer="robin",
        today=date(2026, 6, 15),
    )
    assert ans_feb["current"] is not None
    assert ans_feb["current"]["id"] == old_rule

    ans_now = store.ask(
        "What is the deploy window?",
        viewer="robin",
        today=date(2026, 6, 15),
    )
    assert ans_now["current"] is not None
    assert ans_now["current"]["id"] == new_rule


def test_graph_boost_surfaces_connected_memories_without_leaking_hidden_tenants(
    store: MemoryStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    svc_a = store.add_entity("Gateway", "thing")
    direct = store.remember(
        "Gateway listens on port 8443",
        kind="fact",
        source_bot="robin",
        entities=[svc_a["id"]],
    )
    hop1 = store.remember(
        "TLS certificate rotates every 30 days",
        kind="fact",
        source_bot="robin",
    )
    hop2 = store.remember(
        "Pager escalation goes to platform oncall",
        kind="fact",
        source_bot="robin",
    )
    hidden_med = store.remember(
        "Confidential clinical note",
        kind="fact",
        source_bot="robin",
        sensitivity="medical",
    )
    hidden_priv = store.remember(
        "Private owner note",
        kind="fact",
        source_bot="robin",
        write_scope=WriteScope("private"),
    )
    filtered_kind = store.remember(
        "Gateway deployment rule",
        kind="rule",
        source_bot="robin",
        provenance="owner_words",
    )

    seen_calls: list[dict[str, Any]] = []

    def fake_graph(
        seed_entities: Any,
        *,
        hops: int = 2,
        as_of: str | None = None,
        viewer: str | None = None,
        client_id: str = "fleet",
        limit: int = 40,
    ) -> dict[str, float]:
        seen_calls.append(
            {"seeds": list(seed_entities), "hops": hops, "as_of": as_of, "viewer": viewer, "client_id": client_id}
        )
        return {
            hop1: 1.0,
            hop2: 0.45,
            hidden_med: 1.0,
            hidden_priv: 1.0,
            filtered_kind: 1.0,
        }

    monkeypatch.setattr(store, "graph_candidate_memory_ids", fake_graph, raising=False)
    install_policies(
        {
            "fleet": FLEET_DEFAULT,
            "restricted": dataclasses.replace(
                FLEET_DEFAULT,
                client_id="restricted",
                allowed_bots=frozenset({"otto"}),
                owner_words=False,
                sensitivity_read=frozenset(),
                teams=frozenset(),
            ),
        }
    )

    res = store.recall("Gateway", kind="fact", limit=10, viewer="otto", client_id="restricted")
    by_id = {r["id"]: r for r in res}
    assert direct in by_id
    assert hop1 in by_id and by_id[hop1]["matched_by"] == "graph"
    assert hop2 in by_id and by_id[hop2]["matched_by"] == "graph"
    assert by_id[hop1]["score"] > by_id[hop2]["score"]
    # Hidden sensitivity, private scope, and non-matching kind are strictly excluded.
    assert hidden_med not in by_id
    assert hidden_priv not in by_id
    assert filtered_kind not in by_id
    assert seen_calls and seen_calls[0]["seeds"] == [svc_a["id"]]
    assert seen_calls[0]["hops"] == 2
    assert seen_calls[0]["client_id"] == "restricted"


def test_rerank_candidates_deterministic_and_cross_encoder_fallback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    del tmp_path
    items = [
        {"id": "a", "content": "Unrelated archive note about alpha", "score": 0.50, "subject": "misc", "tags": []},
        {"id": "b", "content": "Incident runbook for ADR-0004 token rotation", "score": 0.49, "subject": "ADR-0004", "tags": ["runbook"]},
        {"id": "c", "content": "General token notes somewhere else", "score": 0.495, "subject": "notes", "tags": []},
    ]

    # Disabled by default: order preserved verbatim.
    monkeypatch.delenv("RECALLKEEPER_RERANK", raising=False)
    monkeypatch.delenv("RECALLKEEPER_RERANK_MODEL", raising=False)
    assert not embeddings.rerank_enabled()
    assert [r["id"] for r in embeddings.rerank_candidates("ADR-0004 token rotation", items)] == [
        "a", "b", "c"
    ]

    # Enabled deterministically: ADR-0004 exact identifier + bigram coverage promotes "b".
    monkeypatch.setenv("RECALLKEEPER_RERANK", "1")
    assert embeddings.rerank_enabled()
    reranked_1 = embeddings.rerank_candidates("ADR-0004 token rotation", items, top_k=2)
    reranked_2 = embeddings.rerank_candidates("ADR-0004 token rotation", items, top_k=2)
    assert [r["id"] for r in reranked_1] == ["b", "c"]
    assert [r["id"] for r in reranked_2] == ["b", "c"]

    # Optional cross-encoder model that is unavailable offline falls back cleanly without error.
    monkeypatch.setenv("RECALLKEEPER_RERANK_MODEL", "missing-offline/cross-encoder-test")
    fallback = embeddings.rerank_candidates("ADR-0004 token rotation", items, top_k=3)
    assert [r["id"] for r in fallback] == ["b", "c", "a"]


def test_w2c1_ask_today_controls_active_valid_until_expiry(store: MemoryStore) -> None:
    _ensure_validity_columns(store)
    promo_id = store.remember(
        "The promo fee is $19 per month",
        kind="fact",
        source_bot="robin",
        subject="promo-fee",
        tags=["valid-from:2026-01-01", "valid-until:2026-08-01"],
        created_at="2026-01-01T10:00:00+00:00",
    )
    store._conn.execute(
        "UPDATE memories SET valid_from = '2026-01-01', valid_until = '2026-08-01' WHERE id = ?",
        (promo_id,),
    )
    store._conn.commit()

    # Inside the validity window relative to today=2026-06-15 even when host date is 2027+.
    ans_in = store.ask("What is the promo fee?", viewer="robin", today=date(2026, 6, 15))
    assert ans_in["current"] is not None
    assert ans_in["current"]["id"] == promo_id

    # After valid_until relative to today=2026-09-01, the expired row is hidden.
    ans_after = store.ask("What is the promo fee?", viewer="robin", today=date(2026, 9, 1))
    assert ans_after["current"] is None


def test_w2c2_ask_as_of_filters_future_rows_from_related(store: MemoryStore) -> None:
    _ensure_validity_columns(store)
    api = store.add_entity("staging-api", "thing")
    q1 = store.remember(
        "staging-api rate limit is 100 rpm in Q1",
        kind="fact",
        source_bot="robin",
        subject="rate-limit-q1",
        entities=[api["id"]],
        created_at="2026-01-02T10:00:00+00:00",
    )
    q2 = store.remember(
        "staging-api rate limit is 250 rpm in Q2",
        kind="fact",
        source_bot="robin",
        subject="rate-limit-q2",
        entities=[api["id"]],
        created_at="2026-04-02T10:00:00+00:00",
    )
    store._conn.execute(
        "UPDATE memories SET valid_from = '2026-01-01', valid_until = '2026-03-31' WHERE id = ?",
        (q1,),
    )
    store._conn.execute(
        "UPDATE memories SET valid_from = '2026-04-01', valid_until = '2026-06-30' WHERE id = ?",
        (q2,),
    )
    store._conn.commit()

    # Inline as_of cue excludes future q2 from both current and related.
    ans_cue = store.ask(
        "What is the staging-api rate limit as of 2026-03-15?",
        entity="staging-api",
        viewer="robin",
        today=date(2026, 6, 15),
    )
    assert ans_cue["current"] is not None
    assert ans_cue["current"]["id"] == q1
    assert all(r["id"] != q2 for r in ans_cue["related"])

    # Explicit as_of kwarg behaves identically.
    ans_kw = store.ask(
        "What is the staging-api rate limit?",
        entity="staging-api",
        viewer="robin",
        today=date(2026, 6, 15),
        as_of="2026-03-15",
    )
    assert ans_kw["current"] is not None
    assert ans_kw["current"]["id"] == q1
    assert all(r["id"] != q2 for r in ans_kw["related"])


def test_store_fts_bm25_idf_and_phrase_tf_stale_totals_fallback(
    store: MemoryStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    from recallkeeper_mcp import store_fts

    assert store_fts._bm25_idf(1, 5) == store_fts._BM25_MIN_IDF
    assert store_fts._bm25_idf(0, 0) == store_fts._BM25_MIN_IDF
    assert store_fts._bm25_idf(2, -1) == store_fts._BM25_MIN_IDF
    assert store_fts._bm25_idf(10, 2) > store_fts._BM25_MIN_IDF

    store.remember("Cobalt widget alpha beta", kind="fact", source_bot="robin")
    store.remember("Cobalt widget gamma delta", kind="fact", source_bot="robin")

    # Simulate a WAL race where _fts_index_totals reports fewer rows (1) than matched hits (2).
    monkeypatch.setattr(store, "_fts_index_totals", lambda _cache: (1, 4.0))
    rowids, counts = store._phrase_tf({}, "cobalt")
    assert rowids.size == 2
    assert counts.tolist() == [1.0, 1.0]


