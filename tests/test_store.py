from __future__ import annotations

import json

import pytest

from recallkeeper_mcp.store import MemoryStore, normalize_content


def test_fts_query_apostrophe_and_keywords(store: MemoryStore) -> None:
    q = MemoryStore._fts_query("who is Jonah's pediatrician AND NOT OR")
    assert q is not None
    assert "'" not in q
    assert '"jonah"' in q
    assert '"pediatrician"' in q
    store.remember("Jonah's pediatrician is Dr. Ana Nguyen.", "fact", "juno")
    results = store.recall("who is Jonah's pediatrician", limit=5, viewer="juno")
    assert results
    assert "pediatrician" in results[0]["content"].lower()


def test_recall_ranks_relevance_over_recency(store: MemoryStore) -> None:
    store.remember(
        "Jonah had a great soccer game last weekend with two goals.",
        "event",
        "the-steward",
        created_at="2026-11-01T12:00:00+00:00",
    )
    store.remember(
        "Jonah pediatrician is Dr. Smith at Valley Pediatrics.",
        "fact",
        "juno",
        created_at="2020-01-01T12:00:00+00:00",
    )
    results = store.recall("Jonah pediatrician", limit=5, viewer="juno")
    assert results
    assert "pediatrician" in results[0]["content"].lower()
    assert "soccer" not in results[0]["content"].lower()


def test_stats_includes_wal_size(store: MemoryStore) -> None:
    store.remember("Size probe memory for stats.", "fact", "recallkeeper")
    main_size = store.db_path.stat().st_size
    total = store._database_size_bytes()
    assert store.stats()["db_size_bytes"] == total
    assert total >= main_size


def test_remember_and_dedupe(store: MemoryStore) -> None:
    a = store.remember("We chose PostgreSQL for the abacus.", "decision", "the-curator", provenance="owner_words")
    b = store.remember("  we chose postgresql for the abacus.  ", "decision", "the-curator", provenance="owner_words")
    assert a == b


def test_supersede_and_history(store: MemoryStore) -> None:
    old = store.remember("Dinner at 6pm", "decision", "the-steward", provenance="owner_words")
    new = store.supersede(old, "Dinner at 7pm", "the-steward", provenance="owner_words")
    assert new != old
    chain = store.history(new)
    assert len(chain) == 2
    assert chain[0]["content"] == "Dinner at 6pm"
    assert chain[1]["content"] == "Dinner at 7pm"
    assert chain[0]["superseded"] is True
    assert chain[1]["superseded"] is False


def test_forget_excluded_from_recall(store: MemoryStore) -> None:
    mid = store.remember("Secret codeword alpha", "fact", "recallkeeper")
    store.forget(mid, "mistake", "recallkeeper")
    results = store.recall("codeword alpha", limit=5)
    assert all(r["id"] != mid for r in results)


def test_decisions_filters(store: MemoryStore) -> None:
    store.remember("Use Python for Pi services", "rule", "the-curator", subject="stack", provenance="owner_words")
    store.remember("Likes morning meetings", "preference", "recallkeeper")
    old = store.remember("Old rule", "rule", "the-curator", provenance="owner_words")
    store.supersede(old, "New rule", "the-curator", provenance="owner_words")
    decisions = store.decisions()
    kinds = {d["kind"] for d in decisions}
    assert kinds <= {"decision", "rule"}
    assert all(not d["superseded"] for d in decisions)
    assert any(d["content"] == "Use Python for Pi services" for d in decisions)


def test_import_export_roundtrip(store: MemoryStore, tmp_path) -> None:
    store.remember("Line one", "fact", "system", tags=["a"])
    lines = store.export_jsonl()
    assert len(lines) >= 1
    out = tmp_path / "backup.jsonl"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")

    store2_path = tmp_path / "other.db"
    from recallkeeper_mcp.embeddings import EmbeddingService

    other = MemoryStore(store2_path, EmbeddingService(model_name="x", enabled=False))
    try:
        for line in out.read_text(encoding="utf-8").splitlines():
            if line.strip():
                other.import_jsonl_line(json.loads(line))
        exported = other.export_jsonl()
        assert any("Line one" in row for row in exported)
    finally:
        other.close()


def test_markdown_import(store: MemoryStore) -> None:
    md = "- First bullet\n- Second bullet\nNot a bullet\n"
    ids = store.import_markdown_bullets(md, {"kind": "fact", "source_bot": "import"})
    assert len(ids) == 2


def test_recall_keyword_fallback(store: MemoryStore) -> None:
    store.remember("The garage door code is 1234", "fact", "the-steward")
    hits = store.recall("garage door", limit=5)
    assert hits and "garage" in hits[0]["content"].lower()


@pytest.mark.parametrize("kind", ["fact", "decision", "preference", "rule", "event"])
def test_kinds(store: MemoryStore, kind: str) -> None:
    mid = store.remember(f"Kind test {kind}", kind, "recallkeeper", provenance="owner_words")
    assert mid


def test_normalize_content() -> None:
    assert normalize_content("  Hello   World ") == "hello world"
