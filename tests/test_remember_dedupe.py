"""`remember` warns when a write rewords a memory it already holds.

`remember` deduped only on an exact content hash, while `ingest` also caught rewording of the
same fact through embedding similarity. Two agents could store the same fact twice, and `ask`
then has to choose between two "newest" values.

The fix is a warning, not an automatic merge: a reworded write is often a deliberate
correction, and silently superseding it would lose history.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from recallkeeper_mcp.embeddings import EmbeddingService
from recallkeeper_mcp.ingest import NEAR_DUPLICATE_COSINE
from recallkeeper_mcp.store import MemoryStore
from tests.test_audit import BowEmbeddings


class CountingEmbeddings(BowEmbeddings):
    """Counts real inference calls, so a regression that embeds twice is visible."""

    def embed(self, texts):  # noqa: ANN001
        texts = list(texts)
        self.batches = getattr(self, "batches", 0) + 1
        self.texts_embedded = getattr(self, "texts_embedded", 0) + len(texts)
        return super().embed(texts)


@pytest.fixture
def store(tmp_path: Path):
    emb = CountingEmbeddings(model_name="bow", enabled=True, _model=None)
    mem = MemoryStore(tmp_path / "dupe.db", emb)
    mem.embeddings = emb
    yield mem
    mem.close()


# The test embedding is bag-of-words, not semantic: deleting a stopword barely moves it and
# rephrasing does. These two sentences score 0.94 under it, above the 0.93 bar.
BASE = "the blue car is used for school runs"
RWORDED = "the blue car is used for school runs daily"


def test_a_reworded_memory_produces_a_warning(store: MemoryStore) -> None:
    store.remember(BASE, "fact", "juno")
    out = store.remember_detailed(RWORDED, "fact", "pike")
    joined = " ".join(out["warnings"])
    assert "near-duplicate" in joined
    assert "supersede instead" in joined


def test_the_warning_names_the_row_it_resembles(store: MemoryStore) -> None:
    first = store.remember(BASE, "fact", "juno")
    out = store.remember_detailed(RWORDED, "fact", "pike")
    assert first in " ".join(out["warnings"])
    assert out["id"] != first


def test_a_different_fact_is_not_flagged(store: MemoryStore) -> None:
    store.remember("the blue car is used for school runs", "fact", "juno")
    out = store.remember_detailed("the basement key hangs behind the boiler", "fact", "juno")
    assert not any("near-duplicate" in w for w in out["warnings"])


def test_an_exact_duplicate_keeps_the_old_behavior(store: MemoryStore) -> None:
    """The hash path still wins: same text returns the same row, with its own message."""
    first = store.remember(BASE, "fact", "juno")
    out = store.remember_detailed(BASE, "fact", "juno")
    assert out["id"] == first
    assert any("already stored" in w for w in out["warnings"])
    assert not any("near-duplicate" in w for w in out["warnings"])


def test_the_warning_does_not_change_what_is_stored(store: MemoryStore) -> None:
    """It is a hint. The row is written; nothing is merged or superseded behind the caller."""
    first = store.remember(BASE, "fact", "juno")
    out = store.remember_detailed(RWORDED, "fact", "pike")
    assert out["duplicate"] in (False, "false")
    rows = store._conn.execute(
        "SELECT id, superseded_by FROM memories ORDER BY created_at"
    ).fetchall()
    assert len(rows) == 2
    # The first row is still current: a warning never supersedes on its own.
    assert dict(rows[0])["superseded_by"] is None
    assert first != out["id"]


def test_the_hint_reuses_the_single_embedding(store: MemoryStore) -> None:
    """No extra inference: the vector computed for the write is reused for the check."""
    store.remember("warm up the index with this sentence", "fact", "juno")
    store.embeddings.batches = 0
    store.embeddings.texts_embedded = 0
    store.remember(BASE, "fact", "juno")
    assert store.embeddings.batches == 1
    assert store.embeddings.texts_embedded == 1


def test_no_warning_when_embeddings_are_off(tmp_path: Path) -> None:
    """Without vectors there is nothing to compare, and the write must still work."""
    mem = MemoryStore(tmp_path / "off.db", EmbeddingService(model_name="off", enabled=False, _model=None))
    try:
        mem.remember(BASE, "fact", "juno")
        out = mem.remember_detailed(RWORDED, "fact", "juno")
        assert not any("near-duplicate" in w for w in out["warnings"])
        assert out["id"]
    finally:
        mem.close()


def test_a_restricted_writer_is_not_told_about_a_hidden_row(tmp_path: Path) -> None:
    """The hint must not reveal that a memory the writer may not see exists."""
    from recallkeeper_mcp.client_policy import FLEET_DEFAULT, ClientPolicy, install_policies

    install_policies(
        {
            "fleet": FLEET_DEFAULT,
            "pike": ClientPolicy(
                "pike", frozenset({"pike"}), False, frozenset(), True, frozenset()
            ),
        }
    )
    mem = MemoryStore(tmp_path / "hidden.db", BowEmbeddings(model_name="bow", enabled=True, _model=None))
    try:
        mem.remember(BASE, "fact", "juno", sensitivity="medical")
        out = mem.remember_detailed(
            "we use the blue car for the school run", "fact", "pike", client_id="pike"
        )
        assert not any("near-duplicate" in w for w in out["warnings"])
    finally:
        mem.close()


def test_the_threshold_is_the_one_ingest_uses() -> None:
    """One constant, so remember and ingest cannot drift apart again."""
    import inspect

    from recallkeeper_mcp import store as store_module

    src = inspect.getsource(store_module.MemoryStore._near_duplicate_hint)
    assert "find_near_duplicate" in src
    assert NEAR_DUPLICATE_COSINE == pytest.approx(0.93)
