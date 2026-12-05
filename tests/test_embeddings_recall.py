from __future__ import annotations

from pathlib import Path

import pytest

from recallkeeper_mcp.embeddings import EmbeddingService
from recallkeeper_mcp.store import MemoryStore

pytestmark = pytest.mark.model


@pytest.fixture
def embedding_store(tmp_path: Path) -> MemoryStore:
    emb = EmbeddingService.create(allow_download=False)
    if not emb.enabled:
        pytest.fail(
            "Embedding model unavailable: set FASTEMBED_CACHE_PATH to a directory holding the "
            f"cached model ({emb.last_error})"
        )
    db = tmp_path / "emb.db"
    store = MemoryStore(db, emb)
    yield store
    store.close()


def test_hybrid_recall_paraphrase(embedding_store: MemoryStore) -> None:
    store = embedding_store
    # A realistic store: with fewer than 20 rows the relevance floor has no statistics and only
    # its hard value applies, so the paraphrase is checked among unrelated memories.
    fillers = [
        "The plumber fixed the kitchen sink on Tuesday.", "Garbage pickup moved to Thursday mornings.",
        "The car is due for an oil change next month.", "Soccer practice is at the park on Saturdays.",
        "The router password is kept in the family password manager.", "Dentist checkup booked for the kids.",
        "The water heater warranty runs until 2028.", "Grandma likes peppermint tea.",
        "The lawn mower needs a new blade.", "Library books are due back on the 14th.",
        "The basement light switch is broken.", "Piano lessons moved to Wednesday afternoons.",
        "Electric bill is paid automatically each month.", "The dog needs a rabies shot this spring.",
        "School pictures are next Friday.", "The printer is out of black ink.",
        "Mortgage statement arrives on the first.", "The garden hose has a leak near the tap.",
        "Birthday party supplies are in the hall closet.", "The furnace filter was replaced in October.",
        "Car insurance renews in March.", "The kids prefer pancakes on Sundays.",
        "The spare house key is with the neighbor.", "Recycling goes out every other week.",
        "The smoke detector batteries were changed.", "Swim lessons start in January.",
        "The fridge water filter needs replacing.", "Snow tires are stored in the garage.",
        "The cable bill went up by ten dollars.", "Field trip permission slip is due Monday.",
    ]
    for text in fillers:
        store.remember(text, "fact", "the-steward")
    store.remember(
        "We decided the family vacation will be in Portugal during July.",
        "decision",
        "the-steward",
        subject="vacation",
    )
    results = store.recall("Where are we going on holiday this summer?", limit=5)
    assert results
    assert "Portugal" in results[0]["content"]
