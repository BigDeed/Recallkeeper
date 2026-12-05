"""Recall quality: relevance floor, real keywords, item scores, pool size, subject case, the
LIKE fallback, filtered candidates and the G1 boundary.

The semantic tests use BowEmbeddings from tests/test_audit.py (deterministic bag of words) with
a small synonym map, so a paraphrase can match a row without sharing a keyword with it. Each
test checks its cosine preconditions with the same embedder, so a hash collision would show up
as a clear precondition failure rather than a confusing result. Stores with fewer than
RecallFloor.min_rows rows have no z statistics, so only the hard floor applies there.
"""

from __future__ import annotations

import dataclasses
import re
from pathlib import Path

import numpy as np
import pytest

from recallkeeper_mcp.client_policy import FLEET_DEFAULT, ClientPolicy, install_policies
from recallkeeper_mcp.config import (
    RECALL_HUB_Z,
    RECALL_MIN_COSINE,
    RECALL_MIN_Z,
    RECALL_SOFT_COSINE,
    RecallFloor,
    Settings,
    load_settings,
    parse_min_cosine,
    parse_z,
    recall_min_cosine_from_env,
)
from recallkeeper_mcp.embeddings import cosine_similarity
from recallkeeper_mcp.store import RECALL_COMMON_WORDS, MemoryStore, _floor_words
from recallkeeper_mcp.vector_index import floor_passes, relevance_mask, z_stats
from tests.test_audit import BowEmbeddings

FLOOR = 0.62
# Mechanism tests pin explicit values so they do not move with the calibrated defaults.
DEFAULT_FLOOR = RecallFloor(hard=0.62, soft=0.55, min_z=3.0, hub_z=1.5)
# Every candidate passes: shows what the index and SQL return before any relevance decision.
NO_FLOOR = RecallFloor(hard=0.0, soft=0.0, min_z=-100.0, hub_z=-100.0)


class SynonymBow(BowEmbeddings):
    """BowEmbeddings with a few synonyms folded together before hashing."""

    SYNONYMS = {
        "holiday": "vacation",
        "trip": "vacation",
        "summer": "july",
        "voyage": "travel",
    }

    def embed(self, texts: list[str]) -> list[np.ndarray]:
        folded = [
            " ".join(self.SYNONYMS.get(w, w) for w in re.findall(r"[a-z0-9]+", t.lower()))
            for t in texts
        ]
        return super().embed(folded)


def _policy(client_id: str, bots: list[str], sens: tuple[str, ...] = ()) -> ClientPolicy:
    return dataclasses.replace(
        FLEET_DEFAULT,
        client_id=client_id,
        allowed_bots=frozenset(bots),
        owner_words=False,
        sensitivity_read=frozenset(sens),
    )


@pytest.fixture(autouse=True)
def _policies(_install_token_policies: None) -> None:
    install_policies(
        {"fleet": FLEET_DEFAULT, "claude-code": _policy("claude-code", ["claude-code"])}
    )


def _new_store(path: Path, enabled: bool = True) -> MemoryStore:
    emb = SynonymBow(model_name="bow", enabled=enabled, _model=None)
    return MemoryStore(path, emb, recall_floor=DEFAULT_FLOOR)


@pytest.fixture
def bow_store(tmp_path: Path) -> MemoryStore:
    mem = _new_store(tmp_path / "rq.db")
    yield mem
    mem.close()


GARAGE = "The garage door code is kept in the kitchen drawer"
PIANO = "Tessa takes piano lessons every Tuesday after school"
TEA = "Tessa drinks green tea"
VACATION = "Family vacation in July"


def _seed(store: MemoryStore) -> dict[str, str]:
    return {
        "garage": store.remember(GARAGE, "fact", "the-steward"),
        "piano": store.remember(PIANO, "fact", "juno", subject="Tessa"),
        "tea": store.remember(TEA, "fact", "juno", subject="Tessa"),
        "vacation": store.remember(VACATION, "fact", "the-steward", subject="travel"),
    }


FILLER_WORDS = (
    "lantern copper meadow violet harbor quartz falcon orchard pebble saddle thimble "
    "walnut cobalt marble juniper canyon ember glacier hazel ivory jasper kettle lotus "
    "mosaic nectar opal prairie quiver raven sierra tundra umber velvet willow yonder zephyr"
).split()


def _fillers(store: MemoryStore, n: int, bot: str = "juno") -> list[str]:
    """n unrelated rows of five filler words each (low cosine to the test queries)."""
    out = []
    for i in range(n):
        words = [FILLER_WORDS[(i * 7 + j * 3) % len(FILLER_WORDS)] for j in range(5)]
        out.append(store.remember(" ".join(words) + f" entry{i}", "fact", bot))
    return out


def _cos(store: MemoryStore, a: str, b: str) -> float:
    va, vb = store.embeddings.embed([a, b])
    return cosine_similarity(va, vb)


def _ids(results: list[dict]) -> list[str]:
    return [r["id"] for r in results]


# ------------------------------------------------------------------ relevance floor


def test_off_topic_query_returns_nothing(bow_store: MemoryStore) -> None:
    _seed(bow_store)
    query = "quantum chromodynamics lecture"
    assert max(_cos(bow_store, query, t) for t in (GARAGE, PIANO, TEA, VACATION)) < FLOOR
    assert bow_store.recall(query) == []


def test_off_topic_query_with_common_words_returns_nothing(bow_store: MemoryStore) -> None:
    ids = _seed(bow_store)
    query = "what is the weather"
    assert {"what", "is", "the"} <= RECALL_COMMON_WORDS and "weather" not in RECALL_COMMON_WORDS
    assert max(_cos(bow_store, query, t) for t in (GARAGE, PIANO, TEA, VACATION)) < FLOOR
    # The keyword search itself still matches the common words (its query is unchanged)...
    assert ids["garage"] in _ids(bow_store.recall(query, floor=NO_FLOOR))
    # ...but a hit on common words alone does not clear the floor.
    assert bow_store.recall(query) == []


def test_semantic_only_hit_above_floor_is_returned(bow_store: MemoryStore) -> None:
    ids = _seed(bow_store)
    query = "summer holiday"
    assert _cos(bow_store, query, VACATION) >= FLOOR
    out = bow_store.recall(query)
    assert _ids(out) == [ids["vacation"]]
    item = out[0]
    assert item["matched_by"] == "semantic"
    assert item["cosine"] >= FLOOR and item["score"] > 0


def test_keyword_hit_below_floor_is_kept(bow_store: MemoryStore) -> None:
    ids = _seed(bow_store)
    assert _cos(bow_store, "piano", PIANO) < FLOOR
    out = bow_store.recall("piano")
    assert _ids(out) == [ids["piano"]]
    assert out[0]["matched_by"] == "keyword"
    assert out[0]["cosine"] is not None and out[0]["cosine"] < FLOOR


def test_every_item_has_score_cosine_and_matched_by(bow_store: MemoryStore) -> None:
    ids = _seed(bow_store)
    assert _cos(bow_store, "tessa tea", TEA) >= FLOOR
    out = bow_store.recall("tessa tea")
    assert out and out[0]["id"] == ids["tea"]
    assert out[0]["matched_by"] == "both"
    seen = set()
    for query in ("tessa tea", "piano", "summer holiday", "garage code"):
        for item in bow_store.recall(query):
            assert {"score", "cosine", "matched_by"} <= item.keys()
            assert isinstance(item["score"], float) and item["score"] > 0
            assert isinstance(item["cosine"], float)
            assert item["matched_by"] in {"keyword", "semantic", "both"}
            seen.add(item["matched_by"])
    assert seen == {"keyword", "semantic", "both"}
    # Fused order: the score never increases down the list.
    out = bow_store.recall("tessa", floor=NO_FLOOR)
    scores = [r["score"] for r in out]
    assert scores == sorted(scores, reverse=True)


def test_empty_query_returns_recent_rows(bow_store: MemoryStore) -> None:
    old = bow_store.remember("Oldest note about the shed", "fact", "juno", created_at="2026-01-01T00:00:00Z")
    mid = bow_store.remember("Middle note about the shed", "fact", "juno", created_at="2026-02-01T00:00:00Z")
    new = bow_store.remember("Newest note about the shed", "fact", "juno", created_at="2026-03-01T00:00:00Z")
    for query in ("", "   "):
        out = bow_store.recall(query, limit=2)
        assert _ids(out) == [new, mid]
        assert all(r["matched_by"] == "recent" for r in out)
        assert all(r["score"] is None and r["cosine"] is None for r in out)
    assert old in _ids(bow_store.recall("", limit=10))


def test_limit_100_over_150_matches_returns_100(store: MemoryStore, bow_store: MemoryStore) -> None:
    # Embeddings off: 150 keyword hits, the pool is max(50, 3 * limit).
    for i in range(150):
        store.remember(f"Grocery list entry {i} for the weekly shop", "fact", "juno")
    out = store.recall("grocery", limit=100)
    assert len(out) == 100 and all(r["matched_by"] == "keyword" for r in out)
    assert len(store.recall("grocery", limit=500)) == 100  # limit is still capped at 100
    # Embeddings on: 150 index candidates pass SQL, and the pool keeps 100 of them. (With the
    # default floor these near-identical rows would be dropped by the hub rule: none of them
    # stands out from the others.)
    for i in range(150):
        bow_store.remember(f"grocery shop {i}", "fact", "juno")
    out = bow_store.recall("grocery shop", limit=100, floor=NO_FLOOR)
    assert len(out) == 100 and all(r["matched_by"] in ("semantic", "both") for r in out)


# ------------------------------------------------------------------ M2: soft floor and hubs


def test_relevance_mask_pure_function() -> None:
    rng = np.random.default_rng(3)
    population = np.clip(rng.normal(0.40, 0.05, 200), 0, 1)
    mean, std = z_stats(population)
    assert mean == pytest.approx(population.mean()) and std == pytest.approx(population.std())
    cands = np.array([0.58, 0.58, 0.70, 0.70, 0.50])
    # z: 0.58 -> about 3.6; 0.70 -> about 6. Population variants change z only.
    out = relevance_mask(cands, DEFAULT_FLOOR, population=population)
    assert out.tolist() == [True, True, True, True, False]
    # Soft floor needs a clear outlier: with min_z above its z, 0.58 fails, 0.70 still passes.
    strict = RecallFloor(min_z=10.0)
    assert relevance_mask(cands, strict, population=population).tolist() == [False, False, True, True, False]
    # Hub rule: above the hard floor but not an outlier (z below hub_z) is dropped.
    hubby = np.full(200, 0.69)
    hubby[:100] = 0.71
    assert relevance_mask([0.71], DEFAULT_FLOOR, population=hubby).tolist() == [False]
    assert relevance_mask([0.71], RecallFloor(hub_z=0.5), population=hubby).tolist() == [True]
    # Too few rows (or all equal) for statistics: the hard floor alone decides.
    assert z_stats(population[:10]) is None and z_stats(np.full(50, 0.5)) is None
    assert relevance_mask([0.60, 0.63], DEFAULT_FLOOR, population=population[:10]).tolist() == [False, True]
    assert floor_passes([0.60, 0.63], None, DEFAULT_FLOOR).tolist() == [False, True]
    assert floor_passes([0.56, 0.56], [3.5, 2.0], DEFAULT_FLOOR).tolist() == [True, False]


def test_soft_floor_keeps_a_clear_outlier(tmp_path: Path) -> None:
    store = _new_store(tmp_path / "soft.db")
    try:
        target = store.remember(
            "vacation july travel plans with grandparents booked early this", "fact", "juno"
        )
        query = "holiday summer voyage"  # folds to "vacation july travel": no shared keyword
        cos = _cos(store, query, "vacation july travel plans with grandparents booked early this")
        assert DEFAULT_FLOOR.soft <= cos < DEFAULT_FLOOR.hard
        assert store.recall(query) == []  # one row: no statistics, hard floor only
        _fillers(store, 40)
        out = store.recall(query)
        assert _ids(out) == [target] and out[0]["matched_by"] == "semantic"
        assert store.recall(query, floor=dataclasses.replace(DEFAULT_FLOOR, min_z=50.0)) == []
    finally:
        store.close()


def test_hub_rule_drops_rows_that_are_not_outliers(tmp_path: Path) -> None:
    store = _new_store(tmp_path / "hub.db")
    try:
        # Many rows are as close to the query as each other: none stands out (z below hub_z).
        cluster = [store.remember(f"delta gamma beta alpha item{i}", "fact", "juno") for i in range(30)]
        _fillers(store, 10)
        query = "alpha beta gamma delta"
        assert _cos(store, query, "delta gamma beta alpha item1") >= RECALL_MIN_COSINE
        assert store.recall(query) == []
        relaxed = store.recall(query, limit=100, floor=RecallFloor(hub_z=0.0))
        assert set(_ids(relaxed)) == set(cluster)
    finally:
        store.close()


# ------------------------------------------------------------------ M1: real keywords


def test_common_word_list() -> None:
    for word in ("not", "no", "never", "nothing", "without", "cannot", "don", "doesn", "didn",
                 "won", "isn", "aren", "wasn", "want", "wants", "like", "likes", "tell", "think",
                 "know", "need", "please", "get", "make", "use", "el", "la", "los", "las", "de",
                 "del", "que", "en", "es", "un", "una", "y", "por", "para", "con", "se", "lo",
                 "robin", "juno", "abacus", "pike", "claude", "recallkeeper", "milo"):
        assert word in RECALL_COMMON_WORDS, word
    # These broke "IT", "AT&T", "10 am", "who is ...": the df rule decides them now.
    for word in ("it", "us", "who", "am", "can", "at", "s", "t", "d", "m"):
        assert word not in RECALL_COMMON_WORDS, word
    # Month names and "will" stay meaningful; ordinary words inside bot aliases stay keywords.
    for word in ("may", "march", "july", "will", "doctor", "code", "manager", "smoke", "agent"):
        assert word not in RECALL_COMMON_WORDS, word
    # A contraction ending is not a keyword; a name with an apostrophe is.
    assert _floor_words("what's the capital of France") == ["capital", "france"]
    assert _floor_words("I don't like Robin’s car") == ["car"]
    assert _floor_words("O'Brien AT&T 10 am") == ["o", "brien", "at", "t", "10", "am"]


def test_frequent_word_is_not_a_real_keyword_but_a_rare_name_is(tmp_path: Path) -> None:
    store = _new_store(tmp_path / "df.db")
    try:
        _fillers(store, 18)
        frequent = [
            store.remember(f"wombat sighting {i} near the old quarry road by the river bend", "fact", "juno")
            for i in range(10)
        ]
        rowan = [
            store.remember(f"Rowan packed the camping gear in the blue duffel bag {i}", "fact", "juno")
            for i in range(2)
        ]
        # wombat is in 10 of 30 rows (over 15%); Rowan in 2 (under max(3, 15%)).
        for row in ("wombat sighting 1 near the old quarry road by the river bend",
                    "Rowan packed the camping gear in the blue duffel bag 1"):
            assert _cos(store, "wombat quantum", row) < RECALL_SOFT_COSINE
            assert _cos(store, "rowan quantum", row) < RECALL_SOFT_COSINE
        assert store.recall("wombat quantum") == []
        assert set(_ids(store.recall("wombat quantum", floor=NO_FLOOR))) >= set(frequent)
        out = store.recall("rowan quantum")
        assert set(_ids(out)) == set(rowan) and {r["matched_by"] for r in out} == {"keyword"}
    finally:
        store.close()


def test_word_frequency_counts_only_rows_the_caller_may_see(tmp_path: Path) -> None:
    store = _new_store(tmp_path / "dfvis.db")
    try:
        _fillers(store, 20)
        hidden = [
            store.remember(f"zebra clinic visit {i} for the yearly checkup and the forms", "fact", "juno")
            for i in range(10)
        ]
        assert {store._conn.execute("SELECT sensitivity FROM memories WHERE id = ?", (h,)).fetchone()[0]
                for h in hidden} == {"medical"}
        seen = store.remember("The zebra puzzle has a thousand pieces and a missing corner", "fact", "juno")
        # Anonymous viewer: 1 of 21 visible rows has zebra, so it is a real keyword.
        assert _ids(store.recall("zebra quantum")) == [seen]
        # juno sees 11 of 31: too frequent, so no real keyword and nothing above the floor.
        assert store.recall("zebra quantum", viewer="juno") == []
    finally:
        store.close()


# ------------------------------------------------------------------ M3: substring fallback


def test_partial_word_finds_its_row_with_embeddings_on(bow_store: MemoryStore) -> None:
    ids = _seed(bow_store)
    harbor = bow_store.remember("The car insurance with Harborline renews in August", "fact", "juno")
    out = bow_store.recall("Harborl")
    assert _ids(out)[:1] == [harbor] and out[0]["matched_by"] == "text"
    assert out[0]["score"] is None and isinstance(out[0]["cosine"], float)
    # A common word or a short fragment never turns into "every row containing it".
    assert bow_store.recall("the") == []
    assert bow_store.recall("ki") == []
    assert bow_store.recall("what is the weather") == []
    # Text matches come first when the keyword search found nothing but semantics did.
    out = bow_store.recall("Harborl", floor=NO_FLOOR)
    assert len(out) > 1 and set(_ids(out[1:])) <= set(ids.values())
    assert out[0]["id"] == harbor and out[0]["matched_by"] == "text"
    assert {r["matched_by"] for r in out[1:]} == {"semantic"}


def test_text_fallback_is_labelled_with_embeddings_off(store: MemoryStore) -> None:
    mid = store.remember("The wifi password hint is fizzbuzz", "fact", "juno")
    out = store.recall("zzbu")
    assert _ids(out) == [mid]
    assert out[0]["matched_by"] == "text" and out[0]["score"] is None and out[0]["cosine"] is None


# ------------------------------------------------------------------ M4 and filters


def test_selective_filter_scores_only_matching_rows(bow_store: MemoryStore, monkeypatch) -> None:
    ids = _seed(bow_store)
    _fillers(bow_store, 60)

    def no_walk(*args, **kwargs):  # noqa: ANN002, ANN003
        raise AssertionError("a filter under the cap must not walk the index")

    monkeypatch.setattr(bow_store, "_walk_candidates", no_walk)
    direct = bow_store.recall("tessa", subject="tessa", floor=NO_FLOOR)
    assert set(_ids(direct)) == {ids["piano"], ids["tea"]}
    monkeypatch.undo()
    # Over the cap the index walk is used, with the same result.
    monkeypatch.setattr(bow_store, "_FILTER_SCORE_CAP", 1)
    walked = bow_store.recall("tessa", subject="tessa", floor=NO_FLOOR)
    assert _ids(walked) == _ids(direct)


def test_subject_filter_ignores_case_in_recall(bow_store: MemoryStore) -> None:
    ids = _seed(bow_store)
    for subject in ("tessa", "TESSA", "Tessa"):
        assert set(_ids(bow_store.recall("tessa", subject=subject, floor=NO_FLOOR))) == {
            ids["piano"],
            ids["tea"],
        }
    assert bow_store.recall("tessa", subject="kaylb", floor=NO_FLOOR) == []
    assert "ASCII" in MemoryStore.recall.__doc__


def test_subject_filter_ignores_case_in_decisions(store: MemoryStore) -> None:
    out = store.remember_detailed(
        "Fence gets painted blue in spring", "decision", "robin", provenance="owner_words",
        subject="House",
    )
    assert out["kind"] == "decision"
    for subject in ("house", "HOUSE", "House"):
        assert [d["id"] for d in store.decisions(subject=subject)] == [out["id"]]
    assert store.decisions(subject="garden") == []


# ------------------------------------------------------------------ embeddings off


def test_embeddings_off_keeps_keyword_behavior(store: MemoryStore) -> None:
    garage = store.remember(GARAGE, "fact", "the-steward")
    piano = store.remember(PIANO, "fact", "juno")
    out = store.recall("what is the weather")
    # No floor without embeddings: common-word hits come back exactly as before.
    assert garage in _ids(out)
    assert all(r["cosine"] is None and r["matched_by"] == "keyword" for r in out)
    assert all(isinstance(r["score"], float) for r in out)
    assert _ids(store.recall("piano")) == [piano]


def test_embeddings_on_without_vectors_keeps_real_keyword_hits(tmp_path: Path) -> None:
    mem = _new_store(tmp_path / "late.db", enabled=False)
    try:
        piano = mem.remember(PIANO, "fact", "juno")
        mem.embeddings.enabled = True  # the model arrives later; this row has no vector yet
        out = mem.recall("piano")
        assert _ids(out) == [piano]
        assert out[0]["cosine"] is None and out[0]["matched_by"] == "keyword"
        assert mem.recall("what is the weather") == []
    finally:
        mem.close()


# ------------------------------------------------------------------ G1 boundary


def test_restricted_client_never_gets_hidden_rows_from_the_index(bow_store: MemoryStore) -> None:
    # Hidden rows that are the best semantic matches for the query, plus a few visible ones.
    hidden = [
        bow_store.remember(f"Jonah pediatrician checkup number {i} in July", "fact", "juno")
        for i in range(70)
    ]
    rows = bow_store._conn.execute(
        "SELECT sensitivity FROM memories WHERE id IN (%s)" % ",".join("?" * len(hidden)), hidden
    ).fetchall()
    assert {r[0] for r in rows} == {"medical"}
    visible = [
        bow_store.remember(f"Shared calendar note {i} for July", "fact", "claude-code")
        for i in range(5)
    ]
    query = "pediatrician checkup in July"
    # Positive control: a privileged viewer gets the hidden rows from the same paths.
    assert set(hidden) & set(_ids(bow_store.recall(query, limit=100, viewer="juno", floor=NO_FLOOR)))
    for viewer, client in (("claude-code", "claude-code"), (None, "fleet"), ("pike", "fleet")):
        got = _ids(bow_store.recall(query, limit=100, viewer=viewer, client_id=client, floor=NO_FLOOR))
        assert not set(got) & set(hidden), (viewer, client)
        assert set(got) == set(visible), (viewer, client)
        # Semantic-only path (no keyword overlap at all): still filtered by visibility.
        got = _ids(bow_store.recall("summer", limit=100, viewer=viewer, client_id=client, floor=NO_FLOOR))
        assert not set(got) & set(hidden), (viewer, client)
        # Filtered path (direct scoring of the filter's rows) and the index walk.
        got = _ids(bow_store.recall(query, limit=100, kind="fact", viewer=viewer, client_id=client,
                                    floor=NO_FLOOR))
        assert set(got) == set(visible), (viewer, client)
    # vector_neighbors applies the caller's visibility itself and walks past hidden top hits.
    qvec = bow_store.embeddings.embed_one(query)
    near = bow_store.vector_neighbors(qvec, k=10, viewer="claude-code", client_id="claude-code")
    assert {mid for mid, _ in near} == set(visible)
    assert bow_store.vector_neighbors(qvec, k=1, viewer="juno", client_id="fleet")[0][0] in hidden


def test_vector_neighbors_requires_a_viewer_and_excludes_retired_rows(bow_store: MemoryStore) -> None:
    store = bow_store
    qvec = store.embeddings.embed_one("garden hose storage")
    with pytest.raises(TypeError):
        store.vector_neighbors(qvec)  # viewer and client_id are required
    hidden = store.remember("garden hose repair kit receipt", "fact", "juno", sensitivity="medical")
    gone = store.remember("garden hose nozzle was lost", "fact", "juno")
    store.forget(gone, "test", "juno")
    old = store.remember("garden hose storage is in the shed", "fact", "juno")
    new = store.supersede(old, "garden hose storage is in the garage", "juno")
    anon = [mid for mid, _ in store.vector_neighbors(qvec, k=10, viewer=None, client_id="fleet")]
    assert anon == [new]
    juno = [mid for mid, _ in store.vector_neighbors(qvec, k=10, viewer="juno", client_id="fleet")]
    assert set(juno) == {new, hidden}
    with_old = store.vector_neighbors(qvec, k=10, viewer="juno", client_id="fleet", include_superseded=True)
    assert {mid for mid, _ in with_old} == {new, hidden, old}
    extra = store.vector_neighbors(qvec, "m.source_bot = ?", ["nobody"], k=10, viewer="juno", client_id="fleet")
    assert extra == []
    assert store.vector_neighbors(qvec, k=10, viewer="juno", client_id="fleet", min_cosine=0.99) == []


def test_stats_embeddings_missing_is_scoped(tmp_path: Path) -> None:
    mem = _new_store(tmp_path / "miss.db", enabled=False)
    try:
        mem.remember("Jonah pediatrician is on Main Street", "fact", "juno")
        mem.remember("Tessa likes tea", "fact", "claude-code")
        gone = mem.remember("Old shed note", "fact", "juno")
        mem.forget(gone, "obsolete", "juno")
        assert mem.stats()["embeddings_missing"] == 2  # fleet: every row, forgotten rows excluded
        assert mem.stats(viewer="claude-code", client_id="claude-code")["embeddings_missing"] == 1
        mem.embeddings.enabled = True
        mem.backfill_embeddings()
        assert mem.stats()["embeddings_missing"] == 0
    finally:
        mem.close()


# ------------------------------------------------------------------ configuration


def test_floor_configuration(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    # Calibrated on a real corpus; the value is pinned so a change is deliberate.
    assert (RECALL_MIN_COSINE, RECALL_SOFT_COSINE, RECALL_MIN_Z, RECALL_HUB_Z) == (0.64, 0.60, 3.0, 2.5)
    for name in ("MIN_COSINE", "SOFT_COSINE", "MIN_Z", "HUB_Z"):
        monkeypatch.delenv(f"RECALLKEEPER_RECALL_{name}", raising=False)
    assert recall_min_cosine_from_env() == 0.64
    settings = load_settings()
    assert settings.recall_floor == RecallFloor()
    monkeypatch.setenv("RECALLKEEPER_RECALL_MIN_COSINE", "0.5")
    monkeypatch.setenv("RECALLKEEPER_RECALL_SOFT_COSINE", "0.45")
    monkeypatch.setenv("RECALLKEEPER_RECALL_MIN_Z", "2.5")
    monkeypatch.setenv("RECALLKEEPER_RECALL_HUB_Z", "1")
    settings = load_settings()
    assert (settings.recall_min_cosine, settings.recall_soft_cosine, settings.recall_min_z,
            settings.recall_hub_z) == (0.5, 0.45, 2.5, 1.0)
    mem = MemoryStore(tmp_path / "env.db", SynonymBow(model_name="bow", enabled=True, _model=None))
    try:
        assert mem.recall_floor == RecallFloor(hard=0.5, soft=0.45, min_z=2.5, hub_z=1.0)
        assert mem.recall_min_cosine == 0.5
    finally:
        mem.close()
    mem = MemoryStore(
        tmp_path / "args.db", SynonymBow(model_name="bow", enabled=True, _model=None),
        recall_min_cosine=0.7, recall_hub_z=0.0,
    )
    try:
        assert mem.recall_floor == RecallFloor(hard=0.7, soft=0.45, min_z=2.5, hub_z=0.0)
    finally:
        mem.close()
    for name, bad in (("MIN_COSINE", "1.5"), ("SOFT_COSINE", "-0.1"), ("MIN_Z", "nan"), ("HUB_Z", "abc")):
        monkeypatch.setenv(f"RECALLKEEPER_RECALL_{name}", bad)
        with pytest.raises(ValueError, match=f"RECALLKEEPER_RECALL_{name}"):
            load_settings()
        monkeypatch.delenv(f"RECALLKEEPER_RECALL_{name}")
    for bad in (1.01, -1, True, "x", None):
        with pytest.raises(ValueError):
            parse_min_cosine(bad)
    for bad in (float("inf"), float("nan"), True, "x", 101):
        with pytest.raises(ValueError):
            parse_z(bad)
    assert parse_min_cosine(0) == 0.0 and parse_min_cosine("1") == 1.0 and parse_z("-2") == -2.0
    with pytest.raises(ValueError):
        RecallFloor(min_rows=1)
    with pytest.raises(ValueError):
        Settings(
            data_dir=tmp_path, token_file=tmp_path / "t", host="127.0.0.1", port=1,
            max_content_bytes=1, rate_limit_per_minute=1, recall_soft_cosine=2.0,
        )


def test_min_cosine_argument_overrides_the_hard_floor(bow_store: MemoryStore) -> None:
    ids = _seed(bow_store)
    assert _ids(bow_store.recall("summer holiday", min_cosine=0.99)) == []
    assert ids["vacation"] in _ids(bow_store.recall("summer holiday", min_cosine=0.1))
    with pytest.raises(ValueError):
        bow_store.recall("summer holiday", min_cosine=3)
