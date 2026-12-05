"""The hidden-row rule (R3-exact): a restricted client gets exactly the result it would get if
the rows it may not see did not exist. See tests/invariance.py.

Two viewers are checked: the restricted test client (its own token policy, the one
scripts/eval_human.py uses) on every read path, and claude-code on the fleet token on the
paths that hide rows for it (recall, ask, brief, timeline, decisions, history). On the fleet
token, stats, list_entities and the review run summary deliberately count every row (they
also serve /health), so they are not part of the rule there.

The default run covers the household fixture (a subset of its questions) and 200 tiny random
stores with the bag-of-words test embedder. `-m slow` runs 200 larger random stores on every
read path; `-m model` runs the household fixture and random stores with the real model.
"""

from __future__ import annotations

import importlib.util
import math
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pytest

from recallkeeper_mcp.client_policy import FLEET_DEFAULT, install_policies
from recallkeeper_mcp.store import MemoryStore, _fts_varints
from recallkeeper_mcp.vector_index import stable_top

from . import invariance as inv
from .fixtures import household
from .test_audit import BowEmbeddings

ROOT = Path(__file__).resolve().parent.parent
FLEET_PATHS = frozenset({"recall", "ask", "brief", "timeline", "decisions", "history", "receipts"})


def _eval_module():
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    spec = importlib.util.spec_from_file_location("eval_human_inv", ROOT / "scripts" / "eval_human.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


ev = _eval_module()


@pytest.fixture(autouse=True)
def _policies() -> None:
    install_policies({"fleet": FLEET_DEFAULT, "restricted": ev.RESTRICTED})


def _bow() -> BowEmbeddings:
    return BowEmbeddings(model_name="bow", enabled=True, _model=None)


# ------------------------------------------------------------------ household fixture


def _household_pair(tmp: Path, emb) -> tuple[MemoryStore, MemoryStore]:
    full = MemoryStore(tmp / "full.db", emb)
    plain = MemoryStore(tmp / "plain.db", emb)
    with inv.stable_ids(full):
        household.build_household(full)
    with inv.stable_ids(plain):
        household.build_household(plain, include_private=False)
    return full, plain


def _household_check(tmp: Path, emb, questions: list[str]) -> None:
    full, plain = _household_pair(tmp, emb)
    try:
        kw = dict(
            queries=questions,
            subjects=sorted({r.subject for r in household.ALL_ROWS if r.subject})[:3],
            entities=[e[0] for e in household.ENTITIES],
        )
        inv.assert_invariant(full, plain, viewer=household.RESTRICTED_BOT, client_id="restricted", **kw)
        inv.assert_invariant(full, plain, viewer=household.RESTRICTED_BOT, client_id="fleet",
                             tools=FLEET_PATHS, **kw)
    finally:
        full.close()
        plain.close()


def test_household_invariance_test_embedder(tmp_path: Path) -> None:
    questions = [q["question"] for q in ev.load_questions()]
    # The restricted lines, and every sixth other line (all of them under -m model).
    lines = ev.load_questions()
    picked = [q for i, q in enumerate(questions) if i % 6 == 0 or lines[i]["viewer"] == "restricted"]
    _household_check(tmp_path, _bow(), picked)


@pytest.mark.model
def test_household_invariance_real_model(tmp_path: Path) -> None:
    from recallkeeper_mcp.embeddings import EmbeddingService

    emb = EmbeddingService.create(allow_download=False)
    if not emb.enabled:
        pytest.fail("Embedding model unavailable: set FASTEMBED_CACHE_PATH")
    _household_check(tmp_path, emb, [q["question"] for q in ev.load_questions()])


# ------------------------------------------------------------------ random stores


def _random_check(tmp: Path, emb, seed: int, rows: int, viewers: list[tuple[str, frozenset[str] | None]],
                  *, light: bool = False) -> list[str]:
    """`light`: two of the queries (one may be a partial word), and the subject and entity
    filters on every fourth store only (keeps the default run short)."""
    spec = inv.random_store_spec(seed, rows)
    if light:
        spec["queries"] = [spec["queries"][seed % 3], spec["queries"][3]]
        if seed % 4:
            spec["subjects"], spec["entities"] = [], []
    full = inv.fresh_store(tmp / f"full{seed}.db", emb)
    plain = inv.fresh_store(tmp / f"plain{seed}.db", emb)
    failures = []
    try:
        inv.build_spec(full, spec, include_private=True)
        inv.build_spec(plain, spec, include_private=False)
        for client_id, tools in viewers:
            viewer = inv.RESTRICTED_BOT
            kw = dict(queries=spec["queries"], subjects=spec["subjects"], entities=spec["entities"],
                      memory_ids=inv.visible_ids(plain, viewer, client_id), tools=tools)
            a = inv.snapshot(full, viewer=viewer, client_id=client_id, **kw)
            b = inv.snapshot(plain, viewer=viewer, client_id=client_id, **kw)
            diff = inv.differences(a, b)
            if diff:
                failures.append(f"seed {seed} {client_id}: {diff[:4]}")
    finally:
        full.close()
        plain.close()
    return failures


def test_random_stores_invariance(tmp_path: Path) -> None:
    """200 tiny random stores (4 to 10 rows), recall and ask, one viewer per store (alternating)."""
    emb = _bow()
    tools = frozenset({"recall", "ask"})
    failures: list[str] = []
    for seed in range(200):
        client = "restricted" if seed % 2 == 0 else "fleet"
        failures += _random_check(tmp_path, emb, seed, 4 + seed % 7, [(client, tools)], light=True)
    assert not failures, failures[:10]


@pytest.mark.slow
def test_random_stores_invariance_every_path(tmp_path: Path) -> None:
    emb = _bow()
    failures: list[str] = []
    for seed in range(1000, 1200):
        failures += _random_check(tmp_path, emb, seed, 25, [("restricted", None), ("fleet", FLEET_PATHS)])
    assert not failures, failures[:10]


@pytest.mark.model
def test_random_stores_invariance_real_model(tmp_path: Path) -> None:
    from recallkeeper_mcp.embeddings import EmbeddingService

    emb = EmbeddingService.create(allow_download=False)
    if not emb.enabled:
        pytest.fail("Embedding model unavailable: set FASTEMBED_CACHE_PATH")
    failures: list[str] = []
    for seed in range(2000, 2040):
        failures += _random_check(tmp_path, emb, seed, 15,
                                  [("restricted", None), ("fleet", frozenset({"recall", "ask"}))])
    assert not failures, failures[:10]


# ------------------------------------------------------------------ the keyword score


def _owner_and_scoped(store: MemoryStore, query: str) -> tuple[list[str], list[str]]:
    """recall's keyword ranking two ways over every row: SQLite's bm25() and the scoped score
    with a visibility clause that every row passes."""
    phrases = store._fts_phrases(query)
    with store._write_lock:
        sql = [r[0] for r in store._conn.execute(
            "SELECT m.id FROM memories_fts JOIN memories m ON m.rowid = memories_fts.rowid "
            "WHERE memories_fts MATCH ? ORDER BY bm25(memories_fts), m.rowid", (store._fts_query(query),))]
        mine = store._keyword_ranked(phrases, "1 = 1", [], " AND (1 = 1)", [], 10_000)
    return sql, mine


def _scores(store: MemoryStore, query: str) -> dict[str, float]:
    with store._write_lock:
        return {r[0]: r[1] for r in store._conn.execute(
            "SELECT m.id, bm25(memories_fts) FROM memories_fts JOIN memories m "
            "ON m.rowid = memories_fts.rowid WHERE memories_fts MATCH ?", (store._fts_query(query),))}


def test_scoped_score_is_sqlite_bm25_when_every_row_is_visible(tmp_path: Path) -> None:
    """Over random stores where the viewer sees every row, the scoped ranking is SQLite's
    bm25 order; rows whose bm25 values are within 1e-12 may swap (SQLite's order of exact ties
    is not defined, and its C code may round the last bit differently)."""
    emb = _bow()
    checked = 0
    for seed in range(12):
        spec = inv.random_store_spec(seed + 300, 40)
        for s in spec["rows"]:
            s["private"] = False
        store = inv.fresh_store(tmp_path / f"s{seed}.db", emb)
        try:
            inv.build_spec(store, spec, include_private=True)
            for q in [*spec["queries"], "the a of", "the the bill"]:
                sql, mine = _owner_and_scoped(store, q)
                assert sorted(sql) == sorted(mine)
                score = _scores(store, q)
                for a, b in zip(sql, mine):
                    assert a == b or math.isclose(score[a], score[b], rel_tol=0, abs_tol=1e-12), (seed, q)
                checked += 1
        finally:
            store.close()
    assert checked >= 12 * 4


def test_term_counts_from_bm25_match_highlight(tmp_path: Path) -> None:
    """The count recovered from bm25 equals the highlight() count, also for a word in more
    than half the rows (its idf is floored at 1e-6) and for a word repeated in a row."""
    store = inv.fresh_store(tmp_path / "c.db", _bow())
    try:
        texts = [f"the bill the bill the {'tessa ' * (i % 4)}row{i}" for i in range(30)]
        texts += [f"other words only row{i}x" for i in range(5)]
        texts += [" ".join(["long"] * 200) + " tessa"]  # a row over 127 tokens
        for t in texts:
            store.remember(t, "fact", "juno")
        with store._write_lock:
            for phrase in ("the", "bill", "tessa", "words", "long"):
                rowids, counts = store._phrase_tf({}, phrase)
                assert rowids.size and counts.min() >= 1
                assert dict(zip(rowids.tolist(), counts.astype(int).tolist())) == \
                    store._phrase_counts(phrase, rowids.tolist()), phrase
    finally:
        store.close()


def test_highlight_fallback_gives_the_same_ranking(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = inv.fresh_store(tmp_path / "f.db", _bow())
    try:
        spec = inv.random_store_spec(77, 30)
        inv.build_spec(store, spec, include_private=True)
        vis, params = store._visible_clause(inv.RESTRICTED_BOT, "restricted")
        active = "m.forgotten_at IS NULL AND m.superseded_by IS NULL" + vis
        queries = [*spec["queries"], "the a of"]
        with store._write_lock:
            want = {q: store._keyword_ranked(store._fts_phrases(q), active, params, vis, params, 50)
                    for q in queries}
        monkeypatch.setattr(MemoryStore, "_fts_index_totals", lambda self, cache: None)
        with store._write_lock:
            store._stats_cache().clear()
            store._fts_cache().clear()
            got = {q: store._keyword_ranked(store._fts_phrases(q), active, params, vis, params, 50)
                   for q in queries}
        assert got == want and any(want.values())
    finally:
        store.close()


def test_restricted_keyword_ranking_ignores_hidden_rows(tmp_path: Path) -> None:
    """The R3 fixture case in small: hidden rows full of the query word lower its idf in
    SQLite's bm25 and reorder the visible rows; the scoped score does not see them."""
    emb = _bow()
    stores = {}
    for name, hidden in (("full", True), ("plain", False)):
        st = inv.fresh_store(tmp_path / f"{name}.db", emb)
        with inv.stable_ids(st):
            st.remember("dentist appointment friday", "fact", "quartermaster", created_at="2026-01-01T12:00:00+00:00")
            st.remember("main street office main street parking", "fact", "quartermaster",
                        created_at="2026-01-02T12:00:00+00:00")
            if hidden:
                for i in range(12):
                    st.remember(f"dentist dentist note {i}", "fact", "juno", sensitivity="medical",
                                created_at=f"2026-02-{i + 1:02d}T12:00:00+00:00")
        stores[name] = st
    try:
        out = {n: [(r["content"], r["score"]) for r in st.recall("dentist main street", viewer=inv.RESTRICTED_BOT,
                                                                 client_id="restricted")]
               for n, st in stores.items()}
        assert out["full"] == out["plain"] and out["full"]
    finally:
        for st in stores.values():
            st.close()


def test_stable_top_is_a_stable_sort_prefix() -> None:
    rng = np.random.default_rng(5)
    for _ in range(300):
        v = rng.integers(0, 4, size=int(rng.integers(1, 40))).astype(np.float32)
        k = int(rng.integers(1, 45))
        assert stable_top(v, k).tolist() == np.argsort(-v, kind="stable")[:k].tolist()


def test_stats_db_size_only_for_the_fleet_token(tmp_path: Path) -> None:
    store = inv.fresh_store(tmp_path / "d.db", _bow())
    try:
        store.remember("one fact", "fact", "juno")
        assert isinstance(store.stats()["db_size_bytes"], int)
        assert store.stats(viewer=inv.RESTRICTED_BOT, client_id="restricted")["db_size_bytes"] is None
    finally:
        store.close()


def test_fts_varints_reads_multibyte_values() -> None:
    assert _fts_varints(bytes([0x05, 0x81, 0x00, 0x7F])) == [5, 128, 127]
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE VIRTUAL TABLE t USING fts5(a, b)")
    conn.execute("INSERT INTO t VALUES (?, 'x y')", (" ".join(["w"] * 300),))
    sz = conn.execute("SELECT sz FROM t_docsize").fetchone()[0]
    assert _fts_varints(sz) == [300, 2]


def test_keyword_cache_follows_memory_writes_only(tmp_path: Path) -> None:
    """The restricted keyword caches are emptied by every write to memories (a new row, a
    forget, a sensitivity change) and kept by writes elsewhere (a vector rewrite)."""
    store = inv.fresh_store(tmp_path / "k.db", _bow())
    who = dict(viewer=inv.RESTRICTED_BOT, client_id="restricted")

    def found() -> list[str]:
        return [r["content"] for r in store.recall("lantern", **who) if r["matched_by"] in ("keyword", "both")]

    try:
        store.remember("the lantern is in the shed", "fact", "juno")
        assert found() == ["the lantern is in the shed"]
        new = store.remember("a second lantern hangs in the garage", "fact", "quartermaster")
        assert sorted(found()) == ["a second lantern hangs in the garage", "the lantern is in the shed"]
        store.forget(new, "test", "juno")
        assert found() == ["the lantern is in the shed"]
        first = store._conn.execute("SELECT id FROM memories WHERE content LIKE 'the lantern%'").fetchone()[0]
        store.set_sensitivity(first, "medical", "robin")
        assert found() == []
        with store._write_lock:
            before = store._fts_cache()
        store._conn.execute("UPDATE memory_embeddings SET vector = vector")
        store._conn.commit()
        with store._write_lock:
            assert store._fts_cache() is before
    finally:
        store.close()


# ------------------------------------------------------------------ R3-b: summaries and hidden originals


def test_household_with_folded_series_invariance(tmp_path: Path) -> None:
    """The household fixture plus a long bill series, with a private member and a review flag that
    names a private row, then the nightly upkeep on both stores: the restricted views match, and
    the hidden originals (recall include_hidden), the summary and its receipt are the same."""
    import json
    from datetime import date

    from recallkeeper_mcp.upkeep import run_upkeep

    emb = _bow()
    full, plain = _household_pair(tmp_path, emb)
    try:
        for store, private in ((full, True), (plain, False)):
            with inv.stable_ids(store):
                store.add_entity("Harbor Water", "org", [], "")
                ids = [
                    store.remember(f"The Harbor Water bill this month came to ${80 + i}", "fact", "juno",
                                   created_at=f"2026-{m:02d}-03T12:00:00+00:00")
                    for i, m in enumerate(range(1, 8))
                ]
                store.remember("The Harbor Water bill this month came to $99", "fact", "juno",
                               created_at="2026-11-10T12:00:00+00:00")
                if private:
                    med = store.remember("The Harbor Water bill for the clinic came to $70", "fact", "juno",
                                         sensitivity="medical", created_at="2026-03-05T12:00:00+00:00")
                    store._conn.execute(
                        "INSERT INTO pending_review (fingerprint, flag_type, severity, memory_ids, summary, "
                        "status, created_at, last_seen_at) VALUES ('r3b', 'conflict', 'medium', ?, 's', "
                        "'pending', 'x', 'x')", (json.dumps([ids[1], med]),),
                    )
                    store._conn.commit()
                out = run_upkeep(store, date(2026, 11, 18), "2026-11-18T02:30:00+00:00")
            assert out["summaries"]["built"] == 1, out
        kw = dict(queries=["Harbor Water bill", "how much was the water bill", "clinic bill"],
                  entities=["Harbor Water"])
        inv.assert_invariant(full, plain, viewer=household.RESTRICTED_BOT, client_id="restricted", **kw)
        inv.assert_invariant(full, plain, viewer=household.RESTRICTED_BOT, client_id="fleet",
                             tools=FLEET_PATHS, **kw)
    finally:
        full.close()
        plain.close()
