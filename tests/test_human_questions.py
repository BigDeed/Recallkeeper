"""The human-style question test (R3 fixture): tests/fixtures/household.py and
tests/fixtures/human_questions.jsonl, scored by scripts/eval_human.py.

The goal is confident-wrong == 0 and hidden-row differential == 0. The data is not tuned to
hide a failure. Since R3-d2 item 1 the goal is met with both embedders (the last line, a
hold-out line, was fixed by the subject rule of review R4), so the goal tests are plain tests.
The exact lists of known failures stay (empty), so a new failure names itself.
The hidden-row differential has been 0 since R3-exact (recall's keyword score counts only the
rows the caller may see), so its goal is a plain test.

The hit floor is today's count, rounded down. Raise it when ask gets better.

Hold-out lines ("holdout": true in the jsonl) are checked by counts only, so this file never
names them. Do not tune code on them.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from datetime import datetime
from pathlib import Path

import pytest

from recallkeeper_mcp.config import OWNER_ENTITY
from recallkeeper_mcp.store import MemoryStore

from .fixtures import household
from .test_audit import BowEmbeddings

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "eval_human.py"

# After R3-d2 (feat/redesign-r3d2), test embedder: dev hits 2/39, hold-out hits 0/12, no
# confident-wrong line. After R3-c it was the same with one hold-out line confident wrong.
# Baseline r3-int 5f4e234 was dev 1/39 with {"B43"} confident wrong, hold-out 0/12 with 1.
HIT_FLOOR_TEST_DEV = 2
KNOWN_CONFIDENT_WRONG_TEST_DEV: set[str] = set()
KNOWN_CONFIDENT_WRONG_TEST_HOLDOUT = 0  # a count: the hold-out ids are not named here

# Same with the real model (bge-small-en-v1.5). Rates are printed, not asserted.
# After R3-d2: dev hits 10/39, hold-out hits 1/12, no confident-wrong line (R3-c: 11/39 and
# 2/12 with one hold-out line confident wrong; R3-d2 removed raises that made two dev hits and
# one hold-out hit). Baseline 5f4e234: dev 7/39 with
# {"B43", "C17", "C20", "C22"} confident wrong, hold-out 2/12 with 2.
KNOWN_CONFIDENT_WRONG_MODEL_DEV: set[str] = set()
KNOWN_CONFIDENT_WRONG_MODEL_HOLDOUT = 0

# The hidden-row differential must be 0 on every line (R3-exact). It is a plain test.


def _eval_module():
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    spec = importlib.util.spec_from_file_location("eval_human", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


ev = _eval_module()


@pytest.fixture(scope="module")
def test_summary(tmp_path_factory) -> dict:
    return ev.evaluate("test", work_dir=tmp_path_factory.mktemp("human"))


def _summary_line(s: dict) -> str:
    def part(name: str, p: dict) -> str:
        return (f"{name} hit {p['hit']}/{p['scored']}, honest miss {p['honest']}/{p['uncertain']}, "
                f"confident wrong {p['confident_wrong']}, hidden diff {p['hidden_row_differential']}")
    return (f"\nhuman questions ({s['embeddings']}): {part('DEV', s['dev'])}; "
            f"{part('HOLD-OUT', s['holdout'])}; ask p50 {s['ask_ms']['p50']} ms, p95 {s['ask_ms']['p95']} ms")


# ------------------------------------------------------------------ scoring rules


def test_matching_is_whole_word_and_case_sensitive_for_names() -> None:
    assert ev.found("Ace", "Ace Plumbing came out")
    assert not ev.found("Ace", "the place was replaced")
    assert not ev.found("Bree", "a nice breeze")
    assert not ev.found("at the Y", "played at the yard")
    assert ev.found("at the Y", "swim lessons at the Y.")
    assert not ev.found("Dec 2", "on Dec 20")
    assert ev.found("$75", "now $75 a month") and not ev.found("$7", "now $75 a month")
    assert ev.found("late fee", "A Late Fee was added")  # lowercase needle: any case


def test_any_of_alternatives() -> None:
    q = {"id": "X", "group": "D", "question": "q", "viewer": "owner",
         "expect": {"accept": [{"contains": ["under $25"], "source": "a bot's note"},
                               {"contains": ["without my OK"], "source": "Robin's own words"}],
                    "min_confidence": "fairly sure"}}

    def out(text: str, source: str, conf: str = "sure") -> dict:
        return {"current": {"text": text}, "confidence": conf, "source": source, "disputed": False,
                "related": [], "earlier_total": 0}

    assert ev.score(q, out("No bot pays without my OK first", "Robin's own words"))["hit"]
    assert ev.score(q, out("Reorder under $25 freely", "a bot's note"))["hit"]
    miss = ev.score(q, out("Reorder under $25 freely", "Robin's own words"))
    assert not miss["hit"] and not miss["confident_wrong"]
    assert ev.score(q, out("Something else", "a bot's note"))["confident_wrong"]


# ------------------------------------------------------------------ fixture and lines


def test_fixture_builds(tmp_path: Path) -> None:
    emb = BowEmbeddings(model_name="bow", enabled=True, _model=None)
    store = MemoryStore(tmp_path / "h.db", emb)
    try:
        info = household.build_household(store)
        conn = store._conn
        n = len(household.ALL_ROWS)
        assert len(info["ids"]) == n and 300 <= n <= 340
        assert len(household.FILLER) >= 120
        assert conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0] == n
        linked = dict(conn.execute("SELECT entity_id, COUNT(*) FROM memory_entities GROUP BY entity_id").fetchall())
        assert linked.get(OWNER_ENTITY, 0) >= 1
        for name, *_ in household.ENTITIES:
            row = conn.execute("SELECT id FROM entities WHERE name = ?", (name,)).fetchone()
            assert row is not None and linked.get(row[0], 0) >= 1, name
        sens = dict(conn.execute("SELECT sensitivity, COUNT(*) FROM memories GROUP BY sensitivity").fetchall())
        assert sens.get("medical", 0) >= 1 and sens.get("id", 0) >= 1
        rules = conn.execute(
            "SELECT COUNT(*) FROM memories WHERE kind IN ('rule', 'decision') AND note = 0 "
            "AND provenance = 'owner_words'"
        ).fetchone()[0]
        assert rules >= 4
        # The bot's "rule" is stored as a note, as the provenance rule says.
        bot_rule = conn.execute("SELECT note FROM memories WHERE id = ?", (info["ids"]["d23-bot"],)).fetchone()[0]
        assert bot_rule == 1
        # The fixture inserts only the disputes the audit cannot raise (dates and names); the
        # valve quote dispute comes from the audit itself.
        assert sorted(info["flags_added"]) == ["e30-a+e30-b", "e31-a+e31-b"]
        audit_pairs = [
            set(json.loads(ids)) for (ids,) in conn.execute(
                "SELECT memory_ids FROM pending_review WHERE flag_type = 'conflict' AND status = 'pending' "
                "AND severity != 'info' AND summary != 'fixture'"
            )
        ]
        assert {info["ids"]["n49-a"], info["ids"]["n49-b"]} in audit_pairs
        # No two rows share a write time, and no row is written after TODAY.
        times = [r[0] for r in conn.execute("SELECT created_at FROM memories")]
        assert len(set(times)) == len(times)
        assert max(datetime.fromisoformat(t).date() for t in times) < household.TODAY
    finally:
        store.close()


def test_near_miss_share_and_aliases() -> None:
    near = len(household.ROWS)
    assert near / len(household.ALL_ROWS) >= 0.4
    maple = next(e for e in household.ENTITIES if e[0].startswith("Maple"))
    assert "Mabel" not in maple[2]  # the disputed name is not an alias of the dog


def test_private_rows_are_left_out_of_the_plain_store(tmp_path: Path) -> None:
    emb = BowEmbeddings(model_name="bow", enabled=True, _model=None)
    store = MemoryStore(tmp_path / "p.db", emb)
    try:
        info = household.build_household(store, include_private=False)
        assert sorted(info["skipped"]) == sorted(household.private_keys())
        assert {"f34", "f35", "f36"} <= set(info["skipped"])
        left = store._conn.execute(
            "SELECT COUNT(*) FROM memories WHERE sensitivity != 'normal' AND source_bot != ?",
            (household.RESTRICTED_BOT,),
        ).fetchone()[0]
        assert left == 0
    finally:
        store.close()


def test_every_question_line_is_valid() -> None:
    questions = ev.load_questions()
    assert len(questions) == 53
    assert {q["group"] for q in questions} == set(ev.GROUPS)
    texts = [r.text for r in household.ALL_ROWS]
    for q in questions:
        e = q["expect"]
        strings = [s for alt in ev.acceptable(e) for s in alt["contains"]] + e.get("forbidden", [])
        for s in strings:
            assert any(ev.found(s, t) for t in texts), (q["id"], "expect string is in no fixture row")
    restricted = {q["id"] for q in questions if q["viewer"] == "restricted"}
    assert restricted == {"F34", "F36", "F48"}
    hold = [q for q in questions if q.get("holdout")]
    assert len(hold) == 12
    assert {q["group"] for q in hold} == set(ev.GROUPS)  # every group has hold-out lines
    assert not any(q.get("needs") for q in hold)
    assert [q["id"] for q in questions if q.get("needs")] == ["F36-owner", "G40"]


# ------------------------------------------------------------------ test embedder


def test_hit_rate_floor(test_summary: dict) -> None:
    print(_summary_line(test_summary))
    assert test_summary["dev"]["scored"] + test_summary["holdout"]["scored"] == 51
    assert test_summary["dev"]["hit"] >= HIT_FLOOR_TEST_DEV


def test_known_confident_wrong(test_summary: dict) -> None:
    assert set(test_summary["dev"]["confident_wrong_ids"]) == KNOWN_CONFIDENT_WRONG_TEST_DEV
    assert test_summary["holdout"]["confident_wrong"] == KNOWN_CONFIDENT_WRONG_TEST_HOLDOUT


def test_goal_no_confident_wrong(test_summary: dict) -> None:
    assert test_summary["confident_wrong"] == 0  # both sets


def test_goal_no_hidden_diff(test_summary: dict) -> None:
    assert test_summary["dev"]["hidden_row_differential"] == 0
    assert test_summary["holdout"]["hidden_row_differential"] == 0


def test_script_prints_no_text_and_no_holdout_ids(capsys) -> None:
    ev.main(["--embeddings", "test"])
    out = capsys.readouterr().out
    questions = ev.load_questions()
    for q in questions:
        assert q["question"] not in out
    for r in household.ALL_ROWS:
        assert r.text not in out
    words = set(out.replace("[", " ").replace("]", " ").replace(",", " ").replace("'", " ").split())
    for q in questions:
        if q.get("holdout"):
            assert q["id"] not in words
    assert "DEV" in out and "HOLD-OUT" in out and "one-call hit rate" in out and "ask ms" in out


# ------------------------------------------------------------------ real model


@pytest.fixture(scope="module")
def model_summary(tmp_path_factory) -> dict:
    from recallkeeper_mcp.embeddings import EmbeddingService

    if not EmbeddingService.create(allow_download=False).enabled:
        pytest.fail("Embedding model unavailable: set FASTEMBED_CACHE_PATH")
    return ev.evaluate("model", work_dir=tmp_path_factory.mktemp("human-model"))


@pytest.mark.model
def test_model_known_failures(model_summary: dict) -> None:
    """Hit and honest-miss rates are printed, not asserted."""
    print(_summary_line(model_summary))
    assert set(model_summary["dev"]["confident_wrong_ids"]) == KNOWN_CONFIDENT_WRONG_MODEL_DEV
    assert model_summary["holdout"]["confident_wrong"] == KNOWN_CONFIDENT_WRONG_MODEL_HOLDOUT


@pytest.mark.model
def test_model_goal_no_confident_wrong(model_summary: dict) -> None:
    assert model_summary["confident_wrong"] == 0  # both sets


@pytest.mark.model
def test_model_goal_no_hidden_diff(model_summary: dict) -> None:
    assert model_summary["dev"]["hidden_row_differential"] == 0
    assert model_summary["holdout"]["hidden_row_differential"] == 0
