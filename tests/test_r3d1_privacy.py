"""R3-d1 privacy fixes (hard rule 1): a restricted client gets exactly what it would get if the
rows it may not see did not exist, on the R3 write paths too.

  1. rejected values: a tombstone counts only when the writer may see the rejected row
  2. a summary never keeps the text of an original that was later made private
  3. receipts and rejections carry an opaque random key, never the shared counter
  4. undo refuses a receipt the caller may not see, exactly like an unknown receipt

The cases come from the independent review of the R3 release candidate (lens 2 and lens 6).
"""

from __future__ import annotations

import dataclasses
import json
import re
from datetime import date

import pytest

from recallkeeper_mcp.client_policy import FLEET_DEFAULT, install_policies
from recallkeeper_mcp.embeddings import EmbeddingService
from recallkeeper_mcp.rejections import RejectedValueError
from recallkeeper_mcp.store import MemoryStore
from recallkeeper_mcp.summaries import run_summaries

from .invariance import stable_ids
from .test_audit import BowEmbeddings

TODAY = date(2026, 11, 18)
NOW = "2026-11-18T02:30:00+00:00"
R = "claude-code"
HELPER = dataclasses.replace(
    FLEET_DEFAULT, client_id="helper", allowed_bots=frozenset({R, "juno"}), owner_words=False,
    sensitivity_read=frozenset(),
)
# owner_words and write, but it may not read medical or id rows: owner-level, yet it cannot
# list a receipt about a medical row.
OWNERISH = dataclasses.replace(
    FLEET_DEFAULT, client_id="ownerish", allowed_bots=frozenset({R}), owner_words=True,
    sensitivity_read=frozenset(),
)
PRIVATE = "Robin's blood pressure pill dose is 20mg"


@pytest.fixture(autouse=True)
def _policies() -> None:
    install_policies({"fleet": FLEET_DEFAULT, "helper": HELPER, "ownerish": OWNERISH})


def _bow() -> BowEmbeddings:
    return BowEmbeddings(model_name="bow", enabled=True, _model=None)


def _store(tmp_path, name: str, emb=None) -> MemoryStore:
    s = MemoryStore(tmp_path / f"{name}.db", emb or _bow(), allow_create=True)
    s.add_entity("Harbor Water", "org", [], "")
    return s


def _outcome(fn, *a, **kw) -> str:
    try:
        out = fn(*a, **kw)
    except RejectedValueError as exc:
        return f"refused: {exc}"
    except ValueError as exc:
        return f"error: {exc}"
    if isinstance(out, dict) and "results" in out:
        return json.dumps([r.get("outcome") for r in out["results"]])
    return "stored"


# ------------------------------------------------------------------ 1. rejected values


def test_receipt_and_rejection_ids_have_no_gaps_for_hidden_receipts(tmp_path) -> None:
    """Review L2-3: the ids were a shared counter, so a hidden receipt left a gap."""
    full, plain = _store(tmp_path, "full"), _store(tmp_path, "plain")
    with stable_ids(full):
        mid = full.remember(PRIVATE, "fact", "juno", sensitivity="medical")
        full.forget(mid, "wrong", "juno", rejected=True)
    for st in (full, plain):
        with stable_ids(st):
            m2 = st.remember("The porch light code word is blue", "fact", "juno")
            st.forget(m2, "wrong", "juno", rejected=True)
    a = full.receipts(viewer=R, client_id="helper")
    b = plain.receipts(viewer=R, client_id="helper")
    for out in (a, b):  # the write time is the wall clock of each build
        for r in out["receipts"]:
            r["when"] = "<volatile>"
    assert a == b


def test_keys_are_random_hex_and_never_the_row_id(store: MemoryStore) -> None:
    a = store.remember("The porch light code word is blue", "fact", "juno")
    store.forget(a, "wrong", "juno", rejected=True)
    b = store.remember("The hose code word is green", "fact", "juno")
    store.forget(b, "wrong", "juno", rejected=True)
    refs = [r["ref"] for r in store.receipts()["receipts"]]
    for ref in refs:
        for k in ("receipt_id", "rejection_id"):
            assert isinstance(ref[k], str) and re.fullmatch(r"[0-9a-f]{16}", ref[k]), ref
    assert len({r["receipt_id"] for r in refs}) == 2 and len({r["rejection_id"] for r in refs}) == 2
    rows = store._conn.execute("SELECT id, key FROM auto_changes").fetchall()
    assert {str(r["id"]) for r in rows}.isdisjoint({r["receipt_id"] for r in refs})
    # undo by key works; an id number is an unknown receipt.
    with pytest.raises(ValueError, match="No such receipt"):
        store.undo(1)
    assert store.undo(refs[0]["receipt_id"])["undone"] is True


@pytest.mark.parametrize("client_id", ["helper", "fleet"])
def test_rejected_private_value_is_not_an_oracle(tmp_path, client_id) -> None:
    """Review L2-1: same text as a rejected private row."""
    full, plain = _store(tmp_path, "full"), _store(tmp_path, "plain")
    mid = full.remember(PRIVATE, "fact", "juno", sensitivity="medical")
    assert full.forget(mid, "Robin said this is wrong", "juno", rejected=True) == {"rejected": True}
    a = _outcome(full.remember, PRIVATE, "fact", R, client_id=client_id)
    b = _outcome(plain.remember, PRIVATE, "fact", R, client_id=client_id)
    assert a == b == "stored", (a, b)


def test_rejected_private_value_in_other_words_is_not_an_oracle(tmp_path) -> None:
    """Review L2-1 and lens 6 F1: the same labelled value in other words, and a value probe."""
    full, plain = _store(tmp_path, "full"), _store(tmp_path, "plain")
    mid = full.remember("Remy pediatrician copay is $40", "fact", "juno", sensitivity="medical")
    full.forget(mid, "wrong", "juno", rejected=True)
    for probe in ("Remy pediatrician copay: $40", "Remy pediatrician copay: $45",
                  "Remy pediatrician copay is $40"):
        assert _outcome(full.remember, probe, "fact", R, client_id="helper") == \
            _outcome(plain.remember, probe, "fact", R, client_id="helper"), probe


def _write_paths(tmp_path, emb, name: str, *, with_private: bool) -> dict[str, str]:
    """Every write path a restricted writer has, on a store with (or without) a rejected
    private row, as outcomes."""
    s = _store(tmp_path, name, emb)
    try:
        with stable_ids(s):
            base = s.remember("Remy pediatrician copay is $35", "fact", R, client_id="helper")
            if with_private:
                mid = s.remember("Remy pediatrician copay is $40", "fact", "juno", sensitivity="medical")
                s.forget(mid, "Robin said this is wrong", "juno", rejected=True)
        out: dict[str, str] = {}
        text = "Remy pediatrician copay is $40"
        other = "Remy pediatrician copay: $40"
        out["ingest-dry"] = _outcome(
            s.ingest, [{"content": other, "source_ref": "j:1", "source_bot": R}], dry_run=True,
            client_id="helper",
        )
        out["ingest"] = _outcome(
            s.ingest, [{"content": other, "source_ref": "j:2", "source_bot": R}], client_id="helper",
        )
        out["supersede"] = _outcome(s.supersede, base, text, R, client_id="helper")
        out["remember"] = _outcome(s.remember, text + " again", "fact", R, client_id="helper")
        out["remember-fleet"] = _outcome(s.remember, other + " this year", "fact", R)
        return out
    finally:
        s.close()


@pytest.mark.parametrize("emb", ["bow", "disabled"])
def test_every_write_path_ignores_a_rejected_private_row(tmp_path, emb) -> None:
    make = {"bow": _bow, "disabled": lambda: EmbeddingService(model_name="x", enabled=False)}[emb]
    full = _write_paths(tmp_path, make(), "full", with_private=True)
    plain = _write_paths(tmp_path, make(), "plain", with_private=False)
    assert full == plain
    assert "refused" not in json.dumps(full)


@pytest.mark.model
def test_every_write_path_ignores_a_rejected_private_row_real_model(tmp_path) -> None:
    emb = EmbeddingService.create(allow_download=False)
    if not emb.enabled:
        pytest.fail("Embedding model unavailable: set FASTEMBED_CACHE_PATH")
    full = _write_paths(tmp_path, emb, "full", with_private=True)
    plain = _write_paths(tmp_path, emb, "plain", with_private=False)
    assert full == plain


def test_a_writer_that_may_see_the_rejected_row_is_still_refused(tmp_path) -> None:
    s = _store(tmp_path, "s")
    mid = s.remember(PRIVATE, "fact", "juno", sensitivity="medical")
    s.forget(mid, "wrong", "juno", rejected=True)
    with pytest.raises(RejectedValueError):
        s.remember(PRIVATE, "fact", "juno")  # juno may read medical rows
    with pytest.raises(RejectedValueError):
        s.remember(PRIVATE, "fact", "quartermaster")


def test_a_purged_rejected_row_counts_only_for_privileged_fleet_writers(tmp_path) -> None:
    s = _store(tmp_path, "s")
    mid = s.remember(PRIVATE, "fact", "juno", sensitivity="medical")
    s.forget(mid, "wrong", "juno", rejected=True)
    assert s.hard_purge(mid)
    assert _outcome(s.remember, PRIVATE, "fact", R, client_id="helper") == "stored"
    with pytest.raises(RejectedValueError):
        s.remember(PRIVATE, "fact", "juno")


@pytest.mark.parametrize("client_id,viewer", [("ownerish", R), ("fleet", "pike"), ("fleet", None)])
def test_undo_of_a_receipt_the_caller_cannot_see(tmp_path, client_id, viewer) -> None:
    """Review L2-4: an owner-level token that may not see the receipt gets "No such receipt",
    exactly as on a store without it, and the rejection stays."""
    full, plain = _store(tmp_path, "full"), _store(tmp_path, "plain")
    mid = full.remember(PRIVATE, "fact", "juno", sensitivity="medical")
    full.forget(mid, "wrong", "juno", rejected=True)
    assert full.receipts(viewer=viewer, client_id=client_id)["total"] == 0
    key = full.receipts(viewer="robin")["receipts"][0]["ref"]["receipt_id"]

    def run(st):
        try:
            return st.undo(key, client_id=client_id, viewer=viewer)
        except ValueError as exc:
            return {"error": str(exc)}

    assert run(full) == run(plain) == {"error": "No such receipt."}
    assert full._conn.execute("SELECT removed_at FROM rejected_values").fetchone()[0] is None
    # The owner's own viewer may undo it.
    assert full.undo(key, viewer="robin")["undone"] is True


def test_undo_tool_passes_the_viewer(tmp_path, tmp_data) -> None:
    import asyncio

    from recallkeeper_mcp.config import Settings
    from recallkeeper_mcp.policy_enforcement import policy_test_override
    from recallkeeper_mcp.server import create_mcp_server

    s = _store(tmp_path, "tool")
    mid = s.remember(PRIVATE, "fact", "juno", sensitivity="medical")
    s.forget(mid, "wrong", "juno", rejected=True)
    key = s.receipts(viewer="robin")["receipts"][0]["ref"]["receipt_id"]
    settings = Settings(
        data_dir=tmp_data, token_file=tmp_data / "token", host="127.0.0.1", port=47993,
        max_content_bytes=4096, rate_limit_per_minute=1000,
    )
    mcp = create_mcp_server(settings, s)
    install_policies({"fleet": FLEET_DEFAULT, "helper": HELPER, "ownerish": OWNERISH})

    async def call(policy, args):
        with policy_test_override(policy):
            res = await mcp.call_tool("undo", args)
        return res[1] if isinstance(res, tuple) else res

    with pytest.raises(Exception, match="No such receipt"):
        asyncio.run(call(OWNERISH, {"receipt_id": key}))
    with pytest.raises(Exception, match="No such receipt"):
        asyncio.run(call(FLEET_DEFAULT, {"receipt_id": key, "as_bot": "pike"}))
    out = asyncio.run(call(FLEET_DEFAULT, {"receipt_id": key, "as_bot": "robin"}))
    assert out["undone"] is True
    s.close()


def _series(store: MemoryStore) -> list[str]:
    ids = []
    with stable_ids(store):
        for i, m in enumerate(["01", "02", "03", "04", "05", "06", "07"]):
            ids.append(store.remember(f"The Harbor Water bill this month came to ${80 + i}", "fact", "juno",
                                      created_at=f"2026-{m}-03T12:00:00+00:00"))
        ids.append(store.remember("The Harbor Water bill this month came to $99", "fact", "juno",
                                  created_at="2026-11-10T12:00:00+00:00"))
    return ids


def _summary_ids(store: MemoryStore) -> set[str]:
    return {r[0] for r in store._conn.execute("SELECT DISTINCT hidden_by FROM memories WHERE hidden_by IS NOT NULL")}


def test_raising_an_original_unfolds_its_summary_at_once(tmp_path) -> None:
    """Review L2-2: fold, then the owner marks one original medical."""
    s = _store(tmp_path, "fold")
    ids = _series(s)
    assert run_summaries(s, TODAY, NOW)["built"] == 1
    (sid,) = _summary_ids(s)
    s.set_sensitivity(ids[0], "medical", "juno", "it is private")
    seen = s.recall("Harbor Water bill", limit=20, viewer=R, client_id="helper")
    assert ids[0] not in {r["id"] for r in seen}
    assert not [r for r in seen if "$80" in r["content"]], "a summary quotes a row the viewer may not see"
    row = s._conn.execute("SELECT forgotten_at, sensitivity FROM memories WHERE id = ?", (sid,)).fetchone()
    assert row["forgotten_at"] is not None
    # The retired summary takes the class of the private row, so history does not show its text.
    assert row["sensitivity"] == "medical"
    with pytest.raises(ValueError, match="not found"):
        s.history(sid, viewer=R, client_id="helper")
    assert s._conn.execute("SELECT COUNT(*) FROM memories WHERE hidden_by IS NOT NULL").fetchone()[0] == 0
    # One receipt says so; only viewers that may see the private row see it.
    assert s.receipts(kind="summary_unfolded", viewer="robin")["total"] == 1
    assert s.receipts(kind="summary_unfolded", viewer=R, client_id="helper")["total"] == 0
    # A later night may fold the rest again, without the private row.
    run_summaries(s, TODAY, "2026-11-19T02:30:00+00:00")
    seen = s.recall("Harbor Water bill", limit=20, viewer=R, client_id="helper")
    assert not [r for r in seen if "$80" in r["content"]]
    for sid2 in _summary_ids(s):
        folded = s._conn.execute("SELECT sensitivity FROM memories WHERE hidden_by = ?", (sid2,)).fetchall()
        assert all(r[0] == "normal" for r in folded)


def test_ask_originals_never_count_a_private_original(tmp_path) -> None:
    """Review L2-2: ask's originals count read every hidden_by row."""
    s = _store(tmp_path, "fold2")
    ids = _series(s)
    run_summaries(s, TODAY, NOW)
    s.set_sensitivity(ids[0], "medical", "juno", "private")
    for sid in _summary_ids(s):
        total = s._conn.execute("SELECT COUNT(*) FROM memories WHERE hidden_by = ?", (sid,)).fetchone()[0]
        normal = s._conn.execute(
            "SELECT COUNT(*) FROM memories WHERE hidden_by = ? AND sensitivity = 'normal'", (sid,)
        ).fetchone()[0]
        assert total == normal


def test_the_nightly_job_repairs_a_summary_that_holds_a_private_row(tmp_path) -> None:
    """A summary made bad by any other path (here a direct update) is taken apart at night."""
    s = _store(tmp_path, "fold3")
    ids = _series(s)
    run_summaries(s, TODAY, NOW)
    (sid,) = _summary_ids(s)
    s._conn.execute("UPDATE memories SET sensitivity = 'medical' WHERE id = ?", (ids[2],))
    s._conn.commit()
    out = run_summaries(s, TODAY, "2026-11-19T02:30:00+00:00")
    assert out["unfolded"] == 1
    assert s._conn.execute("SELECT forgotten_at FROM memories WHERE id = ?", (sid,)).fetchone()[0]
    seen = s.recall("Harbor Water bill", limit=20, viewer=R, client_id="helper")
    assert not [r for r in seen if "$82" in r["content"]]


def test_raising_a_summary_row_itself_unfolds_it(tmp_path) -> None:
    s = _store(tmp_path, "fold4")
    ids = _series(s)
    run_summaries(s, TODAY, NOW)
    (sid,) = _summary_ids(s)
    s.set_sensitivity(sid, "medical", "juno", "private")
    assert s._conn.execute("SELECT COUNT(*) FROM memories WHERE hidden_by IS NOT NULL").fetchone()[0] == 0
    assert ids[0] in {r["id"] for r in s.recall("Harbor Water bill", limit=20)}
