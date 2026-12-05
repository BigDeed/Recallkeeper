"""R3-d1 autonomy fixes: every automatic change has a receipt and an undo that sticks, and an
unanswered question takes the safe default (keep both values, say not sure, delete nothing).

  5. a conflict card never closes itself (closing it turned "not sure" into "sure")
  6. undo of an auto-close sticks: later nights do not close the same card again
  7. a rejection blocks only the same item: the same amount for another month, utility,
     person or item is stored
  8. summaries never strand originals: forgotten newest member, forgotten or superseded
     summary, a contiguous oldest run only, and never in brief's recent notes
  9. undo of a learned name works after a summary used it; learning stays off by default

The cases come from the independent review of the R3 release candidate (lens 5 scripts).
"""

from __future__ import annotations

import json
import re
from datetime import date, timedelta, timezone
from pathlib import Path

import pytest

from recallkeeper_mcp.embeddings import EmbeddingService
from recallkeeper_mcp.rejections import RejectedValueError
from recallkeeper_mcp.store import MemoryStore
from recallkeeper_mcp.summaries import run_summaries
from recallkeeper_mcp.upkeep import run_upkeep

from .test_audit import BowEmbeddings

TODAY = date(2026, 11, 18)
NOW = "2026-11-18T02:30:00+00:00"


def _bow_store(tmp_path: Path, name: str = "x") -> MemoryStore:
    return MemoryStore(tmp_path / f"{name}.db", BowEmbeddings(model_name="bow", enabled=True, _model=None),
                       allow_create=True)


def _night(n: int) -> tuple[date, str]:
    d = TODAY + timedelta(days=n)
    return d, f"{d.isoformat()}T02:30:00+00:00"


# ------------------------------------------------------------------ 5. conflicts stay open


def _latte(tmp_path: Path, name: str = "latte") -> tuple[MemoryStore, list[str], str]:
    """exp_summaries2.py: a 7-row latte price series, folded (6 hidden)."""
    s = _bow_store(tmp_path, name)
    s.add_entity("Blue Cafe", "org", [], "")
    for i in range(7):
        s.add_entity(f"Filler{i} Thing", "thing", [], "")
        s.remember(f"Filler{i} Thing note number {i} about unrelated stuff", "fact", "pike",
                   entities=[f"filler{i}-thing"])
    ids = [s.remember(f"The Blue Cafe latte price is ${4 + i}", "fact", "juno",
                      created_at=f"2026-0{i + 1}-07T12:00:00+00:00") for i in range(6)]
    ids.append(s.remember("The Blue Cafe latte price is $11", "fact", "juno", created_at="2026-11-01T12:00:00+00:00"))
    out = run_summaries(s, TODAY, NOW)
    assert out["built"] == 1 and out["folded"] == 6
    sid = s._conn.execute("SELECT DISTINCT hidden_by FROM memories WHERE hidden_by IS NOT NULL").fetchone()[0]
    return s, ids, sid


def _visible_originals(s: MemoryStore, ids: list[str]) -> int:
    return len({r["id"] for r in s.recall("Blue Cafe latte price", limit=50)} & set(ids))


def test_forgetting_the_newest_member_unfolds_at_night(tmp_path) -> None:
    """Review autonomy F4 (case 3): the previous real value stayed hidden for good."""
    s, ids, sid = _latte(tmp_path)
    s.forget(ids[-1], "Wrong price", "robin")
    day, now = _night(1)
    out = run_summaries(s, day, now)
    assert out["unfolded"] == 1
    assert _visible_originals(s, ids) == 6
    a = s.ask("what is the Blue Cafe latte price", today=day, tz=timezone.utc)
    assert not a.get("from_summary") and "$9" in (a["answer"] or "")
    assert s.receipts(kind="summary_unfolded")["total"] == 1
    # The rest may fold again later, but never the newest live value.
    for n in (2, 3):
        day, now = _night(n)
        run_summaries(s, day, now)
        assert ids[-2] in {r["id"] for r in s.recall("Blue Cafe latte price", limit=50)}
    s.close()


def test_the_newest_member_made_private_unfolds_with_a_hidden_receipt(tmp_path) -> None:
    """A restricted viewer must not read "a note was forgotten" when the newest value was made
    private instead: the receipt names the private row and hides with it."""
    import dataclasses

    from recallkeeper_mcp.client_policy import FLEET_DEFAULT, install_policies

    helper = dataclasses.replace(FLEET_DEFAULT, client_id="helper", allowed_bots=frozenset({"claude-code"}),
                                 owner_words=False, sensitivity_read=frozenset())
    install_policies({"fleet": FLEET_DEFAULT, "helper": helper})
    s, ids, sid = _latte(tmp_path)
    s.set_sensitivity(ids[-1], "medical", "juno", "private")
    day, now = _night(1)
    assert run_summaries(s, day, now)["unfolded"] == 1
    assert _visible_originals(s, ids) == 6
    assert s.receipts(kind="summary_unfolded", viewer="robin")["total"] == 1
    assert s.receipts(kind="summary_unfolded", viewer="claude-code", client_id="helper")["total"] == 0
    assert s.receipts(kind="summary_unfolded", viewer="claude-code")["total"] == 0
    s.close()


@pytest.mark.parametrize("how", ["forget", "supersede"])
def test_forgetting_or_superseding_a_summary_brings_the_originals_back(tmp_path, how) -> None:
    """Review autonomy F5 (cases 1 and 2)."""
    s, ids, sid = _latte(tmp_path)
    if how == "forget":
        s.forget(sid, "Looks like a duplicate", "pike")
    else:
        s.supersede(sid, "The Blue Cafe latte used to cost between $4 and $9", "pike")
    assert _visible_originals(s, ids) == 7
    assert s._conn.execute("SELECT COUNT(*) FROM memories WHERE hidden_by IS NOT NULL").fetchone()[0] == 0
    assert s.receipts(kind="summary_unfolded")["total"] == 1
    s.close()


def test_a_fold_takes_only_a_contiguous_oldest_run(tmp_path) -> None:
    """Review autonomy F7 (exp_summaries.py): a recalled or flagged row in the middle."""
    s = _bow_store(tmp_path)
    s.add_entity("Blue Cafe", "org", [], "")
    s.add_entity("Joe", "person", [], "")
    for i in range(7):
        s.add_entity(f"Filler{i} Thing", "thing", [], "")
        s.remember(f"Filler{i} Thing note number {i} about unrelated stuff", "fact", "pike",
                   entities=[f"filler{i}-thing"])
    months = ["01", "02", "03", "04", "05", "06", "07"]
    cafe = [s.remember(f"The Blue Cafe latte price is ${4 + i}", "fact", "juno",
                       created_at=f"2026-{m}-07T12:00:00+00:00") for i, m in enumerate(months[:6])]
    cafe.append(s.remember("The Blue Cafe latte price is $11", "fact", "juno", created_at="2026-11-01T12:00:00+00:00"))
    s.note_use([cafe[0]], now="2026-11-11T00:00:00+00:00")
    s.flush_use_counts()
    joe = [s.remember(f"Joe's hourly rate for yard work is ${30 + i}", "fact", "juno",
                      created_at=f"2026-{m}-09T12:00:00+00:00", entities=["joe"]) for i, m in enumerate(months[:6])]
    joe.append(s.remember("Joe's hourly rate for yard work is $45", "fact", "juno",
                          created_at="2026-11-02T12:00:00+00:00", entities=["joe"]))
    s._conn.execute(
        "INSERT INTO pending_review (fingerprint, flag_type, severity, memory_ids, summary, status, created_at, "
        "last_seen_at) VALUES ('fp1','conflict','medium',?, 's','pending','2026-10-01T00:00:00+00:00',"
        "'2026-10-01T00:00:00+00:00')",
        (json.dumps([joe[1], joe[2]]),),
    )
    s._conn.commit()
    before = {q: s.ask(q, today=TODAY, tz=timezone.utc) for q in ("Blue Cafe latte price", "Joe's hourly rate for yard work")}
    run_summaries(s, TODAY, NOW)
    hidden = {r[0] for r in s._conn.execute("SELECT id FROM memories WHERE hidden_by IS NOT NULL")}
    order = {"cafe": cafe, "joe": joe}
    for name, series in order.items():
        folded = [i for i, mid in enumerate(series) if mid in hidden]
        assert folded == list(range(len(folded))), (name, folded)  # an oldest run, no gaps
    # Neither series has four foldable rows before its first row that must stay visible.
    assert not hidden
    for q, b in before.items():
        a = s.ask(q, today=TODAY, tz=timezone.utc)
        assert (a["answer"], a["earlier_total"]) == (b["answer"], b["earlier_total"]), q
    s.close()


def test_a_fold_stops_at_the_first_row_that_must_stay(tmp_path) -> None:
    s = _bow_store(tmp_path)
    s.add_entity("Blue Cafe", "org", [], "")
    for i in range(7):
        s.add_entity(f"Filler{i} Thing", "thing", [], "")
        s.remember(f"Filler{i} Thing note number {i} about unrelated stuff", "fact", "pike",
                   entities=[f"filler{i}-thing"])
    ids = [s.remember(f"The Blue Cafe latte price is ${4 + i}", "fact", "juno",
                      created_at=f"2026-0{i + 1}-07T12:00:00+00:00") for i in range(7)]
    ids.append(s.remember("The Blue Cafe latte price is $15", "fact", "juno", created_at="2026-11-01T12:00:00+00:00"))
    s.note_use([ids[5]], now="2026-11-11T00:00:00+00:00")  # the June row was recalled last week
    s.flush_use_counts()
    out = run_summaries(s, TODAY, NOW)
    assert out["folded"] == 5
    hidden = {r[0] for r in s._conn.execute("SELECT id FROM memories WHERE hidden_by IS NOT NULL")}
    assert hidden == set(ids[:5])
    a = s.ask("what is the Blue Cafe latte price", today=TODAY, tz=timezone.utc)
    assert "$15" in a["answer"] and "$10" in a["answer"] and "$9" in a["answer"]
    s.close()


def test_a_summary_is_never_a_recent_note_in_brief(tmp_path) -> None:
    """Review autonomy F9: the new summary showed in brief's recent list for 14 days."""
    s, ids, sid = _latte(tmp_path)
    from datetime import datetime

    b = s.brief(now=datetime(2026, 11, 18, 12, tzinfo=timezone.utc), tz=timezone.utc)
    assert not [r for r in b["recent"] or [] if "Summary of" in r["text"]]
    assert "Summary of" not in b["text"]
    # The receipt keeps the time of the fold.
    assert s.receipts(kind="summary_built")["receipts"][0]["when"] == NOW
    s.close()


def test_a_conflict_card_never_closes_itself_and_ask_stays_not_sure(tmp_path) -> None:
    """Review autonomy F1 (exp_autoclose.py)."""
    s = _bow_store(tmp_path)
    s.remember("Tessa Marlow email address is tessa.old@example.com", "fact", "otto",
               created_at="2026-09-01T12:00:00+00:00")
    s.remember("Tessa Marlow email address is tessa.new@example.com", "fact", "juno",
               created_at="2026-09-02T12:00:00+00:00")
    s.run_audit()
    s._conn.execute("UPDATE pending_review SET created_at = '2026-10-01T00:00:00+00:00'")
    s._conn.commit()
    assert [r[0] for r in s._conn.execute("SELECT flag_type FROM pending_review")] == ["conflict"]
    q = "what is Tessa Marlow email address"

    def state():
        a = s.ask(q, today=TODAY, tz=timezone.utc)
        return a["confidence"], a["disputed"]

    before = state()
    assert before == ("not sure", True)
    for n in range(3):
        day, now = _night(n)
        out = run_upkeep(s, day, now)
        assert out["auto_close"]["closed"] == 0
    assert state() == before
    assert s._conn.execute("SELECT status FROM pending_review").fetchone()[0] == "pending"
    assert s.receipts(kind="card_auto_closed")["total"] == 0
    s.close()


def _stale_flag(store: MemoryStore, ids: list[str]) -> int:
    cur = store._conn.execute(
        "INSERT INTO pending_review (fingerprint, flag_type, severity, memory_ids, summary, status, "
        "created_at, last_seen_at) VALUES (?, 'stale_dated', 'low', ?, 's', 'pending', "
        "'2026-09-01T00:00:00+00:00', '2026-09-01T00:00:00+00:00')",
        (f"fp-{'-'.join(ids)}", json.dumps(ids)),
    )
    store._conn.commit()
    return int(cur.lastrowid)


def test_undo_of_an_auto_close_sticks_over_three_nights(store: MemoryStore) -> None:
    """Review autonomy F2: the next night closed the card again, with a new receipt."""
    a = store.remember("The porch light is on a timer", "fact", "juno")
    fid = _stale_flag(store, [a])
    day, now = _night(0)
    assert run_upkeep(store, day, now)["auto_close"]["closed"] == 1
    rec = store.receipts(kind="card_auto_closed")["receipts"][0]
    assert store.undo(rec["ref"]["receipt_id"])["undone"] is True
    for n in (1, 2, 3):
        day, now = _night(n)
        assert run_upkeep(store, day, now)["auto_close"]["closed"] == 0
        assert store._conn.execute("SELECT status FROM pending_review WHERE id = ?", (fid,)).fetchone()[0] == "pending"
    recs = store.receipts(kind="card_auto_closed")["receipts"]
    assert [r["undone"] for r in recs] == [True]
    # An undone change no longer counts as an automatic change of the week.
    effort = store.stats()["owner_effort"]
    assert effort["auto_closed_7d"] == 0 and effort["automatic_changes_7d"] == 0


def _fresh(tmp_path: Path, n: int) -> MemoryStore:
    return MemoryStore(tmp_path / f"rej{n}.db", EmbeddingService(model_name="off", enabled=False),
                       allow_create=True)


REJECTION_CASES = [
    # (label, rejected text, new text, writer, provenance, rejected subject, new subject, expected)
    ("1 same text, other bot", "The water bill came to $82", "The water bill came to $82",
     "pike", None, None, None, "refused"),
    ("2 same value in other words", "The water bill came to $82", "Water bill this month: $82, paid",
     "pike", None, None, None, "refused"),
    ("3 the owner's own words, same value, other wording", "The water bill came to $82",
     "The water bill came to $82 again in March", "robin", "owner_words", None, None, "stored"),
    ("4 different number, same label", "The water bill came to $82", "The water bill came to $85",
     "pike", None, None, None, "stored"),
    ("5 same number, another month", "The water bill came to $82",
     "In December the water bill came to $82", "pike", None, None, None, "stored"),
    ("6 same number, another person", "Tessa's phone plan costs $45", "Bob's phone plan costs $45",
     "pike", None, None, None, "stored"),
    ("7 same number, another utility", "The water bill came to $82", "The gas bill came to $82",
     "pike", None, None, None, "stored"),
    ("8 same number, another subject", "The water bill came to $82", "The water bill came to $82",
     "pike", None, "lake house", "city flat", "stored"),
    ("9 a time value, another lesson", "Swim lesson starts at 4 pm", "Piano lesson starts at 4 pm",
     "pike", None, None, None, "stored"),
    ("10 the owner retyping the exact rejected text", "The water bill came to $82",
     "The water bill came to $82", "robin", "owner_words", None, None, "refused"),
    ("11 the same amount for another item", "The water bill came to $82",
     "The new kettle came to $82", "pike", None, None, None, "stored"),
    ("12 the owner's own different wording", "The water bill came to $82",
     "Water bill: $82 after all", "robin", "owner_words", None, None, "stored"),
]


@pytest.mark.parametrize("case", REJECTION_CASES, ids=[c[0] for c in REJECTION_CASES])
def test_a_rejection_blocks_only_the_same_item(tmp_path, case) -> None:
    """Review autonomy F3 (exp_rejected.py)."""
    label, rejected, new, bot, prov, rsubj, nsubj, expected = case
    s = _fresh(tmp_path, abs(hash(label)) % 10_000)
    try:
        mid = s.remember(rejected, "fact", "juno", subject=rsubj)
        assert s.forget(mid, "Owner said this is wrong", "robin", client_id="fleet", rejected=True)["rejected"]
        try:
            s.remember(new, "fact", bot, provenance=prov, source_ref="chat:7" if prov else None, subject=nsubj)
            got = "stored"
        except RejectedValueError:
            got = "refused"
        assert got == expected, label
    finally:
        s.close()


def test_a_rejection_names_the_linked_entities(tmp_path) -> None:
    """The same words about another linked person or business are another item."""
    s = _fresh(tmp_path, 1)
    s.add_entity("Bright Dental", "org", [], "")
    s.add_entity("Lake Dental", "org", [], "")
    mid = s.remember("The cleaning costs $100", "fact", "juno", entities=["bright-dental"])
    s.forget(mid, "wrong", "robin", rejected=True)
    assert s.remember("Cleaning costs: $100", "fact", "pike", entities=["lake-dental"])
    with pytest.raises(RejectedValueError):
        s.remember("Cleaning costs: $100", "fact", "pike", entities=["bright-dental"])
    s.close()


def _rivera(tmp_path: Path) -> MemoryStore:
    """exp_entities.py: a name that two bots wrote on several days."""
    s = _bow_store(tmp_path)
    for i in range(7):
        s.add_entity(f"Filler{i} Thing", "thing", [], "")
        s.remember(f"Filler{i} Thing note number {i} about unrelated stuff", "fact", "pike",
                   entities=[f"filler{i}-thing"])
    bots = ["juno", "pike"]
    for i in range(6):
        s.remember(f"We paid the Rivera Plumbing invoice of ${100 + i} this month", "fact", bots[i % 2],
                   created_at=f"2026-0{i + 1}-11T12:00:00+00:00")
    s.remember("We paid the Rivera Plumbing invoice of $140 this month", "fact", "juno",
               created_at="2026-11-12T12:00:00+00:00")
    return s


def test_undo_of_a_learned_name_works_after_a_summary_used_it(tmp_path, monkeypatch) -> None:
    """Review autonomy F6: the summary's own manual link blocked the undo."""
    s = _rivera(tmp_path)
    monkeypatch.setenv("RECALLKEEPER_ENTITY_LEARNING", "1")
    s.remember("A new note so the summary watermark moves", "fact", "juno")
    run_upkeep(s, TODAY, NOW)
    s.remember("Another new note so the watermark moves", "fact", "pike")
    day, now = _night(1)
    out = run_upkeep(s, day, now)
    assert out["summaries"]["built"] == 1
    sid = s._conn.execute("SELECT DISTINCT hidden_by FROM memories WHERE hidden_by IS NOT NULL").fetchone()[0]
    sources = {r[0] for r in s._conn.execute("SELECT source FROM memory_entities WHERE memory_id = ?", (sid,))}
    assert "manual" not in sources
    ent = next(r for r in s.receipts()["receipts"] if r["kind"] == "entity_added")
    res = s.undo(ent["ref"]["receipt_id"])
    assert res["undone"] is True
    # Nothing is left hidden under a summary of a name that is gone.
    assert s._conn.execute("SELECT COUNT(*) FROM memories WHERE hidden_by IS NOT NULL").fetchone()[0] == 0
    assert s._conn.execute("SELECT forgotten_at FROM memories WHERE id = ?", (sid,)).fetchone()[0]
    # The undo sticks: later nights neither learn the name again nor fold under it.
    for n in (2, 3):
        s.remember(f"Night {n} note so the watermark moves", "fact", "juno")
        day, now = _night(n)
        run_upkeep(s, day, now)
    assert s._conn.execute("SELECT COUNT(*) FROM entities WHERE id = ?", (ent["ref"]["entity_id"],)).fetchone()[0] == 0
    s.close()


def test_no_code_path_learns_names_when_the_switch_is_unset(tmp_path, monkeypatch) -> None:
    """Entity learning stays OFF by default: every call of learn_entities is a dry run, and the
    only caller is the nightly upkeep."""
    import recallkeeper_mcp.entity_learning as el

    monkeypatch.delenv("RECALLKEEPER_ENTITY_LEARNING", raising=False)
    calls: list[bool] = []
    real = el.learn_entities

    def spy(*a, **kw):
        calls.append(kw.get("dry_run", False))
        return real(*a, **kw)

    monkeypatch.setattr(el, "learn_entities", spy)
    s = _rivera(tmp_path)
    for n in range(3):
        day, now = _night(n)
        run_upkeep(s, day, now)
        s.remember(f"Night {n} note", "fact", "juno")
    assert calls and all(calls)
    assert s._conn.execute("SELECT COUNT(*) FROM entities WHERE source = 'auto'").fetchone()[0] == 0
    assert s.receipts(kind="entity_added")["total"] == 0 and s.receipts(kind="alias_added")["total"] == 0
    s.close()
    src = Path(__file__).resolve().parent.parent / "src" / "recallkeeper_mcp"
    callers = sorted(p.name for p in src.glob("*.py") if re.search(r"\blearn_entities\(", p.read_text())
                     and p.name != "entity_learning.py")
    assert callers == ["upkeep.py"]
