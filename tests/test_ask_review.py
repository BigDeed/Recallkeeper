"""ask and brief after the R2 review: one test (or more) per finding."""

from __future__ import annotations

import dataclasses
import json
import random
from datetime import date, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import pytest

from recallkeeper_mcp import ask as ask_mod
from recallkeeper_mcp.ask import BRIEF_TEXT_CHARS, HEADLINE_CHARS, boost, build_ask, same_series
from recallkeeper_mcp.client_policy import FLEET_DEFAULT, ClientPolicy, install_policies
from recallkeeper_mcp.config import Settings
from recallkeeper_mcp.policy_enforcement import policy_test_override
from recallkeeper_mcp.server import create_mcp_server
from recallkeeper_mcp.store import MemoryStore

from .test_ask_brief import NOW, TODAY, bow, day, disabled, item
from .test_cards import add_conflict

def _tz(key: str, fallback_hours: int) -> timezone | ZoneInfo:
    try:
        return ZoneInfo(key)
    except ZoneInfoNotFoundError:
        return timezone(timedelta(hours=fallback_hours))


NY = _tz("America/New_York", -5)
PERSONS = frozenset({"iris", "remy", "tessa", "robin"})


@pytest.fixture
def bow_store(tmp_path: Path) -> MemoryStore:
    mem = MemoryStore(tmp_path / "bow.db", bow())
    yield mem
    mem.close()


@pytest.fixture(params=["embeddings_off", "embeddings_on"])
def any_store(request, tmp_path: Path) -> MemoryStore:
    emb = disabled() if request.param == "embeddings_off" else bow()
    mem = MemoryStore(tmp_path / f"{request.param}.db", emb)
    yield mem
    mem.close()


# ------------------------------------------------------------------ 1. common entities


def test_shoe_sizes_of_two_children_never_merge(any_store: MemoryStore) -> None:
    any_store.remember("Shoe size is 4 for school shoes", "fact", "juno", subject="shoe size",
                       entities=["iris", "house"], created_at=day(10, 1))
    any_store.remember("Shoe size is 6 for school shoes", "fact", "juno", subject="shoe size",
                       entities=["remy", "house"], created_at=day(11, 1))
    out = any_store.ask("Iris shoe size", today=TODAY, viewer="robin")
    assert "size is 4" in out["answer"]
    assert out["earlier"] == []


def test_only_a_common_entity_or_the_owner_is_not_a_shared_topic() -> None:
    a = item("Tessa Marlow monthly phone plan with Verizon costs $45", day(9, 1), entities=("house",))
    b = item("Tessa Marlow monthly phone plan with Verizon costs $50", day(10, 1), entities=("house",))
    assert same_series(a, b)
    # A common entity (not the owner's) counts only with a labelled amount that changed.
    assert same_series(a, b, common=frozenset({"house", "robin"}))
    c = item("Tessa Marlow monthly phone plan with Verizon is unlimited", day(9, 1), entities=("house",))
    d = item("Tessa Marlow monthly phone plan with Verizon is unlimited now", day(10, 1), entities=("house",))
    assert same_series(c, d) and not same_series(c, d, common=frozenset({"house", "robin"}))
    a["entities"], b["entities"] = ["robin"], ["robin"]
    assert not same_series(a, b)  # the owner's entity never counts
    a["entities"], b["entities"] = ["iris", "house"], ["remy", "house"]
    assert not same_series(a, b, persons=PERSONS)
    a["entities"], b["entities"] = ["iris", "robin"], ["iris"]
    assert same_series(a, b, persons=PERSONS)


def test_common_entities_are_counted_over_visible_rows(store: MemoryStore) -> None:
    for i in range(25):
        store.remember(f"Tessa note number {i} about the garden", "fact", "juno", entities=["tessa"])
    store.remember("Iris likes the park", "fact", "juno")
    common = ask_mod.common_entities(store, None, "fleet")
    assert "tessa" in common and "robin" in common and "iris" not in common


# ------------------------------------------------------------------ 2. entity boost


def test_owner_named_in_question_does_not_boost(store: MemoryStore) -> None:
    for i, t in enumerate(["The plumber fixed the kitchen sink", "Garbage pickup moved to Thursday",
                           "Soccer practice is Saturday"] * 3):
        store.remember(t + f" ({i})", "fact", "juno", created_at=day(1 + i % 10, 2))
    store.remember("Kitchen sink plumber invoice was paid", "fact", "juno", created_at=day(10, 1))
    store.remember("Robin went for a walk at the park on Sunday afternoon", "fact", "juno",
                   created_at=day(11, 3))
    out = store.ask("What did Robin say about the kitchen sink plumber invoice", today=TODAY,
                    viewer="robin")
    assert "walk" not in out["answer"]
    assert out["searched"]["entity"] is None


def test_boost_only_reorders_inside_the_top_band() -> None:
    rows = [item(f"row {i}", day(10, 1 + i), entities=()) for i in range(7)]
    rows[6]["entities"] = ["iris"]
    assert boost(rows, "iris") == rows  # outside the band: never lifted
    rows[3]["entities"] = ["iris"]
    out = boost(rows, "iris")
    assert out[0] is rows[3] and out[1:4] == rows[:3] and out[4:] == rows[4:]


# ------------------------------------------------------------------ 3. stale value


def test_same_subject_alone_does_not_merge_but_the_newer_note_shows(any_store: MemoryStore) -> None:
    """Changed in the second review: a subject is no proof of one item. The old note is
    answered, its confidence is lowered, and the newer note is shown under also."""
    any_store.remember("Tessa dentist is Dr. Smith at the downtown dental clinic", "fact", "juno",
                       subject="tessa dentist", entities=["tessa"], created_at=day(3, 1))
    any_store.remember("Tessa switched dentist, now Dr. Jones", "fact", "juno",
                       subject="tessa dentist", entities=["tessa"], created_at=day(11, 1))
    out = any_store.ask("Who is Tessa dentist at the downtown dental clinic", today=TODAY,
                        viewer="robin")
    assert "Dr. Smith" in out["answer"] and out["earlier"] == []
    assert out["confidence"] != "sure"
    assert [a["text"] for a in out["also"]] == ["Tessa switched dentist, now Dr. Jones"]
    assert "A newer note about the same thing" in out["why"]


def test_same_subject_with_values_still_needs_the_word_rule() -> None:
    a = item("Water bill for the house is $82", day(10, 1), subject="bills")
    b = item("Electric bill for the house is $140", day(11, 1), subject="bills")
    assert not same_series(a, b)
    a = item("Iris likes pizza", day(10, 1), subject="food", entities=("iris",))
    b = item("Remy likes tacos", day(11, 1), subject="food", entities=("remy",))
    assert not same_series(a, b, persons=PERSONS)


def test_newer_note_about_the_same_thing_lowers_confidence(store: MemoryStore) -> None:
    best = item("Tessa phone plan with Verizon costs $45 monthly", day(9, 1), entities=("tessa",),
                cosine=0.9, matched_by="semantic", id="a")
    newer = item("Tessa moved her phone to T-Mobile", day(10, 1), entities=("tessa",), id="b")
    older = item("Tessa once had a phone plan with Sprint", day(1, 1), entities=("tessa",), id="c")
    kw = dict(entity="nothing-here", viewer=None, client_id="fleet", span=None, tz=timezone.utc)
    alone = build_ask(store, "Tessa phone plan", [best, older], **kw)
    assert alone["confidence"] == "sure"
    out = build_ask(store, "Tessa phone plan", [best, newer], **kw)
    assert out["confidence"] == "fairly sure"
    assert "A newer note about the same thing" in out["why"]
    newer["entities"], newer["subject"], best["subject"] = [], "phone", "phone"
    # A newer note with the same subject: not sure (third review), not a one-level drop.
    out = build_ask(store, "Tessa phone plan", [best, newer], **kw)
    assert out["confidence"] == "not sure" and "A newer note about the same thing" in out["why"]


# ------------------------------------------------------------------ 4. date pool


def _bills(store: MemoryStore) -> None:
    rnd = random.Random(1)
    extra = ["paid online", "autopay", "a bit high", "after the leak", "summer usage"]
    words = "garden school soccer dentist grocery car insurance phone plan internet roof lawn".split()
    for i in range(200):
        store.remember(" ".join(rnd.sample(words, 5)) + f" note {i}", "fact", "juno",
                       created_at=f"2026-{1 + i % 10:02d}-{1 + i % 27:02d}T12:00:00+00:00")
    for k in range(30):
        y, m = divmod(2024 * 12 + 4 + k, 12)
        store.remember(f"Water bill came to ${60 + k}, " + rnd.choice(extra), "fact", "juno",
                       entities=["house"], created_at=f"{y}-{m + 1:02d}-03T12:00:00+00:00")


def test_date_phrase_reads_a_large_pool(any_store: MemoryStore) -> None:
    _bills(any_store)
    for q, amount in (("water bill last month", "$89"), ("water bill in March 2025", "$70"),
                      ("water bill 18 months ago", "$72")):
        out = any_store.ask(q, today=TODAY, viewer="robin")
        assert out["answer"] and amount in out["answer"], (q, out["why"])


def test_date_phrase_is_taken_out_of_the_search_text() -> None:
    from recallkeeper_mcp.cues import date_range

    span = date_range("what was the water bill last month?", TODAY)
    assert span.without_phrase("what was the water bill last month?") == "what was the water bill ?"


# ------------------------------------------------------------------ 5. one clock


def test_a_note_written_at_9_pm_counts_as_that_local_day(store: MemoryStore) -> None:
    # 02:00 UTC on Nov 18 is 9 pm on Nov 17 in New York.
    store.remember("Iris lost a tooth tonight", "fact", "juno", entities=["iris"],
                   created_at="2026-11-18T02:00:00+00:00")
    out = store.ask("what happened with Iris yesterday", today=TODAY, tz=NY)
    assert "tooth" in out["answer"] and out["when"] == "Nov 17, 2026"
    assert store.ask("what happened with Iris today", today=TODAY, tz=NY)["answer"] is None
    # Without `today`, today is the date in tz.
    assert store.ask("what happened with Iris", tz=NY)["when"] == "Nov 17, 2026"


def test_a_date_in_the_text_is_kept_as_written(store: MemoryStore) -> None:
    store.remember("Iris school play was on 2026-11-17", "fact", "juno",
                   created_at="2026-11-18T23:30:00+00:00")
    out = store.ask("Iris school play yesterday", today=TODAY, tz=_tz("Asia/Tokyo", 9))
    assert out["answer"] and "school play" in out["answer"]


# ------------------------------------------------------------------ 6. denied tools


def _policy(client_id: str, denied: set[str]) -> ClientPolicy:
    return dataclasses.replace(FLEET_DEFAULT, client_id=client_id, tools_denied=frozenset(denied))


@pytest.fixture
def mcp(store: MemoryStore, tmp_data: Path):
    settings = Settings(
        data_dir=tmp_data, token_file=tmp_data / "token", host="127.0.0.1", port=47995,
        max_content_bytes=65536, rate_limit_per_minute=1000,
    )
    return create_mcp_server(settings, store)


async def call(mcp, policy: ClientPolicy, name: str, args: dict) -> dict:
    install_policies({"fleet": FLEET_DEFAULT, policy.client_id: policy})
    with policy_test_override(policy):
        res = await mcp.call_tool(name, args)
    return res[1] if isinstance(res, tuple) else res


def _seed_deny(store: MemoryStore) -> None:
    store.remember("We never buy a minivan", "decision", "robin", provenance="owner_words",
                   source_ref="chat:1", subject="car", created_at=day(11, 10))
    # Written now, not on a fixed day: the brief tool reads "recent" against the real clock.
    a = store.remember("Tessa Marlow phone is 555-111-2222", "fact", "juno")
    b = store.remember("Tessa Marlow phone is 555-333-4444", "fact", "otto")
    add_conflict(store, a, b, "phone")


async def test_ask_is_refused_when_recall_is_denied(mcp, store: MemoryStore) -> None:
    _seed_deny(store)
    with pytest.raises(Exception, match="may not call tool 'recall'"):
        await call(mcp, _policy("norecall", {"recall"}), "ask", {"question": "Tessa phone"})
    out = await call(mcp, _policy("nocards", {"review_cards"}), "ask",
                     {"question": "Tessa phone", "as_bot": "robin"})
    # The dispute still lowers the confidence; only its text (about review_cards) is left out.
    assert out["disputed"] is True and out["dispute"] is None and out["confidence"] == "not sure"
    assert "review" not in json.dumps(out).lower() and "card" not in json.dumps(out).lower()


async def test_brief_leaves_out_denied_parts(mcp, store: MemoryStore) -> None:
    _seed_deny(store)
    full = await call(mcp, _policy("all", set()), "brief", {"topic": "car"})
    assert full["rules"] and full["open"]["cards"] == 1 and full["recent"]
    assert full["topic"]["hits"] is not None and full["topic"]["decisions"]
    out = await call(mcp, _policy("nodec", {"decisions", "review_cards"}), "brief", {"topic": "car"})
    assert set(out) == set(full)
    assert out["rules"] is None and out["open"] is None and out["recent"]
    assert out["topic"]["decisions"] is None and out["topic"]["hits"] is not None
    assert "Rules and decisions" not in out["text"] and "review" not in out["text"].lower()
    assert "minivan" not in json.dumps(out["rules"]) + json.dumps(out["topic"]["decisions"])
    assert out["how"] == full["how"]
    out = await call(mcp, _policy("norec", {"recall"}), "brief", {"topic": "car"})
    assert out["recent"] is None and out["topic"]["hits"] is None
    assert out["rules"] and "555" not in json.dumps(out)


# ------------------------------------------------------------------ minor items


def test_long_headlines_keep_the_text_under_the_cap(store: MemoryStore) -> None:
    long_subject = "Tessa " + "very long subject words " * 100
    a = store.remember("Tessa Marlow phone is 555-111-2222", "fact", "juno", subject=long_subject)
    b = store.remember("Tessa Marlow phone is 555-333-4444", "fact", "otto", subject=long_subject)
    add_conflict(store, a, b, "phone", entity=None)
    out = store.brief(viewer="robin", now=NOW)
    assert out["open"]["top"] and all(len(h) <= HEADLINE_CHARS for h in out["open"]["top"])
    assert len(out["text"]) <= BRIEF_TEXT_CHARS


def test_huge_topic_and_question_raise_no_database_error(any_store: MemoryStore) -> None:
    any_store.remember("Iris favorite color is green", "fact", "juno")
    out = any_store.brief(topic="x" * 60000, now=NOW)
    assert len(out["topic"]["topic"]) <= 80 and len(out["text"]) <= BRIEF_TEXT_CHARS
    assert any_store.ask("x " * 30000, today=TODAY)["confidence"] == "don't know"
    assert any_store.recall("y" * 60000) == []


def test_why_does_not_claim_meaning_search_was_off(tmp_path: Path) -> None:
    on = MemoryStore(tmp_path / "on.db", bow())
    off = MemoryStore(tmp_path / "off.db", disabled())
    try:
        top = {"cosine": None, "matched_by": "text"}
        assert ask_mod._confidence(on, top, False) == ("not sure", "It was found by its words only.")
        assert ask_mod._confidence(off, top, False)[1] == "Only words matched. Search by meaning is off."
    finally:
        on.close()
        off.close()


def test_new_date_phrases_and_quotes() -> None:
    from recallkeeper_mcp.cues import date_range

    assert (date_range("a year ago", TODAY).start, date_range("a year ago", TODAY).end) == (
        date(2025, 1, 1), date(2025, 12, 31))
    assert date_range("3 years ago", TODAY).start == date(2023, 1, 1)
    assert date_range('the note "last week" was wrong', TODAY) is None
    assert date_range("the note “last week” was wrong", TODAY) is None
    found = date_range('"yesterday" was the word, but last month', TODAY)
    assert found is not None and found.phrase == "last month"


def test_new_ask_tool_docstrings_name_no_bot_and_no_owner() -> None:
    import inspect

    from recallkeeper_mcp import server

    src = inspect.getsource(server._register_tools)
    for name in ("async def ask(", "async def brief("):
        doc = src[src.index(name):].split('"""')[1]
        assert "Robin" not in doc and "juno" not in doc and "quartermaster" not in doc, name
        assert "the owner" in doc
    assert "never more than not sure" in src


async def test_no_tool_description_names_an_owner_or_a_bot(tmp_path: Path) -> None:
    """Tool descriptions are the same text for every install, so they name nobody: the owner's
    name comes from the profile and reaches agents through the server instructions."""
    import re

    from recallkeeper_mcp.bots import REGISTRY
    from recallkeeper_mcp.config import Settings
    from recallkeeper_mcp.embeddings import EmbeddingService
    from recallkeeper_mcp.server import create_mcp_server

    built_in = {"owner", "recallkeeper", "assistant", "system"}
    names = {"Robin"} | {slug for slug in REGISTRY if slug not in built_in and slug != "robin"}
    settings = Settings(
        data_dir=tmp_path, token_file=tmp_path / "token", host="127.0.0.1", port=47998,
        max_content_bytes=65536, rate_limit_per_minute=1000,
    )
    store = MemoryStore(tmp_path / "t.db", EmbeddingService(model_name="disabled", enabled=False, _model=None))
    try:
        tools = await create_mcp_server(settings, store, stdio=True).list_tools()
    finally:
        store.close()
    assert len(tools) >= 25
    for tool in tools:
        text = tool.description or ""
        for name in names:
            assert not re.search(rf"(?<![\w-]){re.escape(name)}(?![\w-])", text), (tool.name, name)



def _scale_store(path: Path, hidden: bool) -> MemoryStore:
    words = ("garden school soccer dentist grocery car insurance phone plan internet roof lawn pizza "
             "movie swim class park bedtime clinic water bill").split()
    people = ["Remy", "Iris", "Tessa", "Jonah", "Amos"]
    rnd = random.Random(7)
    s = MemoryStore(path, disabled())
    for i in range(160):
        s.remember(f"{rnd.choice(people)} " + " ".join(rnd.sample(words, 5)) + f" item {i}", "fact",
                   rnd.choice(["juno", "claude-code", "amos"]),
                   created_at=f"2026-{1 + i % 10:02d}-{1 + i % 27:02d}T{10 + i % 9:02d}:00:00+00:00")
    if hidden:
        rnd2 = random.Random(99)
        for i in range(80):
            s.remember("Remy swim class water bill clinic " + " ".join(rnd2.sample(words, 3))
                       + f" secret {i}", "fact", rnd2.choice(["juno", "quartermaster"]),
                       sensitivity=rnd2.choice(["medical", "id"]),
                       created_at=f"2026-{1 + i % 10:02d}-{2 + i % 25:02d}T09:30:00+00:00")
    return s


def test_date_answers_do_not_depend_on_hidden_rows(tmp_path: Path) -> None:
    """recall's deep order rests on whole-table keyword statistics; the date path must not."""
    from .test_ask_brief import RESTRICTED, _masked

    install_policies({"fleet": FLEET_DEFAULT, "restricted": RESTRICTED})
    plain, full = _scale_store(tmp_path / "p.db", False), _scale_store(tmp_path / "f.db", True)
    try:
        for client, viewer in (("restricted", None), ("fleet", "amos")):
            for q in ("water bill in March", "swim class last month", "Remy park in May"):
                for lim in (1, 5, 20):
                    a = plain.ask(q, viewer=viewer, client_id=client, today=TODAY, limit=lim)
                    b = full.ask(q, viewer=viewer, client_id=client, today=TODAY, limit=lim)
                    assert _masked(a) == _masked(b), (client, viewer, q, lim)
    finally:
        plain.close()
        full.close()


# ------------------------------------------------------------------ second review


SUBJECT_CASES = [
    ("tessa phone", ["tessa"], "Tessa mobile phone number is 555-123-4567",
     "Tessa work phone number is 555-987-6543", "What is Tessa mobile phone number", "555-123-4567"),
    ("tessa email", ["tessa"], "Tessa personal email is tessa.home@example.com",
     "Tessa work email is tessa@hospital.org", "Tessa personal email", "tessa.home"),
    ("car", ["ex7"], "The EX7 front tires were replaced at Discount Tire",
     "The EX7 wiper blades were replaced at the dealer", "When were the EX7 tires replaced", "tires"),
    ("iris", ["iris"], "Iris favorite color is green", "Iris teacher this year is Ms. Park",
     "What is Iris favorite color", "green"),
    ("iris school", ["iris"], "Iris school pickup is at 3 pm at the side gate",
     "Iris school play is on Friday evening in the gym", "Where is Iris school pickup", "pickup"),
    ("tessa health", ["tessa"], "Tessa is allergic to penicillin",
     "Tessa takes vitamin D every morning", "Is Tessa allergic to anything", "penicillin"),
    ("amos", ["remy"], "Remy likes the park on Saturdays", "Remy swim class moved to Tuesdays",
     "What does Remy like on Saturdays", "park"),
]


@pytest.mark.parametrize("subject, ents, older, newer, question, expect", SUBJECT_CASES)
def test_one_subject_holds_different_facts(any_store: MemoryStore, subject, ents, older, newer,
                                           question, expect) -> None:
    filler = ["The plumber fixed the kitchen sink", "Garbage pickup moved to Thursday",
              "Soccer practice is Saturday", "Lawn mower needs a blade", "Pool filter replaced",
              "Gutter cleaning booked"]
    for i, f in enumerate(filler * 4):
        any_store.remember(f + f" ({i})", "fact", "juno", created_at=day(1 + i % 9, 2))
    any_store.remember(older, "fact", "juno", subject=subject, entities=ents, created_at=day(9, 1))
    any_store.remember(newer, "fact", "juno", subject=subject, entities=ents, created_at=day(11, 1))
    out = any_store.ask(question, today=TODAY, viewer="robin")
    assert expect in out["answer"], out["answer"]
    assert out["confidence"] != "sure"
    assert out["earlier"] == []


def test_confidence_comes_from_the_quoted_memory(store: MemoryStore) -> None:
    text = "Tessa Marlow monthly phone plan with Verizon costs {}"
    old = item(text.format("$45"), day(9, 1), entities=("tessa",), cosine=0.95,
               matched_by="semantic", id="old")
    new = item(text.format("$50"), day(10, 1), entities=("tessa",), cosine=0.85,
               matched_by="semantic", id="new")
    kw = dict(entity="nothing-here", viewer=None, client_id="fleet", span=None, tz=timezone.utc)
    out = build_ask(store, "Tessa phone plan", [old, new], **kw)
    assert out["current"]["id"] == "new"
    assert out["confidence"] == "fairly sure"  # current alone is sure; the best match is older
    assert "The closest match is an older note" in out["why"]
    # R3-c P2: candidates are put in cosine order first, so recall's order no longer matters:
    # the older member is still the best match.
    out = build_ask(store, "Tessa phone plan", [new, old], **kw)
    assert out["confidence"] == "fairly sure"
    new["cosine"] = 0.5
    out = build_ask(store, "Tessa phone plan", [old, new], **kw)
    assert out["confidence"] == "not sure"  # never below not sure


def test_date_order_skips_stop_words_and_prefers_adjacent_words(any_store: MemoryStore) -> None:
    for i in range(30):
        any_store.remember(f"Garden note {i}: the roses and tomatoes were watered", "fact", "juno",
                           created_at=day(1 + i % 9, 3))
    any_store.remember("Water bill came to $89 for October", "fact", "juno", entities=["house"],
                       created_at="2026-10-05T15:00:00+00:00")
    any_store.remember("What was the plan for the weekend? The kids were with the grandparents "
                       "and the dog was at the sitter", "note", "amos",
                       created_at="2026-10-07T15:00:00+00:00")
    any_store.remember("Water heater was checked by the plumber and the bill was sent to the HOA",
                       "fact", "juno", created_at="2026-10-09T15:00:00+00:00")
    for q in ("what was the water bill last month", "water bill last month",
              "How much was the water bill that was paid last month"):
        assert "$89" in any_store.ask(q, today=TODAY, viewer="robin")["answer"], q


def test_family_member_on_most_notes_keeps_a_series(any_store: MemoryStore) -> None:
    long = "Tessa Marlow monthly phone plan with Verizon for her iPhone costs {}"
    for i in range(30):
        any_store.remember(f"Tessa note {i} about the garden and roses", "fact", "juno",
                           created_at=day(1 + i % 8, 2))
    for i in range(25):
        any_store.remember(f"Other household note {i} about the lawn mower", "fact", "juno",
                           created_at=day(1 + i % 8, 3))
    any_store.remember(long.format("$45"), "fact", "juno", created_at=day(9, 1))
    any_store.remember(long.format("$50"), "fact", "juno", created_at=day(10, 1))
    assert "tessa" in ask_mod.common_entities(any_store, "robin", "fleet")
    out = any_store.ask("Tessa phone plan Verizon iPhone", today=TODAY, viewer="robin")
    assert "$50" in out["answer"] and [e["text"][-3:] for e in out["earlier"]] == ["$45"]
    any_store.remember("Tessa moved her phone plan to T-Mobile", "fact", "juno", created_at=day(11, 1))
    out = any_store.ask("Tessa phone plan Verizon iPhone", today=TODAY, viewer="robin")
    assert "A newer note about the same thing" in out["why"]  # tessa is common but still counts


def test_date_only_question_reads_the_range(any_store: MemoryStore) -> None:
    any_store.remember("Roof was cleaned", "fact", "juno", created_at="2025-03-10T12:00:00+00:00")
    for i in range(120):
        any_store.remember(f"Newer note {i}", "fact", "juno",
                           created_at=f"2026-{1 + i % 10:02d}-{1 + i % 27:02d}T12:00:00+00:00")
    out = any_store.ask("in March 2025", today=TODAY, viewer="robin")
    assert out["answer"] and "Roof was cleaned" in out["answer"]
    assert any_store.ask("in April 2025", today=TODAY)["confidence"] == "don't know"


def test_date_only_path_hides_hidden_rows(tmp_path: Path) -> None:
    from .test_ask_brief import RESTRICTED, _masked

    install_policies({"fleet": FLEET_DEFAULT, "restricted": RESTRICTED})
    stores = []
    for name, hidden in (("plain", False), ("full", True)):
        s = MemoryStore(tmp_path / f"{name}.db", disabled())
        s.remember("Remy park visit with the kids", "fact", "claude-code",
                   created_at="2025-03-10T12:00:00+00:00")
        if hidden:
            s.remember("Remy pediatrician visit at the clinic", "event", "juno",
                       created_at="2025-03-20T12:00:00+00:00")
            s.remember("Remy passport renewal", "fact", "juno", sensitivity="id",
                       created_at="2025-03-25T12:00:00+00:00")
        stores.append(s)
    try:
        plain, full = stores
        for client, viewer in (("restricted", None), ("fleet", "amos"), ("fleet", None)):
            a = plain.ask("in March 2025", viewer=viewer, client_id=client, today=TODAY)
            b = full.ask("in March 2025", viewer=viewer, client_id=client, today=TODAY)
            assert _masked(a) == _masked(b) and "park" in a["answer"], (client, viewer)
            rows = full.rows_in_range(date(2025, 3, 1), date(2025, 3, 31), viewer=viewer,
                                      client_id=client)
            assert [r["content"] for r in rows] == ["Remy park visit with the kids"]
        assert len(full.rows_in_range(date(2025, 3, 1), date(2025, 3, 31), viewer="robin")) == 3
    finally:
        for s in stores:
            s.close()


def test_cards_ask_and_brief_show_one_local_day(store: MemoryStore) -> None:
    import os
    import time

    from recallkeeper_mcp.dates import when_words

    original = os.environ.get("TZ")
    os.environ["TZ"] = "America/New_York"
    if hasattr(time, "tzset"):
        time.tzset()
    else:
        from datetime import datetime, timedelta, timezone

        if datetime(2026, 11, 18, 2, 0, tzinfo=timezone.utc).astimezone().utcoffset() != timedelta(hours=-5):
            pytest.skip("requires America/New_York system time zone")
    try:
        # 02:00 UTC on Nov 18 is 9 pm on Nov 17 in New York.
        a = store.remember("Tessa Marlow phone is 555-111-2222", "fact", "juno",
                           created_at="2026-11-18T02:00:00+00:00")
        b = store.remember("Tessa Marlow phone is 555-333-4444", "fact", "otto",
                           created_at="2026-11-18T03:00:00+00:00")
        add_conflict(store, a, b, "phone")
        card = store.review_cards(viewer="robin")["cards"][0]
        assert [x["when"] for x in card["answers"]] == ["Nov 17, 2026", "Nov 17, 2026"]
        assert store.ask("Tessa phone", viewer="robin", today=TODAY)["when"] == "Nov 17, 2026"
        assert when_words("2026-11-04") == "Nov 4, 2026"  # a plain date is shown as written
    finally:
        if original is None:
            os.environ.pop("TZ", None)
        else:
            os.environ["TZ"] = original
        if hasattr(time, "tzset"):
            time.tzset()



# ------------------------------------------------------------------ third review

STALE_SETS = [
    ("wifi", ["house"], "Home wifi network name is MarlowHome",
     "Home wifi network was renamed to Marlow-5G", "What is the home wifi network name"),
    ("ex7 insurance", None, "EX7 car insurance is with Geico", "EX7 car insurance moved to Progressive",
     "Who is the EX7 car insurance with"),
    ("tessa dentist", ["tessa"], "Tessa dentist is Dr. Smith at the downtown dental clinic",
     "Tessa switched dentist, now Dr. Jones", "Who is Tessa dentist at the downtown dental clinic"),
]


@pytest.mark.parametrize("subject, ents, older, newer, question", STALE_SETS)
def test_newer_note_with_the_same_subject_means_not_sure(bow_store, subject, ents, older, newer,
                                                         question) -> None:
    filler = ["The kitchen sink drain was cleared", "Garbage bags are under the sink",
              "Soccer cleats are in the garage", "The lawn mower blade was sharpened",
              "Pool filter was replaced", "Gutters were cleaned", "The porch light bulb burned out"]
    for i, f in enumerate(filler * 4):
        bow_store.remember(f + f" (day {i})", "fact", "juno", created_at=day(1 + i % 9, 1 + i % 20))
    bow_store.remember(older, "fact", "juno", subject=subject, entities=ents, created_at=day(2, 5))
    bow_store.remember(newer, "fact", "juno", subject=subject, entities=ents, created_at=day(9, 5))
    out = bow_store.ask(question, today=TODAY, viewer="robin")
    shown = [out["answer"] or ""] + [a["text"] for a in out["also"]] + [e["text"] for e in out["earlier"]]
    if newer not in (out["answer"] or ""):
        assert out["confidence"] == "not sure", out
        assert "A newer note about the same thing" in out["why"]
    assert any(newer in s for s in shown)


def test_newer_note_sharing_only_an_entity_lowers_one_level(store: MemoryStore) -> None:
    best = item("Tessa phone plan with Verizon costs $45 monthly", day(9, 1), entities=("tessa",),
                cosine=0.9, matched_by="semantic", id="a", subject="phone")
    newer = item("Tessa moved her phone to T-Mobile", day(10, 1), entities=("tessa",), id="b",
                 subject="carrier")
    kw = dict(entity="nothing-here", viewer=None, client_id="fleet", span=None, tz=timezone.utc)
    assert build_ask(store, "Tessa phone plan", [best, newer], **kw)["confidence"] == "fairly sure"


def test_date_only_answer_says_no_words_were_matched(store: MemoryStore) -> None:
    store.remember("Roof was cleaned", "fact", "juno", created_at="2025-03-10T12:00:00+00:00")
    out = store.ask("in March 2025", today=TODAY)
    assert out["confidence"] == "not sure"
    assert out["why"] == ("This is the newest note dated in that range. "
                          "No words of the question were matched.")


def test_a_closer_match_outside_the_series_means_not_sure(store: MemoryStore) -> None:
    """Real-model case: recall ranked "Iris phone plan ..., billed on Tessa's account" first for
    "How much is Tessa's phone plan", but Tessa's own note was closer by meaning."""
    iris = item("Iris phone plan is $30 a month, billed on Tessa's account", day(9, 5),
               entities=("iris", "tessa"), cosine=0.848, matched_by="both", id="iris")
    tessa = item("Tessa phone plan is $45 a month", day(5, 5), entities=("tessa",),
                 cosine=0.927, matched_by="both", id="tessa")
    kw = dict(entity="nothing-here", viewer=None, client_id="fleet", span=None, tz=timezone.utc)
    # R3-c P2: the closer match by meaning (Tessa's own note) is quoted, whatever recall's
    # order. The closer-match rule still holds when the candidates come in that order through
    # decide_confidence (see test_r3c.py).
    out = build_ask(store, "How much is Tessa's phone plan", [iris, tessa], **kw)
    assert "Tessa phone plan" in out["answer"] and out["confidence"] == "not sure"
    out = build_ask(store, "How much is Tessa's phone plan", [tessa, iris], **kw)
    # Changed in the fourth review: Iris's note is newer, matched by meaning and within
    # ASK_NEWER_MARGIN of the quoted cosine, so the newer-note margin rule makes it not sure
    # (a safe false alarm: the newer note is a different item).
    assert out["confidence"] == "not sure" and "more closely" not in out["why"]
    assert out["why"].startswith("A newer note may say something different")
    # R3-d1 (review lens 6 F4): the closer-match rule itself, with its sentence and the rival in
    # also, through build_ask. Under P2 it fires when another order (here the date order of a
    # date question) quotes a row that is not the closest by meaning.
    from recallkeeper_mcp.cues import date_range

    q = "How much is Tessa's phone plan this year"
    newer_tessa = item("Tessa phone plan is $45 a month", day(9, 5), entities=("tessa",), cosine=0.80,
                       matched_by="both", id="tessa")
    older_iris = item("Iris phone plan is $30 a month", day(5, 5), entities=("iris",), cosine=0.90,
                     matched_by="both", id="iris")
    for order in ([newer_tessa, older_iris], [older_iris, newer_tessa]):
        out = build_ask(store, q, order, **{**kw, "span": date_range(q, TODAY)})
        assert "Tessa phone plan" in out["answer"] and out["confidence"] == "not sure"
        assert out["why"] == "Another note matches the question more closely by meaning."
        assert [a["text"] for a in out["also"]] == ["Iris phone plan is $30 a month"]


def test_two_notes_with_close_cosines_are_ambiguous(store: MemoryStore) -> None:
    """Margin rule (R2-g): the real model rated "Grandma June cell number ..." 0.828 and "Grandma
    June lives at 9 Elm Ct" 0.813 for "What is Grandma June's address"."""
    margin = ask_mod.ASK_AMBIGUITY_MARGIN
    cell = item("Grandma June cell number is 312-555-0199", day(6, 5), entities=("iris",),
                cosine=0.828, matched_by="both", id="cell")
    home = item("Grandma June lives at 9 Elm Ct, Aiken", day(3, 5), entities=("iris",),
                cosine=0.828 - margin / 2, matched_by="both", id="home")
    kw = dict(entity="nothing-here", viewer=None, client_id="fleet", span=None, tz=timezone.utc)
    out = build_ask(store, "What is Grandma June's address", [cell, home], **kw)
    assert out["confidence"] == "not sure"
    assert "Two different notes match the question about equally well." in out["why"]
    assert "more closely" not in out["why"]
    # Fourth review: also never repeats the quoted answer; the rival comes first.
    assert [a["text"] for a in out["also"]] == [home["content"]]
    # Slightly higher on the other side counts too.
    home["cosine"] = 0.828 + margin / 2
    assert build_ask(store, "q", [cell, home], **kw)["confidence"] == "not sure"
    # A clear winner keeps its confidence.
    home["cosine"] = 0.828 - margin - 0.1
    out = build_ask(store, "What is Grandma June's address", [cell, home], **kw)
    assert out["confidence"] == "sure" and "equally well" not in out["why"]
    # A rival that only matched by words did not pass the relevance floor: no ambiguity.
    home["cosine"], home["matched_by"] = 0.828, "keyword"
    assert build_ask(store, "q", [cell, home], **kw)["confidence"] == "sure"
    # With embeddings off there are no cosines, so the rule never applies.
    cell["cosine"], home["cosine"] = None, None
    assert "equally well" not in build_ask(store, "q", [cell, home], **kw)["why"]


# ------------------------------------------------------------------ fourth review

KW = dict(entity="nothing-here", viewer=None, client_id="fleet", span=None, tz=timezone.utc)
SUPPORT = ("by meaning and by words", "close match", "good match")


def test_newer_note_within_the_margin_means_not_sure(store: MemoryStore) -> None:
    m = ask_mod.ASK_NEWER_MARGIN
    old = item("Our plumber is Joe Rivera from Rivera Plumbing", day(2, 5), entities=(),
               cosine=0.85, matched_by="both", id="old")
    new = item("We now use Ace Plumbing for plumbing work", day(10, 5), entities=(),
               cosine=0.85 - m + 0.01, matched_by="semantic", id="new")
    out = build_ask(store, "Who is our plumber", [old, new], **KW)
    assert out["confidence"] == "not sure"
    assert out["why"] == 'A newer note may say something different: "We now use Ace Plumbing for plumbing work"'
    assert [a["text"] for a in out["also"]] == [new["content"]]
    new["cosine"] = 0.85 - m - 0.05  # outside the margin
    assert build_ask(store, "Who is our plumber", [old, new], **KW)["confidence"] == "sure"
    new["cosine"], new["matched_by"] = 0.85 - m + 0.01, "keyword"  # did not pass the floor
    assert build_ask(store, "Who is our plumber", [old, new], **KW)["confidence"] == "sure"


def test_age_cap_for_old_plain_notes(store: MemoryStore) -> None:
    today = date(2026, 11, 18)
    kw = {**KW, "today": today}
    for text in ("Our plumber is Joe Rivera", "Our vet is Dr. Hale at Banfield",
                 "The babysitter charges $18 an hour"):
        old = item(text, day(2, 5), entities=(), cosine=0.9, matched_by="both", id="x")
        out = build_ask(store, "question", [old], **kw)
        assert out["confidence"] == "fairly sure", text
        assert out["why"].endswith("This note is about 9 months old, and nothing newer was found.")
    recent = item("Our plumber is Joe Rivera", day(10, 5), entities=(), cosine=0.9, matched_by="both")
    assert build_ask(store, "q", [recent], **kw)["confidence"] == "sure"
    for kind in ("event", "rule", "decision", "preference"):
        old = item("Old but still standing", day(2, 5), kind=kind, entities=(), cosine=0.9,
                   matched_by="both")
        assert build_ask(store, "q", [old], **kw)["confidence"] == "sure", kind
    very_old = item("Our plumber is Joe Rivera", "2023-02-05T15:00:00+00:00", entities=(),
                    cosine=0.9, matched_by="both")
    assert "about 4 years old" in build_ask(store, "q", [very_old], **kw)["why"]
    # Through the store, `today` is injected the same way.
    store.remember("Our plumber is Joe Rivera from Rivera Plumbing", "fact", "juno",
                   created_at="2026-02-05T15:00:00+00:00")
    out = store.ask("Joe Rivera plumber", today=today)
    assert "Joe Rivera" in out["answer"] and out["confidence"] == "not sure"  # embeddings off


def test_also_never_repeats_the_answer_or_its_series(store: MemoryStore) -> None:
    text = "Tessa Marlow monthly phone plan with Verizon costs {}"
    a = item(text.format("$45"), day(8, 1), entities=("tessa",), cosine=0.80, matched_by="both", id="a")
    b = item(text.format("$50"), day(9, 1), entities=("tessa",), cosine=0.79, matched_by="both", id="b")
    rival = item("Tessa gym membership was paused", day(7, 1), entities=("tessa",),
                 cosine=0.79, matched_by="semantic", id="r")
    o1 = item("Tessa Marlow monthly internet plan with Spectrum costs $70", day(6, 1),
              entities=("tessa",), cosine=0.3, matched_by="keyword", id="o1")
    o2 = item("Tessa Marlow monthly internet plan with Spectrum costs $80", day(9, 9),
              entities=("tessa",), cosine=0.3, matched_by="keyword", id="o2")
    out = build_ask(store, "Tessa phone plan", [a, b, rival, o1, o2], **KW)
    assert out["current"]["id"] == "b" and [e["id"] for e in out["earlier"]] == ["a"]
    also = [x["text"] for x in out["also"]]
    assert also == [rival["content"], o2["content"]]
    assert not set(also) & {a["content"], b["content"], o1["content"]}
    assert set(out) == {"status", "answer", "confidence", "why", "disputed", "dispute", "answered", "said_by",
                        "when", "source", "current", "earlier", "earlier_total", "also", "related", "sources", "searched"}


@pytest.mark.parametrize("rule", ["margin", "closer", "newer_margin", "newer_subject", "dispute"])
def test_why_for_not_sure_has_no_supporting_sentence(store: MemoryStore, rule: str) -> None:
    best = item("Tessa phone plan is $45 a month", day(9, 1), entities=("tessa",),
                cosine=0.9, matched_by="both", id="best", subject="phone")
    other = item("Tessa gym membership was paused", day(5, 1), entities=(), cosine=0.2,
                 matched_by="keyword", id="other")
    if rule == "margin":
        other.update(cosine=0.89, matched_by="semantic")
    elif rule == "closer":
        other.update(cosine=0.95, matched_by="keyword")
    elif rule == "newer_margin":
        # Newer, below the ambiguity margin but inside the newer-note margin.
        other.update(cosine=0.9 - ask_mod.ASK_AMBIGUITY_MARGIN - 0.01, matched_by="semantic",
                     created_at=day(10, 1))
    elif rule == "newer_subject":
        other.update(subject="phone", created_at=day(10, 1))
    items = [best, other]
    if rule == "dispute":
        a = store.remember("Tessa Marlow phone is 555-111-2222", "fact", "juno")
        b = store.remember("Tessa Marlow phone is 555-333-4444", "fact", "otto")
        add_conflict(store, a, b, "phone")
        best["id"] = a
    out = build_ask(store, "Tessa phone plan", items, **KW)
    assert out["confidence"] == "not sure", rule
    assert not any(s in out["why"] for s in SUPPORT), out["why"]
