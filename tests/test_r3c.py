"""Redesign R3-c: ask accuracy round. One section per work item of the R3-c brief.

Most tests build a SMALL store by hand and give `build_ask` candidates with chosen cosines and
`matched_by` values, so each rule is tested on its own, away from the household fixture. Every
rule that lowers or raises confidence has counter-examples that must NOT trigger it.
"""

from __future__ import annotations

from datetime import timezone
from pathlib import Path
from typing import Any

import pytest

from recallkeeper_mcp import ask as ask_mod
from recallkeeper_mcp.ask import build_ask
from recallkeeper_mcp.store import MemoryStore

from .test_ask_brief import TODAY, bow, day, disabled


@pytest.fixture
def bstore(tmp_path: Path) -> MemoryStore:
    """A store with embeddings on (bag of words), so `_confidence` reads cosines."""
    mem = MemoryStore(tmp_path / "r3c.db", bow())
    yield mem
    mem.close()


def put(store: MemoryStore, text: str, when: tuple[int, int], kind: str = "fact", bot: str = "juno",
        **kw: Any) -> str:
    if bot == "robin":
        kw.setdefault("provenance", "owner_words")
        kw.setdefault("source_ref", "chat:r3c")
    return store.remember(text, kind, bot, created_at=day(*when), **kw)


def cand(store: MemoryStore, mid: str, cosine: float | None, matched_by: str) -> dict[str, Any]:
    """A recall item for row `mid` with a chosen cosine and match type."""
    row = store._conn.execute("SELECT * FROM memories WHERE id = ?", (mid,)).fetchone()
    return store._recall_item(row, 0.01, cosine, matched_by)


def answer(store: MemoryStore, question: str, items: list[dict[str, Any]], span=None) -> dict[str, Any]:
    with store._write_lock:
        return build_ask(store, question, items, entity=None, viewer="robin", client_id="fleet",
                         span=span, tz=timezone.utc, today=TODAY)


# ------------------------------------------------------------------ A. P1 and B. P7


@pytest.mark.parametrize("matched", ["keyword", "text"])
@pytest.mark.parametrize("cos", [0.62, 0.70, 0.85])
def test_p1_a_word_only_match_is_at_most_not_sure(bstore: MemoryStore, matched: str, cos: float) -> None:
    mid = put(bstore, "Pete the handyman patched the drywall behind the kitchen sink", (10, 19))
    out = answer(bstore, "Who fixed the sink?", [cand(bstore, mid, cos, matched)])
    assert out["confidence"] == "not sure"
    assert out["why"] == "It was found by its words only."


def test_p1_counter_examples_keep_their_level(bstore: MemoryStore) -> None:
    mid = put(bstore, "Ace Plumbing cleared the clogged kitchen drain", (10, 14))
    # A meaning match above the hard floor, a match by both, and a close meaning match.
    assert answer(bstore, "q", [cand(bstore, mid, 0.66, "semantic")])["confidence"] == "fairly sure"
    assert answer(bstore, "q", [cand(bstore, mid, 0.72, "both")])["confidence"] == "sure"
    assert answer(bstore, "q", [cand(bstore, mid, 0.62, "both")])["confidence"] == "fairly sure"
    assert answer(bstore, "q", [cand(bstore, mid, 0.85, "semantic")])["confidence"] == "sure"


def test_p1_embeddings_off_keeps_its_sentence(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path / "off.db", disabled())
    try:
        mid = put(store, "Ace Plumbing cleared the clogged kitchen drain", (10, 14))
        out = answer(store, "q", [cand(store, mid, None, "keyword")])
        assert (out["confidence"], out["why"]) == ("not sure", "Only words matched. Search by meaning is off.")
    finally:
        store.close()


@pytest.mark.parametrize("cos", [0.60, 0.62, 0.639])
def test_p7_meaning_only_below_the_hard_floor_is_not_sure(bstore: MemoryStore, cos: float) -> None:
    assert bstore.recall_floor.hard == pytest.approx(0.64)
    mid = put(bstore, "Amos texted that his truck is in the shop until Friday", (11, 17))
    out = answer(bstore, "q", [cand(bstore, mid, cos, "semantic")])
    assert out["confidence"] == "not sure"
    assert "no word of the question matched" in out["why"]


@pytest.mark.parametrize("cos, matched, level", [
    (0.64, "semantic", "fairly sure"),   # at the hard floor
    (0.70, "semantic", "fairly sure"),   # above it
    (0.62, "both", "fairly sure"),       # a word matched too
])
def test_p7_counter_examples(bstore: MemoryStore, cos: float, matched: str, level: str) -> None:
    mid = put(bstore, "Amos texted that his truck is in the shop until Friday", (11, 17))
    assert answer(bstore, "q", [cand(bstore, mid, cos, matched)])["confidence"] == level


# ------------------------------------------------------------------ C. P2 meaning order


def test_p2_a_meaning_match_is_quoted_before_a_word_match(bstore: MemoryStore) -> None:
    drywall = put(bstore, "Pete the handyman patched the drywall behind the kitchen sink", (10, 19))
    drain = put(bstore, "Ace Plumbing cleared the clogged kitchen drain; the tech was Luis", (10, 14))
    # recall's order: the word match first.
    items = [cand(bstore, drywall, 0.61, "keyword"), cand(bstore, drain, 0.70, "semantic")]
    out = answer(bstore, "Who fixed the sink?", items)
    assert out["current"]["id"] == drain


def test_p2_counter_examples_keep_recall_order(bstore: MemoryStore) -> None:
    a = put(bstore, "Iris swim lessons are Tuesdays at 5 at the Y", (9, 1))
    b = put(bstore, "Iris piano lessons are Mondays at 4", (9, 2))
    c = put(bstore, "Tessa yoga class is on Fridays", (9, 3))
    # 1. No row passed the floor by meaning: recall's order stays.
    items = [cand(bstore, b, 0.55, "keyword"), cand(bstore, a, 0.62, "keyword")]
    assert [i["id"] for i in ask_mod.meaning_order(items)] == [b, a]
    # 2. A word match with a higher cosine never jumps above a meaning match.
    items = [cand(bstore, c, 0.66, "semantic"), cand(bstore, a, 0.75, "keyword")]
    assert [i["id"] for i in ask_mod.meaning_order(items)] == [c, a]
    # 3. Two meaning matches with equal cosines keep recall's order.
    items = [cand(bstore, b, 0.70, "both"), cand(bstore, a, 0.70, "semantic")]
    assert [i["id"] for i in ask_mod.meaning_order(items)] == [b, a]
    # 4. Meaning matches are ordered by cosine, the rest follow in recall order.
    items = [cand(bstore, c, 0.61, "text"), cand(bstore, a, 0.66, "semantic"),
             cand(bstore, b, 0.71, "both")]
    assert [i["id"] for i in ask_mod.meaning_order(items)] == [b, a, c]


# ------------------------------------------------------------------ E. P4 owner words


def test_p4_owner_decision_goes_first_and_the_bot_note_is_shown(bstore: MemoryStore) -> None:
    owner = put(bstore, "We use the blue car for school runs", (10, 1), kind="decision", bot="robin")
    bot = put(bstore, "We use the red car for school runs now", (11, 10))
    items = [cand(bstore, bot, 0.825, "both"), cand(bstore, owner, 0.75, "both")]
    out = answer(bstore, "Which car do we use for school runs?", items)
    assert out["current"]["id"] == owner and out["source"] == "Robin's own words"
    # R3-d2 (review R1): the closer bot note still lowers the answer; rule 6 only shows it.
    assert out["confidence"] == "not sure"
    assert out["also"][0]["text"] == "We use the red car for school runs now"
    assert out["also"][0]["note"] == "A bot noted on Nov 10, 2026 that it may differ."
    assert "A bot noted on Nov 10, 2026 that it may differ." in out["why"]


def test_p4_owner_rule_with_a_newer_word_only_bot_note_is_not_sure_at_most_fairly(bstore: MemoryStore) -> None:
    owner = put(bstore, "Never book anything before nine on Mondays", (10, 1), bot="robin", kind="rule")
    bot = put(bstore, "Booking things before nine on Mondays is fine now", (11, 10))
    items = [cand(bstore, owner, 0.80, "both"), cand(bstore, bot, 0.47, "keyword")]
    out = answer(bstore, "Can I book anything before nine on Mondays?", items)
    assert out["current"]["id"] == owner and out["confidence"] == "fairly sure"
    assert out["also"][0]["note"].startswith("A bot noted on")


def test_p4_counter_examples(bstore: MemoryStore) -> None:
    owner = put(bstore, "We use the blue car for school runs", (10, 1), kind="decision", bot="robin")
    bot = put(bstore, "We use the red car for school runs now", (11, 10))
    q = "Which car do we use for school runs?"
    # 1. The owner's decision is more than ASK_OWNER_LIFT_MARGIN below the top: not lifted.
    items = [cand(bstore, bot, 0.90, "both"), cand(bstore, owner, 0.75, "both")]
    assert answer(bstore, q, items)["current"]["id"] == bot
    # 2. An owner rule about something else (no shared subject, entity or word): not lifted.
    other = put(bstore, "Lights out at eight on school nights", (9, 3), kind="rule", bot="robin")
    trash = put(bstore, "The garbage truck comes Thursdays", (11, 12))
    items = [cand(bstore, trash, 0.70, "semantic"), cand(bstore, other, 0.69, "semantic")]
    assert answer(bstore, "When is trash day?", items)["current"]["id"] == trash
    # 3. A rule written by a bot is a note, not owner words: not lifted.
    botrule = put(bstore, "We use the green car for school runs", (10, 2), kind="rule")
    items = [cand(bstore, bot, 0.825, "both"), cand(bstore, botrule, 0.80, "both")]
    assert answer(bstore, q, items)["current"]["id"] == bot
    # 4. Lifted over a matched-by-words row? Only rows that passed the floor by meaning lift.
    items = [cand(bstore, bot, 0.825, "both"), cand(bstore, owner, 0.80, "keyword")]
    assert answer(bstore, q, items)["current"]["id"] == bot


def test_p4_owner_rivals_and_unrelated_rivals_keep_not_sure(bstore: MemoryStore) -> None:
    a = put(bstore, "We use the blue car for school runs", (10, 1), kind="decision", bot="robin")
    b = put(bstore, "We use the red car for school runs", (11, 1), kind="decision", bot="robin")
    # Two owner decisions that match equally well: ambiguity stays.
    out = answer(bstore, "Which car for school runs?", [cand(bstore, b, 0.80, "both"),
                                                         cand(bstore, a, 0.79, "both")])
    assert out["confidence"] == "not sure" and "note" not in out["also"][0]
    # An unrelated bot note that matches as well: ambiguity stays.
    pizza = put(bstore, "Tony's Brick Oven has the white pie", (11, 2))
    out = answer(bstore, "Which car for school runs?", [cand(bstore, a, 0.80, "both"),
                                                         cand(bstore, pizza, 0.79, "semantic")])
    assert out["confidence"] == "not sure"


def test_p4_owner_rule_alone_stays_sure(bstore: MemoryStore) -> None:
    a = put(bstore, "We use the blue car for school runs", (10, 1), kind="decision", bot="robin")
    old_bot = put(bstore, "The red car is in the shop for school runs", (9, 1))  # older bot note
    out = answer(bstore, "Which car for school runs?", [cand(bstore, a, 0.80, "both"),
                                                         cand(bstore, old_bot, 0.40, "keyword")])
    assert out["confidence"] == "sure" and all("note" not in x for x in out["also"])


def test_closer_match_rule_still_lowers_when_current_is_not_the_top_by_cosine(bstore: MemoryStore) -> None:
    """Rule 3 (closer match) for a quoted row that is not the best by cosine, for example a
    row put first by the date order or the entity boost."""
    from recallkeeper_mcp.ask import common_entities, decide_confidence

    a = put(bstore, "Tessa phone plan is $45 a month", (5, 5))
    b = put(bstore, "Iris phone plan is $30 a month", (9, 5))
    ca, cb = cand(bstore, a, 0.80, "keyword"), cand(bstore, b, 0.90, "both")
    with bstore._write_lock:
        common = common_entities(bstore, "robin", "fleet")
        level, why, rival = decide_confidence(bstore, ca, ca, {a}, [ca, cb], common, False, TODAY,
                                              timezone.utc)
    assert level == "not sure" and rival["id"] == b


# ------------------------------------------------------------------ F. P5 changed value


def row(text: str, when: tuple[int, int], subject: str | None = None, kind: str = "fact",
        entities: tuple[str, ...] = (), rid: str | None = None) -> dict[str, Any]:
    return {"id": rid or text[:12], "content": text, "created_at": day(*when), "kind": kind,
            "subject": subject, "entities": list(entities)}


@pytest.mark.parametrize("old, new, subject", [
    ("Our go-to plumber is Joe at Rivera Plumbing",
     "Ace Plumbing is the plumber we use now, after the drain job went well", "plumber"),
    ("Linkway Fiber internet is $60 a month", "Linkway raised the internet to $75 a month starting September",
     "internet"),
    ("Afternoon pickup at the girls' school is at 2:45",
     "The bell schedule changed in November, so afternoon pickup at the girls' school is 3:10 now",
     "school pickup"),
])
def test_p5_a_changed_value_is_one_series(old: str, new: str, subject: str) -> None:
    a, b = row(old, (3, 6), subject), row(new, (10, 16), subject)
    assert ask_mod.changed_value_series(a, b) and ask_mod.changed_value_series(b, a)


@pytest.mark.parametrize("old, new, subject_old, subject_new", [
    # 1. A different fact under the same subject (both have a name): no shared word.
    ("Tessa's dentist is Dr. Okafor", "Tessa now drives a Honda", "tessa", "tessa"),
    # 2. An unrelated newer note under the same subject with another type of value.
    ("Soccer practice is Tuesdays at 6:30", "Soccer fees are now $40 for the season", "soccer", "soccer"),
    # 3. A long old note with the change word, and a newer note without one.
    ("We moved the new trampoline to the side yard after Amos said the back fence was too close; "
     "it cost $200 at Costco", "The trampoline cost $250 at Costco", "trampoline", "trampoline"),
    # 4. The same words and value type but two subjects.
    ("Iris's swim lesson is now Tuesdays at 5", "Remy's swim lesson is Mondays at 4", "iris swim", "remy swim"),
    # 5. No subject.
    ("Trash pickup is on Tuesday mornings", "The trash now goes out Thursday mornings", None, None),
    # 6. Amounts whose labels name different payments (the veto).
    ("Water bill: $82 this month", "Electric bill is now $140 this month", "bills", "bills"),
    # 7. A change word but no value in the older note.
    ("We like the plumber a lot", "Ace Plumbing is the plumber we use now", "plumber", "plumber"),
])
def test_p5_counter_examples_stay_apart(old: str, new: str, subject_old, subject_new) -> None:
    a, b = row(old, (3, 6), subject_old), row(new, (10, 16), subject_new)
    assert not ask_mod.changed_value_series(a, b)


def test_p5_two_people_stay_apart() -> None:
    a = row("Tessa's piano teacher is Mrs. Kim", (3, 6), "piano", entities=("tessa",))
    b = row("Iris's piano teacher is now Mr. Ruiz", (10, 6), "piano", entities=("iris",))
    assert not ask_mod.changed_value_series(a, b, persons=frozenset({"tessa", "iris"}))
    assert ask_mod.changed_value_series(a, b)  # without the people the rule would merge them


def test_p5_through_ask_shows_the_old_value_as_earlier(bstore: MemoryStore) -> None:
    old = put(bstore, "Our go-to plumber is Joe at Rivera Plumbing", (3, 6), subject="plumber")
    new = put(bstore, "Ace Plumbing is the plumber we use now, after the drain job went well", (10, 16),
              subject="plumber")
    items = [cand(bstore, new, 0.74, "both"), cand(bstore, old, 0.72, "both")]
    out = answer(bstore, "Who's our plumber these days?", items)
    assert out["current"]["id"] == new and out["earlier_total"] == 1
    assert out["confidence"] == "sure"  # one series: no ambiguity between its two members


def test_p5_known_limit_two_bills_under_one_subject_merge() -> None:
    """Known limit, pinned so a fix shows: two bills under one broad subject, with labels that
    share a word ("house came", "house"), and a change word in the newer note, are read as one
    series. The answer then quotes the newer bill and shows the older one as earlier, so both
    values stay visible. A subject alone is no proof of one item (same_series, rule 4)."""
    a = row("The water bill for the house came to $82", (3, 6), "bills")
    b = row("The electric bill for the house is now $140", (10, 16), "bills")
    assert ask_mod.changed_value_series(a, b)


def test_p4_one_shared_word_does_not_lift_an_owner_rule(bstore: MemoryStore) -> None:
    rule = put(bstore, "Lights out on school nights: 8:00 for Remy and 8:30 for Iris", (9, 3), bot="robin")
    pickup = put(bstore, "Afternoon pickup at the girls' school is 3:10 now", (11, 2))
    items = [cand(bstore, pickup, 0.75, "both"), cand(bstore, rule, 0.69, "both")]
    assert answer(bstore, "What time is school pickup now?", items)["current"]["id"] == pickup


def test_about_same_thing_reads_plurals_and_needs_two_words() -> None:
    from recallkeeper_mcp.ask import about_same_thing

    common = frozenset()
    owner = row("No bot buys anything without my OK first, small amounts too", (10, 1))
    bot = row("Bots can reorder pantry staples under $25 without checking first", (10, 20))
    assert about_same_thing(owner, bot, common)  # "bot" and "first"
    # Counter-examples: one shared word, no shared word, a shared common entity only.
    assert not about_same_thing(row("Lights out on school nights", (9, 3)),
                                row("Pickup at the school is 3:10", (11, 2)), common)
    assert not about_same_thing(row("Tony's has the white pie", (9, 3)),
                                row("We use the blue car for runs", (11, 2)), common)
    a = row("Tessa likes tea", (9, 3), entities=("tessa",))
    b = row("Tessa bought shoes", (9, 4), entities=("tessa",))
    assert not about_same_thing(a, b, frozenset({"tessa"}))
    assert about_same_thing(a, b, frozenset())  # not common: a shared entity counts
    assert ask_mod._singular_words("glass bus buses") == {"glass", "bus", "buse"}


# ------------------------------------------------------------------ G. P6 older best match


@pytest.mark.parametrize("old_cos, level", [
    (0.83, "sure"),          # a tie (0.02 apart): the newer value is the answer
    (0.80, "sure"),          # the current member is closer: rule 1 never applied here
    (0.86, "fairly sure"),   # counter-example 1: the older member is clearly closer
    (0.95, "fairly sure"),   # counter-example 2: much closer
])
def test_p6_older_best_match_needs_more_than_the_margin(bstore: MemoryStore, old_cos: float, level: str) -> None:
    text = "Tessa Marlow monthly phone plan with Verizon costs {}"
    old = put(bstore, text.format("$45"), (9, 1), entities=["tessa"])
    new = put(bstore, text.format("$50"), (10, 1), entities=["tessa"])
    out = answer(bstore, "Tessa phone plan", [cand(bstore, old, old_cos, "semantic"),
                                              cand(bstore, new, 0.81, "semantic")])
    assert out["current"]["id"] == new and out["earlier_total"] == 1
    assert out["confidence"] == level


def test_p6_missing_cosine_keeps_rule_1(bstore: MemoryStore) -> None:
    """Counter-example 3: without both cosines the margin cannot be read, so rule 1 stays."""
    from recallkeeper_mcp.ask import common_entities, decide_confidence

    text = "Tessa Marlow monthly phone plan with Verizon costs {}"
    old = cand(bstore, put(bstore, text.format("$45"), (9, 1)), None, "semantic")
    new = cand(bstore, put(bstore, text.format("$50"), (10, 1)), 0.85, "semantic")
    with bstore._write_lock:
        common = common_entities(bstore, "robin", "fleet")
        level, why, _ = decide_confidence(bstore, new, old, {old["id"], new["id"]}, [old, new],
                                          common, False, TODAY, timezone.utc)
    assert level == "fairly sure" and "older note" in why


# ------------------------------------------------------------------ H. cues


@pytest.mark.parametrize("phrase, start, end", [
    ("this weekend", (11, 21), (11, 22)),
    ("next weekend", (11, 28), (11, 29)),
    ("last weekend", (11, 14), (11, 15)),
    ("next week", (11, 23), (11, 29)),
    ("next month", (12, 1), (12, 31)),
])
def test_h_new_date_phrases(phrase: str, start, end) -> None:
    from datetime import date

    from recallkeeper_mcp.cues import date_range

    r = date_range(f"What is on {phrase}?", TODAY)  # TODAY is a Wednesday
    assert (r.start, r.end, r.phrase) == (date(2026, *start), date(2026, *end), phrase)


def test_h_week_and_weekend_do_not_mix_and_edges_hold() -> None:
    from datetime import date

    from recallkeeper_mcp.cues import date_range

    assert date_range("this week", TODAY).phrase == "this week"
    assert date_range("this weekend", TODAY).phrase == "this weekend"
    sunday = date(2026, 11, 22)
    assert (date_range("this weekend", sunday).start, date_range("this weekend", sunday).end) == (
        date(2026, 11, 21), sunday)
    assert date_range("next month", date(2026, 12, 5)).start == date(2027, 1, 1)
    assert date_range("next year", date(9999, 6, 1)) is None
    assert date_range("the weekend", TODAY) is None and date_range("next time", TODAY) is None


@pytest.mark.parametrize("rest, generic", [
    ("What's coming up", True),
    ("What are we doing", True),
    ("Anything planned", True),
    ("", True),
    # Counter-examples: any word that names a topic.
    ("What did we decide about the garden", False),
    ("Who is coming to dinner", False),
    ("What is Amos doing", False),
    ("What bills are due", False),
])
def test_h_generic_rest(rest: str, generic: bool) -> None:
    from recallkeeper_mcp.cues import generic_rest

    assert generic_rest(rest) is generic


def test_h_generic_question_reads_the_range_and_is_not_sure(bstore: MemoryStore) -> None:
    put(bstore, "Book club is Friday Dec 4 at Priya's", (11, 10))
    put(bstore, "The holiday party is Dec 12", (11, 8))
    put(bstore, "Thanksgiving is at our place this year", (11, 1))
    out = bstore.ask("What's coming up next month?", today=TODAY, viewer="robin", tz=timezone.utc)
    assert "Dec 4" in out["answer"] and out["confidence"] == "not sure"
    assert out["searched"]["range"]["phrase"] == "next month"
    # Counter-example: a topic word after the date phrase still searches.
    out = bstore.ask("When is the book club next month?", today=TODAY, viewer="robin", tz=timezone.utc)
    assert "Dec 4" in out["answer"]


# ------------------------------------------------------------------ I. date_order


def test_i_subject_words_and_the_decision_bonus(bstore: MemoryStore) -> None:
    from recallkeeper_mcp.ask import date_order

    dec = cand(bstore, put(bstore, "Raised beds go along the back fence this winter", (11, 11),
                           kind="decision", bot="robin", subject="garden"), 0.55, "keyword")
    filler = cand(bstore, put(bstore, "Watered the garden planters on the porch", (11, 10)), 0.64, "both")
    q = "What did we decide about the garden"
    assert [i["id"] for i in date_order([filler, dec], q)] == [dec["id"], filler["id"]]


def test_i_counter_examples(bstore: MemoryStore) -> None:
    from recallkeeper_mcp.ask import date_order

    dec = cand(bstore, put(bstore, "Raised beds go along the back fence this winter", (11, 11),
                           kind="decision", bot="robin", subject="garden"), 0.55, "keyword")
    filler = cand(bstore, put(bstore, "Watered the garden planters on the porch", (11, 10)), 0.64, "both")
    # 1. No governance word: the subject word ties with the filler's word; cosine decides.
    assert [i["id"] for i in date_order([dec, filler], "What happened in the garden")] == [
        filler["id"], dec["id"]]
    # 2. A governance word but the decision is about something else: words still win.
    other = cand(bstore, put(bstore, "We skip the fair this year", (11, 12), kind="decision", bot="robin",
                             subject="fair"), 0.50, "keyword")
    lunch = cand(bstore, put(bstore, "Garden club decided the garden tour is in May", (11, 13)), 0.40,
                 "keyword")
    assert date_order([other, lunch], "What did we decide about the garden")[0]["id"] == lunch["id"]
    # 3. A bot's note with "decided" in it gets no bonus (only rule and decision rows do).
    note = cand(bstore, put(bstore, "Tessa decided on the blue paint", (11, 14)), 0.70, "keyword")
    assert date_order([note, dec], "What did we decide about the garden")[0]["id"] == dec["id"]


# ------------------------------------------------------------------ K. a person named like a bot


FILLER = ["The lawn mower needs a new blade", "Pool filter replaced", "Gutter cleaning booked",
          "Soccer practice is on Saturday", "The plumber fixed the kitchen sink",
          "Garbage pickup moved to Thursday"]


def _filled(store: MemoryStore, n: int = 36) -> None:
    for i in range(n):
        store.remember(f"{FILLER[i % len(FILLER)]} ({i})", "fact", "juno", created_at=day(1 + i % 9, 2))


def _tokens(store: MemoryStore, query: str) -> list[str]:
    with store._write_lock:
        return store._real_keyword_tokens(query, store._active_filter(False), ())


def test_k_a_person_named_like_a_bot_is_a_real_keyword(bstore: MemoryStore) -> None:
    bstore.add_entity("Amos Reyes", "person", ["Amos", "Uncle Amos"], "Tessa's brother.")
    _filled(bstore)
    mid = put(bstore, "Amos called: the minivan front brakes are grinding", (11, 17))
    assert "amos" in _tokens(bstore, "What did Amos say about the car?")
    hits = bstore.recall("What did Amos say?", limit=10, viewer="robin")
    assert mid in [h["id"] for h in hits]


def test_k_counter_examples(bstore: MemoryStore) -> None:
    _filled(bstore)
    put(bstore, "Amos called: the minivan front brakes are grinding", (11, 17))
    # 1. No entity is named Amos: the bot name stays a common word.
    assert "amos" not in _tokens(bstore, "What did Amos say?")
    # 2. A bot name that is no entity's name ("juno" writes most rows) stays common.
    bstore.add_entity("Amos Reyes", "person", ["Amos"], "")
    assert "juno" not in _tokens(bstore, "What did Juno say?")
    # 3. The owner's own name never counts (the owner's entity is always common).
    assert "robin" not in _tokens(bstore, "What did Robin say?")


def test_k_a_name_on_most_rows_is_still_common(bstore: MemoryStore) -> None:
    bstore.add_entity("Amos Reyes", "person", ["Amos"], "")
    for i in range(30):
        put(bstore, f"Amos note number {i} about the yard", (1 + i % 9, 3))
    assert "amos" not in _tokens(bstore, "What did Amos say?")  # the df rule


def test_k_things_and_the_family_name_do_not_count(bstore: MemoryStore) -> None:
    _filled(bstore)
    # Seed entities: "household-bills" carries "juno", "fleet" carries "recallkeeper", and the
    # family shares "marlow" with the owner.
    for q in ("What did Juno pay?", "What is Recallkeeper?", "What did the Marlow family do?"):
        assert not {"juno", "recallkeeper", "marlow"} & set(_tokens(bstore, q)), q


# ------------------------------------------------------------------ J. entity rows in the range


def _span(question: str):
    from recallkeeper_mcp.cues import date_range

    return date_range(question, TODAY)


def _amos_store(store: MemoryStore) -> dict[str, str]:
    store.add_entity("Amos Reyes", "person", ["Amos"], "Tessa's brother.")
    store.add_entity("Grandma Rose", "person", ["Grandma Rose"], "")
    _filled(store)
    return {
        "brakes": put(store, "Amos called: the minivan front brakes are grinding", (11, 17)),
        "truck": put(store, "Amos texted that his truck is in the shop until Friday", (11, 17)),
        "old": put(store, "Amos said the minivan needs new tires", (11, 3)),
        "rose": put(store, "Grandma Rose and Amos called about Sunday lunch", (11, 17)),
    }


def test_j_entity_rows_in_the_range_are_added(bstore: MemoryStore) -> None:
    ids = _amos_store(bstore)
    q = "What did Amos say yesterday about the car?"
    with bstore._write_lock:
        out = bstore._with_entity_range(q, [], _span(q), "robin", "fleet", timezone.utc)
    got = {r["id"] for r in out}
    assert {ids["brakes"], ids["truck"]} <= got and ids["old"] not in got  # only the range
    assert all(r["matched_by"] == "recent" for r in out)
    # recall's item wins when a row is in both.
    mine = cand(bstore, ids["truck"], 0.7, "both")
    with bstore._write_lock:
        out = bstore._with_entity_range(q, [mine], _span(q), "robin", "fleet", timezone.utc)
    assert out[0] is mine and [r["id"] for r in out].count(ids["truck"]) == 1


def test_j_counter_examples(bstore: MemoryStore) -> None:
    ids = _amos_store(bstore)
    # 1. Two entities named: nothing is added.
    q = "What did Amos and Grandma Rose say yesterday?"
    with bstore._write_lock:
        assert bstore._with_entity_range(q, [], _span(q), "robin", "fleet", timezone.utc) == []
    # 2. Only the owner's entity (always common): nothing is added.
    q = "What did Robin say yesterday?"
    with bstore._write_lock:
        assert bstore._with_entity_range(q, [], _span(q), "robin", "fleet", timezone.utc) == []
    # 3. No entity named: nothing is added.
    q = "What happened yesterday with the car?"
    with bstore._write_lock:
        assert bstore._with_entity_range(q, [], _span(q), "robin", "fleet", timezone.utc) == []
    assert ids


def test_j_hidden_rows_are_never_added(tmp_path: Path) -> None:
    from recallkeeper_mcp.client_policy import FLEET_DEFAULT, install_policies

    from .test_ask_brief import RESTRICTED

    install_policies({"fleet": FLEET_DEFAULT, "restricted": RESTRICTED})
    store = MemoryStore(tmp_path / "h.db", bow())
    try:
        store.add_entity("Amos Reyes", "person", ["Amos"], "")
        _filled(store)
        hidden = put(store, "Amos takes a blood pressure pill every morning", (11, 17),
                     sensitivity="medical")
        own = store.remember("Amos called about the minivan brakes", "fact", "claude-code",
                             created_at=day(11, 17))
        q = "What did Amos say yesterday?"
        with store._write_lock:
            out = store._with_entity_range(q, [], _span(q), "claude-code", "restricted", timezone.utc)
        assert [r["id"] for r in out] == [own] and hidden not in {r["id"] for r in out}
    finally:
        store.close()


def test_j_date_tie_is_not_sure(bstore: MemoryStore) -> None:
    ids = _amos_store(bstore)
    q = "What did Amos say yesterday about the car?"
    items = [cand(bstore, ids["truck"], 0.71, "both"), cand(bstore, ids["brakes"], 0.58, "keyword")]
    out = answer(bstore, q, items, span=_span(q))
    assert out["confidence"] == "not sure"
    assert "Two notes from that time match the words of the question equally well." in out["why"]


def test_j_date_tie_counter_examples(bstore: MemoryStore) -> None:
    ids = _amos_store(bstore)
    # 1. The words tell the rows apart ("brakes" is only in one): no tie.
    q = "What did Amos say about the brakes yesterday?"
    items = [cand(bstore, ids["brakes"], 0.72, "both"), cand(bstore, ids["truck"], 0.60, "both")]
    out = answer(bstore, q, items, span=_span(q))
    assert out["confidence"] == "sure" and out["current"]["id"] == ids["brakes"]
    # 2. No question word in either row: the cosine rules decide, no tie.
    lone_a = put(bstore, "Picked up dry cleaning", (11, 17))
    lone_b = put(bstore, "Paid the landscaper", (11, 17))
    q = "What happened yesterday?"
    items = [cand(bstore, lone_a, 0.75, "both"), cand(bstore, lone_b, 0.55, "keyword")]
    assert answer(bstore, q, items, span=_span(q))["confidence"] == "sure"  # no tie forced
    # 3. One row only: no tie. R3-d2 (review K): the only question word in the row is
    # "Amos", a person named like a bot, so the "both" match is at most "fairly sure".
    q = "What did Amos say yesterday about the car?"
    items = [cand(bstore, ids["truck"], 0.72, "both")]
    assert answer(bstore, q, items, span=_span(q))["confidence"] == "fairly sure"


# ------------------------------------------------------------------ B43: "is it still true?"


def test_still_true_question_on_an_old_note_is_not_sure(bstore: MemoryStore) -> None:
    old = put(bstore, "Trash pickup is on Tuesday mornings", (2, 9), subject="trash")
    out = answer(bstore, "Is the trash still picked up on Tuesday mornings?",
                 [cand(bstore, old, 0.90, "both")])
    assert out["confidence"] == "not sure"
    assert out["why"] == "The question asks if this is still true, and this note is about 9 months old."


def test_still_true_counter_examples(bstore: MemoryStore) -> None:
    old = put(bstore, "Trash pickup is on Tuesday mornings", (2, 9), subject="trash")
    recent = put(bstore, "The garbage truck comes Thursdays", (10, 3))
    rule = put(bstore, "Trash goes out the night before pickup", (2, 9), kind="rule", bot="robin")
    # 1. The same old note without a currency word: the age cap only ("fairly sure").
    assert answer(bstore, "Is the trash picked up on Tuesday mornings?",
                  [cand(bstore, old, 0.90, "both")])["confidence"] == "fairly sure"
    # 2. A currency word with a recent note: unchanged.
    assert answer(bstore, "Is the garbage still picked up on Thursdays?",
                  [cand(bstore, recent, 0.90, "both")])["confidence"] == "sure"
    # 3. An old rule in the owner's words: rules are exempt, as for the age cap.
    assert answer(bstore, "Do we still put the trash out the night before?",
                  [cand(bstore, rule, 0.90, "both")])["confidence"] == "sure"


@pytest.mark.parametrize("q, yes", [
    ("Is the trash still on Tuesday?", True),
    ("Do we use Ace anymore?", True),
    ("Who is our plumber these days?", True),
    ("Is the pool open right now?", True),
    ("What is the still life painting called?", True),   # a known false alarm: only lowers
    ("Who is our plumber?", False),
    ("When was it installed?", False),
    ("Is the stillness of the lake nice?", False),
])
def test_asks_if_current(q: str, yes: bool) -> None:
    assert ask_mod.asks_if_current(q) is yes
