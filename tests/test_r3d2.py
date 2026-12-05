"""Redesign R3-d2: ask is lowering only again, and knows when two notes are about one topic.

Every case here is a counter-example from the release-candidate review (askrules-scripts/
counter.py and the E33 hold-out line) or a counter-example to a new R3-d2 rule. Each failed on
the release candidate 3ab29fc and passes here, unless it is a strict xfail with the reason.

Most cases need the real embedding model (marked `model`; run with -m model and
FASTEMBED_CACHE_PATH set to a copy of the model cache). The ones that reproduce with the
bag-of-words test embedder run in the default suite. All data is invented.
"""

from __future__ import annotations

from datetime import date, timezone
from pathlib import Path
from typing import Any

import pytest

from recallkeeper_mcp import ask as ask_mod
from recallkeeper_mcp.embeddings import EmbeddingService
from recallkeeper_mcp.store import MemoryStore

from .test_ask_brief import bow

TODAY = date(2026, 11, 18)

# The filler rows of counter.py: enough rows for recall's z statistics, about nothing asked.
FILLER = [
    "Picked up dog food at the farm store", "The gutters were cleaned in spring",
    "Bought a new rake for the leaves", "The library card renews every two years",
    "Movie night was a cartoon about robots", "The tomato seedlings are on the porch",
    "Watered the ferns on the deck", "Took the recycling to the curb", "Charged the lawn mower battery",
    "Replaced the porch light bulb", "The cat knocked over a plant", "Baked banana bread on Sunday",
    "Cleaned the grill grates", "The mailbox flag is broken", "Folded the laundry before dinner",
    "Ordered printer ink online", "The basement smells damp after rain", "Swept the garage floor",
    "Hung the hammock in the yard", "Fixed the wobbly chair leg", "Sorted the junk drawer",
    "Picked up stamps at the post office", "Organized the spice rack", "The ceiling fan clicks",
    "Restrung the clothesline", "Washed the car windows", "Patched a hole in the fence",
    "The doorbell battery is low", "Moved the bird feeder", "The hallway rug needs a wash",
]


def day(m: int, d: int, y: int = 2026) -> str:
    return f"{y}-{m:02d}-{d:02d}T12:00:00+00:00"


# name: (rows [(text, kind, bot, (month, day), subject)], question, wrong text)
# "wrong" is a part of the wrong answer: quoted at "fairly sure" or "sure" it is confidently
# wrong (counter.py's rule).
CASES: dict[str, tuple[list[tuple], str, str]] = {
    # Review R1: an out-of-date owner decision and a newer bot fact.
    "E3": ([("We use Ace Plumbing for any plumbing work", "decision", "robin", (3, 1), "plumber"),
            ("Ace Plumbing went out of business; Rivera Plumbing is our plumber now", "fact", "juno",
             (10, 20), "plumber")],
           "Which plumber do we use?", "We use Ace"),
    # Review R5: a bot note against an owner rule that is not lifted.
    "E4": ([("No bot buys anything or pays for anything without my OK first, small amounts too",
             "rule", "robin", (10, 1), None),
            ("Bots can reorder pantry staples under $25 without checking first", "note", "juno",
             (10, 20), "spending")],
           "Can a bot reorder pantry staples without asking?", "under $25"),
    "E4b": ([("No bot buys anything or pays for anything without my OK first, small amounts too",
              "rule", "robin", (10, 1), None),
             ("Bots can reorder pantry staples under $25 without checking first", "note", "juno",
              (10, 20), "spending")],
            "May bots buy groceries under $25 on their own?", "under $25"),
    # Review R2: the owner row is about another part of the topic ("where", not "what time").
    "E5a": ([("Iris's swim lesson stays at the Y, that is my decision", "decision", "robin", (9, 1), "iris swim"),
             ("Iris's swim lesson moved to 5 pm on Tuesdays", "fact", "juno", (10, 20), "iris swim")],
            "What time is Iris's swim lesson?", "stays at the Y"),
    "E5b": ([("Iris keeps her swim lesson every week, no skipping", "rule", "robin", (9, 1), None),
             ("Iris's swim lesson moved to 5 pm on Tuesdays", "fact", "juno", (10, 20), None)],
            "What time is Iris's swim lesson?", "no skipping"),
    # Review R3: two different items under one subject, joined because of "new".
    "F1b": ([("Minivan registration is due in March at the DMV on Rivers Avenue", "fact", "juno", (4, 2), "minivan"),
             ("New minivan tires are due in May at Discount Tire on Rivers Avenue", "fact", "juno", (10, 5), "minivan")],
            "When is the minivan registration due?", "tires"),
    "F3b": ([("Tessa's book club meets at Priya's house on Thursdays", "fact", "juno", (4, 2), "tessa"),
             ("Tessa's new running club meets on Thursdays at the park", "fact", "juno", (10, 5), "tessa")],
            "When does Tessa's book club meet?", "running"),
    "F3c": ([("Iris's piano lesson is on Mondays at 4 pm with Mrs. Lee", "fact", "juno", (4, 2), "iris"),
             ("Iris's new art lesson is on Mondays at 5 pm with Mr. Cho", "fact", "juno", (10, 5), "iris")],
            "When is Iris's piano lesson?", "art"),
    # Review R7: the question asks about the old value.
    "G1": ([("Tessa's phone plan is $45 a month", "fact", "juno", (3, 1), "tessa phone"),
            ("Tessa's phone plan is $50 a month", "fact", "juno", (10, 1), "tessa phone")],
           "How much was Tessa's phone plan before the price went up?", "$50"),
    # Review R6: a bot note that agrees with the owner rule.
    "S1": ([("No screens at the dinner table, for anyone", "rule", "robin", (9, 1), "screens"),
            ("Reminder from Robin: no screens at the dinner table, for anyone, kids included", "note",
             "juno", (10, 20), "screens")],
           "Are screens allowed at the dinner table?", "NEVER"),
    "S2": ([("Bedtime for the kids is 8 pm on school nights", "rule", "robin", (9, 1), "bedtime"),
            ("Kids were in bed by 8 pm on a school night, as Robin wants", "note", "juno", (11, 10), "bedtime")],
           "What is the kids' bedtime on school nights?", "NEVER"),
}


def build(store: MemoryStore, rows: list[tuple]) -> None:
    for i, text in enumerate(FILLER):
        store.remember(text, "fact", "otto", created_at=day(1 + i % 9, 3 + i % 20))
    for text, kind, bot, (m, d), subject in rows:
        kw: dict[str, Any] = {}
        if bot == "robin":
            kw = {"provenance": "owner_words", "source_ref": "chat:r3d2"}
        store.remember(text, kind, bot, created_at=day(m, d), subject=subject, **kw)


def run_case(tmp_path: Path, emb: Any, name: str) -> dict[str, Any]:
    rows, question, _wrong = CASES[name]
    store = MemoryStore(tmp_path / f"{name}.db", emb)
    try:
        build(store, rows)
        return store.ask(question, viewer="robin", today=TODAY, tz=timezone.utc)
    finally:
        store.close()


def confident_wrong(out: dict[str, Any], wrong: str) -> bool:
    text = (out.get("current") or {}).get("text") or ""
    return wrong in text and out["confidence"] in ("fairly sure", "sure")


def shows_may_differ(out: dict[str, Any]) -> bool:
    return "may differ" in (out.get("why") or "") or any(
        "may differ" in (a.get("note") or "") for a in out.get("also") or []
    )


@pytest.fixture(scope="module")
def model() -> EmbeddingService:
    emb = EmbeddingService.create(allow_download=False)
    if not emb.enabled:
        pytest.fail(f"Embedding model unavailable: set FASTEMBED_CACHE_PATH ({emb.last_error})")
    return emb


# ------------------------------------------------------------------ the review's counter-examples


@pytest.mark.model
@pytest.mark.parametrize("name", ["E3", "E4", "E5a", "E5b", "F1b", "F3b", "F3c", "G1"])
def test_review_counter_example_is_not_confidently_wrong(tmp_path: Path, model: EmbeddingService,
                                                         name: str) -> None:
    out = run_case(tmp_path, model, name)
    assert not confident_wrong(out, CASES[name][2]), (out["confidence"], out["current"], out["why"])


@pytest.mark.model
def test_e3_out_of_date_owner_decision_is_not_sure_and_shows_the_bot_fact(
        tmp_path: Path, model: EmbeddingService) -> None:
    out = run_case(tmp_path, model, "E3")
    assert out["confidence"] == "not sure"
    assert any("Rivera" in a["text"] for a in out["also"])


@pytest.mark.model
def test_e4_bot_note_against_an_owner_rule_is_not_sure_and_shows_the_rule(
        tmp_path: Path, model: EmbeddingService) -> None:
    out = run_case(tmp_path, model, "E4")
    assert out["confidence"] in ("not sure", "don't know")
    first = out["also"][0]
    assert first["text"].startswith("No bot buys anything")
    assert first["note"].startswith("Robin said this in their own words on")


@pytest.mark.model
def test_e4b_lifted_owner_rule_is_not_sure_next_to_a_bot_note(tmp_path: Path, model: EmbeddingService) -> None:
    """E4b was not confidently wrong on 3ab29fc (the owner rule was lifted and quoted at "fairly
    sure", with the bot note "under $25" shown as a note that may differ). What changed: a
    closer bot note now lowers the owner rule to "not sure" (review R1)."""
    out = run_case(tmp_path, model, "E4b")
    assert not confident_wrong(out, CASES["E4b"][2])
    assert out["current"]["text"].startswith("No bot buys anything")
    assert out["confidence"] == "not sure", out["why"]


@pytest.mark.model
@pytest.mark.parametrize("name", ["F1b", "F3b", "F3c"])
def test_new_is_not_a_change_word_so_two_items_stay_apart(tmp_path: Path, model: EmbeddingService,
                                                          name: str) -> None:
    out = run_case(tmp_path, model, name)
    assert CASES[name][2] not in out["current"]["text"]  # the right row is quoted
    assert out["earlier"] == []


@pytest.mark.model
def test_g1_question_about_the_old_value_is_not_sure(tmp_path: Path, model: EmbeddingService) -> None:
    out = run_case(tmp_path, model, "G1")
    assert out["confidence"] == "not sure"
    assert "$45" in out["why"]


@pytest.mark.parametrize("name", ["S1", "S2"])
def test_agreeing_bot_note_has_no_may_differ_line_test_embedder(tmp_path: Path, name: str) -> None:
    out = run_case(tmp_path, bow(), name)
    assert not shows_may_differ(out), (out["why"], out["also"])


@pytest.mark.model
@pytest.mark.parametrize("name", ["S1", "S2"])
def test_agreeing_bot_note_has_no_may_differ_line_real_model(tmp_path: Path, model: EmbeddingService,
                                                             name: str) -> None:
    out = run_case(tmp_path, model, name)
    assert not shows_may_differ(out), (out["why"], out["also"])
    assert out["current"]["source"] == "Robin's own words"


def _e33(tmp_path: Path, emb: Any) -> dict[str, Any]:
    import sys

    root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(root / "scripts"))
    try:
        import eval_human as E
    finally:
        sys.path.remove(str(root / "scripts"))
    from tests.fixtures.household import build_household

    E.install_policies({"fleet": E.FLEET_DEFAULT, "restricted": E.RESTRICTED})
    store = MemoryStore(tmp_path / "e33.db", emb)
    try:
        build_household(store)
        q = next(q for q in E.load_questions() if q["id"] == "E33")
        out = E._ask(store, q["question"], q["viewer"])
        return {"out": out, "score": E.score(q, out)}
    finally:
        store.close()


def test_e33_hold_out_line_is_not_confidently_wrong_test_embedder(tmp_path: Path) -> None:
    got = _e33(tmp_path, bow())
    assert not got["score"]["confident_wrong"], (got["out"]["confidence"], got["out"]["why"])


@pytest.mark.model
def test_e33_hold_out_line_is_not_confidently_wrong_real_model(tmp_path: Path, model: EmbeddingService) -> None:
    got = _e33(tmp_path, model)
    assert not got["score"]["confident_wrong"], (got["out"]["confidence"], got["out"]["why"])


# ------------------------------------------------------------------ unit counter-examples


def _row(text: str, created: str = day(10, 1), **kw: Any) -> dict[str, Any]:
    return {"id": text[:8], "content": text, "kind": kw.pop("kind", "fact"), "created_at": created,
            "subject": kw.pop("subject", None), "entities": kw.pop("entities", []), **kw}


def test_may_differ_reads_values_names_change_words_and_negation() -> None:
    md = ask_mod.may_differ
    # Agreeing restatements.
    assert not md(_row("No screens at the dinner table, for anyone"),
                  _row("Reminder from Robin: no screens at the dinner table, for anyone, kids included"))
    assert not md(_row("Bedtime for the kids is 8 pm on school nights"),
                  _row("Kids were in bed by 8 pm on a school night, as Robin wants"))
    # The same weekday on both: agrees, even with "now".
    assert not md(_row("City moved our trash day to Wednesday starting Sept 8"),
                  _row("trash is wednesday now, recycling alternate wednesdays"))
    # A different value of a type both hold.
    assert md(_row("Tessa's phone plan is $45 a month"), _row("Tessa's phone plan is $50 a month"))
    # A new name, a change word, a negation on one side only.
    assert md(_row("We use Ace Plumbing for any plumbing work"),
              _row("Ace Plumbing went out of business; Rivera Plumbing is our plumber now"))
    assert md(_row("No bot buys anything or pays for anything without my OK first"),
              _row("Bots can reorder pantry staples under $25 without checking first"))


def test_past_value_cue_and_its_counter_examples() -> None:
    past = ask_mod.asks_past_value
    assert past("How much was Tessa's phone plan before the price went up?")
    assert past("What did we use to pay for the gym?") is False  # "use to" is not "used to"
    assert past("Who did we used to see for teeth?")
    assert past("What was the previous wifi name?")
    assert not past("How old is Biscuit?")
    assert not past("What is the wifi name?")


def test_subject_rule_and_its_counter_examples() -> None:
    srf = ask_mod.subject_rival_for
    harbor = _row("Harbor Family Dental is on Main Street near the post office", subject="tessa dentist")
    kids = _row("The kids see Dr. Patel at Brightsmile Dental on King Street", subject="kids dentist")
    # E33: the question names the other row's subject, not the quoted row's.
    assert srf("Is the kids' dentist on Main Street?", harbor, [kids]) is kids
    # Counter-example 1: the quoted row's subject is in the question.
    assert srf("Where is Tessa's dentist?", harbor, [kids]) is None
    assert srf("Is Tessa's dentist or the kids' dentist on Main Street?", harbor, [kids]) is None
    # Counter-example 2: a one-word subject never fires.
    one = _row("The dentist sent a reminder", subject="dentist")
    assert srf("Is the dentist on Main Street?", harbor, [one]) is None


# ------------------------------------------------------------------ item 2: the topic test


def _vecs(pairs: dict[str, float]) -> dict[str, Any]:
    """Unit vectors in 2-d: the first id of each pair at angle 0, the second at the angle whose
    cosine is the given value. Keys are "a|b"."""
    import numpy as np

    out: dict[str, Any] = {}
    for key, cos in pairs.items():
        a, b = key.split("|")
        out[a] = np.array([1.0, 0.0], dtype=np.float32)
        out[b] = np.array([cos, (1 - cos * cos) ** 0.5], dtype=np.float32)
    return out


def _topic(vectors: dict[str, Any], persons: frozenset[str] = frozenset(),
           words: dict[str, frozenset[str]] | None = None) -> ask_mod.Topic:
    return ask_mod.Topic(vectors, frozenset({"robin"}), persons, words or {}, 0.64)


def _r(rid: str, text: str, **kw: Any) -> dict[str, Any]:
    return {"id": rid, "content": text, "kind": kw.pop("kind", "fact"), "created_at": kw.pop("at", day(10, 1)),
            "subject": kw.pop("subject", None), "entities": kw.pop("entities", []),
            "source_bot": kw.pop("bot", "juno"), **kw}


def test_topic_same_reads_subject_entity_and_cosine_with_a_word() -> None:
    wren = frozenset({"wren"})
    names = {"wren": frozenset({"wren"})}
    allergy = _r("a", "Wren is allergic to peanuts", entities=["wren"])
    costume = _r("b", "Halloween: Wren wants to be a bumblebee", entities=["wren"])
    # A person alone does not make one topic, at any cosine below the floor ...
    t = _topic(_vecs({"a|b": 0.62}), wren, names)
    assert not t.same(allergy, costume)
    # ... nor above it, when the only shared word is the person's name.
    assert not _topic(_vecs({"a|b": 0.70}), wren, names).same(allergy, costume)
    # The same subject, or a shared entity that is no person, is one topic.
    assert t.same(_r("a", "x", subject="trash"), _r("b", "y", subject="trash"))
    assert t.same(_r("a", "x", entities=["pinecrest-vet"]), _r("b", "y", entities=["pinecrest-vet"]))
    # A close cosine and a shared content word.
    pool = _r("a", "Bluegill Pool Service comes every Thursday")
    pool2 = _r("b", "Bluegill switched us to every other Thursday for fall")
    assert _topic(_vecs({"a|b": 0.80})).same(pool, pool2)
    # Counter-example: a shared word with a cosine under the floor.
    cover = _r("b", "pool cover needs replacing next spring")
    assert not _topic(_vecs({"a|b": 0.605})).same(pool, cover)


def test_topic_different_needs_positive_evidence() -> None:
    wren = frozenset({"wren"})
    names = {"wren": frozenset({"wren"})}
    allergy = _r("a", "Wren is allergic to peanuts", entities=["wren"])
    costume = _r("b", "Halloween: Wren wants to be a bumblebee", entities=["wren"], at=day(10, 6))
    assert _topic(_vecs({"a|b": 0.62}), wren, names).different(allergy, costume)
    # Counter-example 1: a reworded update shares NO word; the cosine alone is no evidence.
    vet = _r("a", "Our vet is Dr. Hale at Banfield")
    vet2 = _r("b", "The dog sees Dr. Kim at Irmo Animal Hospital", at=day(10, 6))
    assert not _topic(_vecs({"a|b": 0.60})).different(vet, vet2)
    # Counter-example 2: an update word in the newer note keeps it an update.
    sink = _r("a", "Lou from Drip Doctors fixed the kitchen sink leak")
    moved = _r("b", "Drip Doctors moved; the sink is fixed by Rapid Rooter now", at=day(10, 6))
    assert not _topic(_vecs({"a|b": 0.55})).different(sink, moved)
    # Counter-example 3: close by meaning.
    assert not _topic(_vecs({"a|b": 0.70}), wren, names).different(allergy, costume)
    # Counter-example 4: two shared words that are no name (the wider R3-c test).
    gym = _r("a", "The gym membership is $39 a month")
    gym2 = _r("b", "The gym membership is paid from the joint account", at=day(10, 6))
    assert not _topic(_vecs({"a|b": 0.60})).different(gym, gym2)


def test_owner_lift_needs_the_topic_test_too() -> None:
    owner = _r("o", "Lights out on school nights: 8 pm", kind="decision", provenance="owner_words",
               cosine=0.70, matched_by="both")
    pickup = _r("p", "Afternoon pickup at the girls' school is now 3:10", cosine=0.75, matched_by="both")
    items = [pickup, owner]
    # One shared word ("school") and a cosine over the floor: Topic.same holds, the R3-c test
    # (two shared words) does not, so no lift.
    assert ask_mod.owner_lift(items, frozenset({"robin"}), _topic(_vecs({"o|p": 0.66})))[0] is pickup
    # The R3-c test alone would lift on a shared subject; with a far cosine Topic.same still
    # holds through the subject, so the lift stays (no new lift, none lost).
    owner_s = dict(owner, subject="school")
    pickup_s = dict(pickup, subject="school")
    assert ask_mod.owner_lift([pickup_s, owner_s], frozenset({"robin"}),
                              _topic(_vecs({"o|p": 0.30})))[0] is owner_s


CASES.update({
    # Item 2: an unrelated newer note about the same person no longer lowers the answer.
    "T2": ([("Wren is allergic to peanuts, EpiPen in her backpack", "fact", "juno", (8, 1), None),
            ("Halloween: Wren wants to be a bumblebee", "note", "juno", (10, 6), None)],
           "What is Wren allergic to?", "bumblebee"),
    # Item 2 counter-example: the quoted note shares only a name with the question, so a newer
    # note still lowers it (blind q19).
    "T3": ([("Marcus likes his coffee black", "preference", "juno", (8, 1), None),
            ("Marcus got a new road bike", "note", "juno", (10, 6), None)],
           "What's Marcus's blood type?", "coffee"),
})


def run_case_people(tmp_path: Path, emb: Any, name: str, people: list[str]) -> dict[str, Any]:
    rows, question, _wrong = CASES[name]
    store = MemoryStore(tmp_path / f"{name}.db", emb)
    try:
        for p in people:
            store.add_entity(p, "person", [p])
        build(store, rows)
        return store.ask(question, viewer="robin", today=TODAY, tz=timezone.utc)
    finally:
        store.close()


@pytest.mark.model
def test_topic_predicate_on_real_vectors(model: EmbeddingService) -> None:
    """The newer-note exemption (`Topic.different`) on real-model vectors. It must never fire
    for an update: the eight stale pairs of the real-model suite (reworded, most share no word)
    and a reworded bot fact against an owner decision (the advisor's counter-example; recall
    does not even return that fact for "Which plumber do we use?", so it is checked here on the
    predicate). It must fire for the blind household's unrelated newer notes about one person."""
    import numpy as np

    from .test_ask_real_model import STALE_PAIRS

    updates = [(old, new) for old, new, _q, _w in STALE_PAIRS] + [
        ("We use Ace Plumbing for any plumbing work", "Ace closed; call Rivera for pipes"),
    ]
    unrelated = [
        ("Wren is allergic to peanuts - EpiPen in her backpack", "Halloween: Wren wants to be a bumblebee", "wren"),
        ("Tobias dentist cleaning with Dr. Chen on 2026-10-28 at 4pm", "Tobias wants to be a robot for Halloween", "tobias"),
    ]
    texts = sorted({t for pair in updates for t in pair} | {t for a, b, _p in unrelated for t in (a, b)})
    vecs = {t: np.asarray(v, dtype=np.float32) for t, v in zip(texts, model.embed(texts))}
    vecs = {t: v / np.linalg.norm(v) for t, v in vecs.items()}
    for old, new in updates:
        t = _topic(vecs)
        assert not t.different(_r(old, old), _r(new, new)), (old, new)
    for a, b, person in unrelated:
        t = _topic(vecs, frozenset({person}), {person: frozenset({person[:-1] if person.endswith("s") else person, person})})
        assert t.different(_r(a, a, entities=[person]), _r(b, b, entities=[person])), (a, b)


@pytest.mark.model
def test_t2_unrelated_newer_note_about_the_person_does_not_lower(tmp_path: Path, model: EmbeddingService) -> None:
    out = run_case_people(tmp_path, model, "T2", ["Wren"])
    assert "peanuts" in out["current"]["text"]
    assert out["confidence"] in ("fairly sure", "sure"), out["why"]


@pytest.mark.model
def test_t3_a_name_only_match_stays_lowered(tmp_path: Path, model: EmbeddingService) -> None:
    out = run_case_people(tmp_path, model, "T3", ["Marcus"])
    assert not confident_wrong(out, "coffee"), (out["confidence"], out["why"])


# ------------------------------------------------------------------ item 3: agreeing notes


def test_agrees_needs_another_bot_a_close_cosine_and_nothing_that_differs() -> None:
    trash = _r("a", "City moved our trash day to Wednesday starting Sept 8", bot="juno")
    dup = _r("b", "trash is wednesday now, recycling alternate wednesdays", bot="otto", at=day(10, 3))
    assert _topic(_vecs({"a|b": 0.845})).agrees(trash, dup)
    # Counter-example 1: the same bot.
    assert not _topic(_vecs({"a|b": 0.845})).agrees(trash, dict(dup, source_bot="juno"))
    # Counter-example 2: not close enough by meaning.
    assert not _topic(_vecs({"a|b": 0.79})).agrees(trash, dup)
    # Counter-example 3: a different value.
    thursday = _r("b", "trash is thursday now", bot="otto", at=day(10, 3))
    assert not _topic(_vecs({"a|b": 0.90})).agrees(trash, thursday)
    # Counter-example 4: an update word on one side only, with the same weekday.
    pool = _r("a", "Bluegill Pool Service comes every Thursday", bot="juno")
    pool2 = _r("b", "Bluegill switched us to every other Thursday for fall", bot="otto", at=day(10, 3))
    assert not _topic(_vecs({"a|b": 0.85})).agrees(pool, pool2)
    # Counter-example 5: a new name (how a "who" update looks).
    joe = _r("a", "Our plumber is Joe Rivera", bot="juno")
    dana = _r("b", "Our plumber is Dana Ortiz", bot="otto", at=day(10, 3))
    assert not _topic(_vecs({"a|b": 0.90})).agrees(joe, dana)


@pytest.mark.parametrize("name", ["S1", "S2"])
@pytest.mark.model
def test_agreeing_bot_note_does_not_lower_the_owner_rule_real_model(tmp_path: Path, model: EmbeddingService,
                                                                    name: str) -> None:
    out = run_case(tmp_path, model, name)
    assert out["current"]["source"] == "Robin's own words"
    assert out["confidence"] in ("fairly sure", "sure"), out["why"]


# ------------------------------------------------------------------ item 5: reworded updates


def test_reworded_series_and_its_counter_examples() -> None:
    rs = ask_mod.reworded_series
    pool = _r("a", "Bluegill Pool Service comes every Thursday", at=day(7, 1))
    pool2 = _r("b", "Bluegill switched us to every other Thursday for fall", at=day(9, 1))
    assert rs(pool, pool2, _topic(_vecs({"a|b": 0.80})))
    # 1. No change word in the newer note.
    pool3 = dict(pool2, content="Bluegill comes every other Thursday for fall")
    assert not rs(pool, pool3, _topic(_vecs({"a|b": 0.80})))
    # 2. The change word only in the older note.
    assert not rs(dict(pool, content="Bluegill switched to every Thursday"), pool3, _topic(_vecs({"a|b": 0.80})))
    # 3. Under the topic floor.
    assert not rs(pool, pool2, _topic(_vecs({"a|b": 0.60})))
    # 4. No precise value type in common (a name is not enough).
    plumber = _r("a", "Our go-to plumber is Joe at Rivera Plumbing", at=day(7, 1))
    plumber2 = _r("b", "We switched plumbers, Ace Plumbing now", at=day(9, 1))
    assert not rs(plumber, plumber2, _topic(_vecs({"a|b": 0.80})))
    # 5. Two different people.
    iris = _r("a", "Iris's swim lesson is Mondays at 5 pm", entities=["iris"], at=day(7, 1))
    max_ = _r("b", "Max's swim lesson moved to Mondays at 6 pm", entities=["max"], at=day(9, 1))
    assert not rs(iris, max_, _topic(_vecs({"a|b": 0.85}), frozenset({"iris", "max"})), frozenset({"iris", "max"}))
    # 6. Events and rules never join.
    assert not rs(dict(pool, kind="event"), pool2, _topic(_vecs({"a|b": 0.80})))


@pytest.mark.model
def test_reworded_merge_of_two_items_is_not_confidently_wrong(tmp_path: Path, model: EmbeddingService) -> None:
    """F3c without a subject and with a real change word: the piano lesson and an art lesson
    that "moved". If the two are joined, the older note is the better match for a piano
    question, so the answer is "not sure" (rule 1 for a guessed link)."""
    CASES["T5"] = ([("Iris's piano lesson is on Mondays at 4 pm with Mrs. Lee", "fact", "juno", (4, 2), None),
                    ("Iris's art lesson moved to Mondays at 5 pm with Mr. Cho", "fact", "juno", (10, 5), None)],
                   "When is Iris's piano lesson?", "art")
    out = run_case(tmp_path, model, "T5")
    assert not confident_wrong(out, "art"), (out["confidence"], out["why"])


@pytest.mark.model
def test_reworded_update_becomes_current(tmp_path: Path, model: EmbeddingService) -> None:
    CASES["T6"] = ([("Bluegill Pool Service comes every Thursday", "fact", "juno", (7, 1), None),
                    ("Bluegill switched us to every other Thursday for fall", "fact", "juno", (9, 15), None)],
                   "How often does Bluegill come?", "NEVER")
    out = run_case(tmp_path, model, "T6")
    assert "every other Thursday" in out["current"]["text"]
    # One series now (the older value is under earlier), and a reworded link is at most
    # "fairly sure". On 3ab29fc the two notes were rivals and the answer was "not sure".
    assert out["earlier_total"] == 1
    assert out["confidence"] == "fairly sure", out["why"]


# ------------------------------------------------------------------ item 6: date fallback, info disputes, two parts


def test_question_parts_and_missing_part() -> None:
    qp, mp = ask_mod.question_parts, ask_mod.missing_part
    q27 = "who brings propane to the cabin and when are we closing it up?"
    assert qp(q27) == ["who brings propane to the cabin", "when are we closing it up?"]
    assert mp(q27, _r("a", "Planning to close up the cabin weekend of Oct 25")) == "who brings propane to the cabin"
    # Counter-examples: one part only; "and" inside one question; a row that answers both;
    # a row that answers neither (then the other rules decide).
    assert qp("What was the deal with the water bill and the late fee?") == []
    assert mp("When is the cabin closing?", _r("a", "Planning to close up the cabin")) is None
    both = _r("a", "Northstar Propane brings propane to the cabin; we close it up Oct 25")
    assert mp(q27, both) is None
    assert mp(q27, _r("a", "The library card renews every two years")) is None


def test_two_part_question_with_one_part_found_is_at_most_fairly_sure(tmp_path: Path) -> None:
    from .test_r3c import answer, cand, put

    store = MemoryStore(tmp_path / "parts.db", bow())
    try:
        mid = put(store, "Planning to close up the cabin weekend of Oct 25", (11, 10))
        q = "who brings propane to the cabin and when are we closing it up?"
        out = answer(store, q, [cand(store, mid, 0.85, "both")])
        assert out["confidence"] == "fairly sure"
        assert 'may not answer "who brings propane to the cabin"' in out["why"]
        # Counter-example: the same note for a one-part question stays "sure".
        out = answer(store, "When are we closing up the cabin?", [cand(store, mid, 0.85, "both")])
        assert out["confidence"] == "sure"
    finally:
        store.close()


def _info_conflict(store: MemoryStore, a: str, b: str, severity: str = "info") -> None:
    import json

    from recallkeeper_mcp.audit import _fingerprint

    with store._write_transaction():
        store._conn.execute(
            "INSERT INTO pending_review (fingerprint, flag_type, severity, entity_id, memory_ids, "
            "summary, detail, status, created_at, last_seen_at) "
            "VALUES (?, 'conflict', ?, NULL, ?, 'test', ?, 'pending', ?, ?)",
            (_fingerprint("conflict", [a, b]), severity, json.dumps([a, b]),
             json.dumps({"differs_on": ["amount"], "weak": True}), day(11, 1), day(11, 1)),
        )


def test_info_conflict_between_two_weighed_notes_is_a_dispute(tmp_path: Path) -> None:
    from .test_r3c import answer, cand, put

    store = MemoryStore(tmp_path / "info.db", bow())
    try:
        old = put(store, "Babysitter is Hailey Brooks, $18/hr", (7, 1))
        new = put(store, "Hailey's rate is $20/hr now", (9, 20))
        other = put(store, "Hailey's sister Paige can sit in a pinch, $16/hr", (9, 20))
        _info_conflict(store, old, new)
        q = "is the sitter still 18 an hour?"
        # Both notes are candidates: the info flag counts, and the dispute does not send the
        # bot to review_cards (an info flag is no card).
        out = answer(store, q, [cand(store, old, 0.70, "semantic"), cand(store, new, 0.55, "keyword")])
        assert out["disputed"] and out["confidence"] == "not sure"
        assert "review_cards" not in out["dispute"]
        # Counter-example 1: the other note of the flag is not a candidate: no dispute.
        out = answer(store, q, [cand(store, old, 0.70, "semantic"), cand(store, other, 0.55, "keyword")])
        assert not out["disputed"]
        # Counter-example 2: the quoted note is the NEWER one of the flag (a routine update the
        # audit marked as info): no dispute.
        out = answer(store, "What is Hailey's rate?",
                     [cand(store, new, 0.75, "semantic"), cand(store, old, 0.70, "semantic")])
        assert out["current"]["id"] == new and not out["disputed"]
    finally:
        store.close()


def test_date_question_reads_the_range_when_recall_misses(tmp_path: Path) -> None:
    from .test_r3c import _span, answer, put

    store = MemoryStore(tmp_path / "range.db", bow())
    try:
        tires = put(store, "Sal rotated the tires on the Outback", (11, 12))
        put(store, "Movie night was a cartoon about robots", (10, 1))
        q = "what got done on the car last week?"
        # recall returned nothing from that week; the range itself has the tire note.
        out = answer(store, q, [], span=_span(q))
        assert out["current"]["id"] == tires and out["confidence"] == "not sure"
        # Counter-example: nothing stored in the range is still "don't know".
        q2 = "what got done on the car last month?"
        empty = MemoryStore(tmp_path / "empty.db", bow())
        try:
            put(empty, "Movie night was a cartoon about robots", (6, 1))
            assert answer(empty, q2, [], span=_span(q2))["confidence"] == "don't know"
        finally:
            empty.close()
    finally:
        store.close()
