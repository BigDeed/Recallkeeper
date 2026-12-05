"""The owner's answers (ask.py rule 15): check before asking, and the newest answer wins.

A bot that asked the owner something saves the reply with the tag owner-answer (or writes it
in the owner's own words). ask then quotes the owner's newest answer to that question as
"sure" with answered true, ahead of older notes on the same topic and of answers to other
questions saved at the same time. Every name and value here is invented.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from recallkeeper_mcp.ask import ANSWER_TAG, is_owner_answer
from recallkeeper_mcp.embeddings import EmbeddingService
from recallkeeper_mcp.server import server_instructions
from recallkeeper_mcp.store import MemoryStore

from .test_audit import BowEmbeddings

TODAY = date(2026, 12, 3)
QUESTION = "Robin held which titles at Riverside Outfitters store 12 in Millbrook?"
ANSWER = (
    "At Riverside Outfitters store 12 in Millbrook, Robin held both titles: "
    "shift lead and floor manager."
)


def at(month: int, day: int, second: int = 0) -> str:
    return f"2026-{month:02d}-{day:02d}T15:00:{second:02d}+00:00"


@pytest.fixture
def bstore(tmp_path: Path) -> MemoryStore:
    mem = MemoryStore(tmp_path / "answers.db", BowEmbeddings(model_name="bow", enabled=True, _model=None))
    yield mem
    mem.close()


@pytest.fixture
def off_store(tmp_path: Path) -> MemoryStore:
    mem = MemoryStore(
        tmp_path / "answers-off.db", EmbeddingService(model_name="disabled", enabled=False, _model=None)
    )
    yield mem
    mem.close()


def old_timeline(store: MemoryStore) -> None:
    """Older notes on the topic that never settled the question."""
    store.remember(
        "Robin's work timeline: Corner Grocer 2007-2010, Fieldstone Electronics 2010-2016, "
        "Riverside Outfitters store 12 in Millbrook 2016-2024 as floor manager, then Harbor Goods.",
        "fact", "juno", created_at=at(10, 20),
    )
    store.remember(
        "Robin's work timeline (updated): Corner Grocer 2007-2010, Fieldstone Electronics "
        "2010-2016, Riverside Outfitters store 12 Millbrook 2016-2024, floor manager (maybe "
        "acting), then Harbor Goods.",
        "fact", "juno", created_at=at(11, 11),
    )


def save_answers(store: MemoryStore, first: str = ANSWER, tag: str = ANSWER_TAG) -> str:
    """Three answers saved together, one broad subject, a second apart (the reported case)."""
    ids = []
    for n, text in enumerate([
        first,
        "Robin has used both assigned and tracked training in the Skillpath learning system.",
        "Robin's title at Fieldstone Electronics was shift lead.",
    ]):
        ids.append(store.remember(
            text, "fact", "abacus", tags=[tag], subject="work history", created_at=at(12, 3, n),
        ))
    return ids[0]


def test_saved_answer_is_sure_although_sibling_answers_are_newer(bstore: MemoryStore) -> None:
    """The reported case, invented: an old note on the topic, then the owner's answer saved
    with two answers to other questions under one subject. Before rule 15 the sibling answers
    counted as "a newer note about the same thing" and the answer was "not sure"."""
    old_timeline(bstore)
    answer_id = save_answers(bstore)
    out = bstore.ask(QUESTION, today=TODAY)
    assert out["current"]["id"] == answer_id
    assert out["confidence"] == "sure" and out["answered"] is True
    assert out["why"] == "It is Robin's own answer, and the newest one found to this question."


def test_newest_answer_wins_over_an_older_answer_and_older_notes(bstore: MemoryStore) -> None:
    old_timeline(bstore)
    older = bstore.remember(
        "At Riverside Outfitters store 12 in Millbrook, Robin held the title of acting store "
        "manager.",
        "fact", "otto", tags=[ANSWER_TAG], created_at=at(11, 20),
    )
    newer = bstore.remember(ANSWER, "fact", "abacus", tags=[ANSWER_TAG], created_at=at(12, 3))
    out = bstore.ask(QUESTION, today=TODAY)
    assert out["current"]["id"] == newer and out["current"]["id"] != older
    assert out["confidence"] == "sure" and out["answered"] is True
    assert "acting" not in out["answer"].split("Earlier:")[0]


def test_an_answer_to_a_sibling_question_never_takes_over(bstore: MemoryStore) -> None:
    """The sibling answer is newer and shares the subject, but the question names one store."""
    old_timeline(bstore)
    answer_id = save_answers(bstore)
    out = bstore.ask("Robin's title at Fieldstone Electronics?", today=TODAY)
    assert out["current"]["id"] != answer_id
    assert "Fieldstone Electronics was shift lead" in out["answer"]
    out = bstore.ask(QUESTION, today=TODAY)
    assert out["current"]["id"] == answer_id


def test_the_owners_own_words_count_as_an_answer(bstore: MemoryStore) -> None:
    old_timeline(bstore)
    mine = bstore.remember(ANSWER, "fact", "robin", provenance="owner_words", source_ref="chat:1",
                           created_at=at(12, 3))
    out = bstore.ask(QUESTION, today=TODAY)
    assert out["current"]["id"] == mine and out["answered"] is True
    assert out["source"] == "Robin's own words"


def test_the_older_tag_name_and_any_case_count(bstore: MemoryStore) -> None:
    old_timeline(bstore)
    answer_id = save_answers(bstore, tag="Settled-Answer")
    out = bstore.ask(QUESTION, today=TODAY)
    assert out["current"]["id"] == answer_id and out["answered"] is True


@pytest.mark.parametrize("subject", [None, "riverside titles"])
def test_a_newer_bot_note_on_the_same_thing_still_lowers(tmp_path: Path, subject: str | None) -> None:
    """Newest answer wins over OLDER notes only. A newer note about the same item may be an
    update: the answer is not "answered" and is "not sure". With a shared subject the newer
    note joins the answer's series and is the current value; without one it is shown first
    under also."""
    store = MemoryStore(tmp_path / "newer.db", BowEmbeddings(model_name="bow", enabled=True, _model=None))
    try:
        answer_id = store.remember(ANSWER, "fact", "abacus", tags=[ANSWER_TAG], subject=subject,
                                   created_at=at(11, 20))
        newer = store.remember(
            "Riverside Outfitters store 12 in Millbrook: Robin's titles changed, now district "
            "manager.",
            "fact", "juno", subject=subject, created_at=at(12, 1),
        )
        out = store.ask(QUESTION, today=TODAY)
        assert out["confidence"] == "not sure" and out["answered"] is False
        if subject is None:
            assert out["current"]["id"] == answer_id
            assert "district manager" in out["also"][0]["text"]
        else:
            assert out["current"]["id"] == newer and "Earlier:" in out["answer"]
    finally:
        store.close()


def test_an_answer_on_another_matter_is_not_lifted(bstore: MemoryStore) -> None:
    """An answer that shares one word with the question does not go above the note that
    names more of it."""
    pickup = bstore.remember("School pickup time is 3:15 at the side gate", "fact", "juno",
                             created_at=at(11, 1))
    bstore.remember("Robin said lights out at 8 on school nights", "fact", "abacus",
                    tags=[ANSWER_TAG], created_at=at(12, 1))
    out = bstore.ask("What time is school pickup?", today=TODAY)
    assert out["current"]["id"] == pickup and out["answered"] is False


def test_words_only_is_never_answered(off_store: MemoryStore) -> None:
    """With search by meaning off a match by words is a guess: no answer is "answered"."""
    old_timeline(off_store)
    save_answers(off_store)
    out = off_store.ask(QUESTION, today=TODAY)
    assert out["answered"] is False and out["confidence"] == "not sure"


def test_nothing_found_is_not_answered(bstore: MemoryStore) -> None:
    out = bstore.ask("zebra telescope", today=TODAY)
    assert out["confidence"] == "don't know" and out["answered"] is False


def test_is_owner_answer() -> None:
    assert is_owner_answer({"tags": ["owner-answer"], "provenance": "bot_inferred"})
    assert is_owner_answer({"tags": [" Settled-Answer "]})
    assert is_owner_answer({"kind": "fact", "provenance": "owner_words"})
    assert is_owner_answer({"kind": "preference", "provenance": "owner_words"})
    # The owner's rules and decisions keep their own path (owner_lift, owner_updates.py).
    assert not is_owner_answer({"kind": "rule", "provenance": "owner_words"})
    assert not is_owner_answer({"kind": "decision", "provenance": "owner_words"})
    assert not is_owner_answer({"kind": "fact", "provenance": "bot_inferred", "tags": ["answer"]})


def test_instructions_say_check_first_and_tag_the_answer() -> None:
    text = server_instructions()
    assert "Call ask with the question first. If answered is true, use that answer and do not ask." in text
    assert f"Then save the answer with the tag {ANSWER_TAG}." in text
