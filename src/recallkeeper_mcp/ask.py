"""ask and brief: an answer in one sentence, and a catch-up at the start of a chat.

Neither tool uses a language model or the network. Every string is either copied from a stored
memory or written here from fixed words.

ask(question)
  1. Candidates come from recall only, with the caller's visibility (R3-d2: when a date
     phrase leaves none of them, the range itself is read with store.rows_in_range). recall is the one search
     path. Without a date phrase recall returns limit * CANDIDATE_FACTOR rows. With one, the
     phrase is taken out of the text sent to recall and recall returns DATE_POOL rows, because
     the date filter runs after recall. A date phrase whose other words ask for nothing in
     particular (cues.generic_rest) reads the range directly (store.rows_in_range). A date
     phrase with exactly one non-common entity also reads that entity's rows in the range
     (store._with_entity_range, R3-c J).
  2. Cues (cues.py). A date phrase keeps only candidates whose day is in the range: the date
     written in the memory's text (or set by its writer), else the day it was written in the
     server's local time zone. One clock: "today" is the local date too. The rows left are
     put in `date_order`, which uses only what each visible row gives on its own. Without a
     date phrase, `meaning_order` puts the rows that passed recall's semantic floor first, by
     cosine (R3-c).
  3. Entity boost. When exactly one entity that is not common (see `common_entities`) is named
     in the question and the caller passed no entity, rows linked to it move up, but only
     inside recall's first BOOST_BAND rows. A row outside that band is never lifted. Then,
     without a date phrase, an owner rule or decision about the same thing close to the top
     goes first (`owner_lift`, R3-c).
  4. Series. Candidates that are the same item form one series (see `same_series`, and
     `changed_value_series` for a reworded note with a changed value). The newest member is
     `current`; the others are `earlier`. Only plain facts and notes form a series.
  5. The top series is the one with the best ranked member. `answer` is one sentence that
     quotes its current memory and says who wrote it and when.
  6. Confidence: `_confidence` on the quoted memory (a match by words only, or by meaning
     only below the hard floor, is at most "not sure"), then the rules of
     `decide_confidence`, which only lower it (R3-d2: the R3-c raises are gone). A bot note
     that may differ from the owner's own rule is shown with "A bot noted on <date> that it
     may differ.". Whether two notes are about one topic is `Topic` (R3-d2).
  7. Dispute: a pending conflict card (cards.py, same visibility) that holds the current
     memory, or an "info" conflict flag between it and another candidate (R3-d2). A flag
     counts only when every memory it names is visible to the caller.

Common entities: the owner's entity always, and, in a store with at least the audit's
GENERIC_MIN_ROWS current memories the caller may see, every entity linked to more than the
audit's GENERIC_ENTITY_SHARE of them. A common entity says little about what a memory is
about, so it never joins a series and never boosts a row. It is counted over the caller's
visible rows only, so hidden rows change nothing.

brief()
  SQL only (no embeddings) when no topic is given. The rules in the owner's own words, the
  newest normal memories of the last RECENT_DAYS days, the open review cards (cards.py) and
  three lines on how to use memory, plus a plain text version of about 500 tokens. With a
  topic, recall (which embeds the topic when embeddings are on) adds the best hits, and
  decisions whose subject contains the topic are added too. A part whose tool the token may
  not call is null and left out of the text (see `build_brief`).

Memory ids appear only as `id` inside `current`, `earlier` and `related` of ask. Bots need
them to supersede. Nothing here counts or mentions a memory the caller may not see.
"""

from __future__ import annotations

import difflib
import functools
import re
from datetime import date, datetime, timedelta, timezone, tzinfo
from decimal import Decimal, InvalidOperation
from typing import TYPE_CHECKING, Any, Callable

from recallkeeper_mcp.about import snippet
from recallkeeper_mcp.audit import GENERIC_ENTITY_SHARE, GENERIC_MIN_ROWS
from recallkeeper_mcp.cards import _DIFFERS_WORDS, _display_bot, _join, _pending_flags
from recallkeeper_mcp.config import owner_name, owner_name_start
from recallkeeper_mcp.crypto_at_rest import decrypt_content, is_encrypted
from recallkeeper_mcp.site_profile import current_profile
from recallkeeper_mcp.cues import DateRange, entity_cues
from recallkeeper_mcp.dates import local_day, local_time, short_day, when_words
from recallkeeper_mcp.entities import EntityMatcher, resolve_entity
from recallkeeper_mcp.series import (
    _STOP,
    PLAIN_KINDS,
    _stem,
    item_words,
    same_item,
    same_labelled_value_changed,
)

if TYPE_CHECKING:
    from recallkeeper_mcp.store import MemoryStore

# ---------------------------------------------------------------- thresholds
# These are first estimates. They were not tuned on live text. Tune them with
# scripts/eval_ask.py on a copy of the store.

# A best match with at least this cosine is "sure".
ASK_SURE_COSINE = 0.80
# A match by meaning and by words is "sure" only from this cosine up.
ASK_BOTH_MIN_COSINE = 0.70
# "fairly sure" needs at least the recall soft floor (store.recall_floor.soft).
# A newer note outside the series whose cosine is at least the quoted note's minus this margin
# is about the same thing: the answer is "not sure". A first estimate, tuned on 38 invented
# sets with the real model: 0.12 was the smallest margin that caught every update note recall
# could see, plus 0.02 as a cushion. See the CHANGELOG (R2-h) for the table.
ASK_NEWER_MARGIN = 0.14
# A plain fact or note older than this is at most "fairly sure": an update to it may be
# missing from recall's candidates. First estimate.
ASK_STALE_DAYS = 180
# Two different notes whose cosines are this close (either side) make the answer ambiguous,
# and it is "not sure". A first estimate, tuned on 30 invented household sets with the real
# model (tests/test_ask_real_model.py): 0.02 was the smallest margin with no wrong fact above
# "not sure", plus 0.01 as a cushion. See the CHANGELOG (R2-g) for the table.
ASK_AMBIGUITY_MARGIN = 0.03
# R3-c P4: an owner rule or decision (owner_words) about the same thing as the best match goes
# first when its cosine is at least the best match's minus this margin. A first estimate: the
# brief proposed ASK_AMBIGUITY_MARGIN (0.03), but the R3-a item 8 cases ("We use the blue car
# for school runs" against a newer bot note "... the red car ... now") are 0.075 apart with
# the test embedder, and a bot note that rewords the owner's rule is often closer to the
# question by a few hundredths. 0.10 is that gap plus a cushion. The about-the-same-thing
# check (`about_same_thing`) keeps an unrelated owner rule from being lifted.
ASK_OWNER_LIFT_MARGIN = 0.10
# The owner's answer to a question (see `is_owner_answer`) is quoted first when its cosine is at
# least the best candidate's minus this margin. The same width as the owner lift, for the same
# reason: a bot's reworded note is often a few hundredths closer to the question.
ASK_ANSWER_MARGIN = ASK_OWNER_LIFT_MARGIN
# The tag with which a bot marks a memory as the owner's answer to a question it asked them.
# "settled-answer" is read as the same tag.
ANSWER_TAG = "owner-answer"
ANSWER_TAGS = frozenset({ANSWER_TAG, "settled-answer"})
# Two rows are about the same thing for the owner-words rules when they share at least this
# many content words (or a subject, or an entity that is not common). A first estimate: one
# shared word ("school") lifted the owner's bedtime rule over a school pickup note.
ABOUT_SAME_MIN_WORDS = 2
# R3-c P6: rule 1 of decide_confidence (an older member of the series is the best match) lowers
# the answer only when that member's cosine beats the current one's by more than this. A
# first estimate, equal to ASK_AMBIGUITY_MARGIN: two cosines closer than that are a tie for
# every other rule of ask, so a tie is no sign that the question asks about the old value.
ASK_OLDER_BEST_MARGIN = 0.03
# R3-c B43 rule (rule 8 of decide_confidence): words with which a question asks whether
# something is still true now. A first estimate. With one of them, a plain fact or note older
# than ASK_STALE_DAYS is "not sure": an old note cannot say it is still true, and its update
# may be worded so differently that no rule of ask can link the two.
CURRENCY_WORDS = frozenset("still anymore nowadays currently".split())
CURRENCY_PHRASES = ("any more", "these days", "right now")

# Two memories are one series only when the audit's same-item test passes AND they have the
# same subject, or their wording (amounts, dates and ids masked) overlaps at least this much.
# This is stricter than the audit (series.MIN_JACCARD 0.5, MIN_CONTAINMENT 0.75,
# MIN_SHARED_WORDS 3), because ask calls one value current. See same_series for more rules.
SERIES_MIN_JACCARD = 0.6
SERIES_MIN_CONTAINMENT = 0.8
SERIES_MIN_SHARED_WORDS = 4

# R3-c P5 (`changed_value_series`): a newer note with one of these words says the item changed,
# for example "Ace Plumbing is the plumber we use now" after "Our go-to plumber is Joe at Rivera
# Plumbing". A first estimate from the brief. A word list alone fits whatever data it was read
# from, so the rule also needs the same subject, the same type of value in both notes
# (VALUE_TYPES below) and a shared word that is not a subject word.
#
# R3-d2 (review R3): "new" is no longer one of them. It is mostly an adjective ("New minivan
# tires", "Tessa's new running club"), and with it the rule merged two different items under
# one subject, so the wrong newer row became `current`.
CHANGE_WORDS = frozenset(
    "now switched changed moved raised pushed instead anymore".split()
)
# R3-d2 (review R7, lowering only): question words that ask about an earlier value ("How much
# was it before the price went up?"). With one of them and a series with older members, the
# newest value is at most "not sure" (rule 9 of decide_confidence). "old" counts only when it
# does not follow "how" ("How old is Biscuit?" asks for the current age). "last year" is a date
# phrase (cues.date_range), so the date path already reads that range. A first estimate.
PAST_WORDS = frozenset("before previous previously originally formerly old".split())
PAST_PHRASES = ("used to", "at first", "in the past")
_WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
# The value types of `value_types`. A first estimate. "name" is a capitalized word that does
# not start the text, or a capitalized first word followed by another one ("Ace Plumbing").
VALUE_TYPES = ("amount", "time", "weekday", "date", "name")
_VT_AMOUNT = re.compile(r"\$\s?\d|\d\s?%|\b\d+(?:\.\d+)?\s?(?:dollars|cents)\b", re.IGNORECASE)
_VT_TIME = re.compile(r"\b\d{1,2}:\d{2}\b|\b\d{1,2}\s?(?:am|pm|a\.m\.|p\.m\.)(?!\w)|\bnoon\b|\bmidnight\b",
                      re.IGNORECASE)
_VT_WEEKDAY = re.compile(r"\b(?:" + "|".join(_WEEKDAYS) + r")s?\b", re.IGNORECASE)
_VT_DATE = re.compile(
    r"\b\d{4}-\d{2}-\d{2}\b|\b\d{1,2}/\d{1,2}(?:/\d{2,4})?\b|\b(?:jan(?:uary)?|feb(?:ruary)?|"
    r"mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|"
    r"nov(?:ember)?|dec(?:ember)?)\.?\s+\d{1,2}(?:st|nd|rd|th)?\b|\b(?:january|february|march|april|"
    r"june|july|august|september|october|november|december)\b",
    re.IGNORECASE,
)
_VT_WORD = re.compile(r"[^\W\d_][\w'-]*")
_NOT_NAMES = frozenset({"i", *_WEEKDAYS}) | frozenset(
    "january february march april may june july august september october november december".split()
)

CANDIDATE_FACTOR = 3
# recall rows to read when the question has a date phrase (recall returns at most 100).
DATE_POOL = 100
# The entity boost reorders only inside recall's first BOOST_BAND rows.
BOOST_BAND = 5
ASK_MAX_LIMIT = 20
ANSWER_CHARS = 240
EARLIER_CHARS = 120
ALSO_MAX = 3
ALSO_CHARS = 120
# related: other memories that share a person or thing with the answer.
RELATED_MAX = 3
RELATED_CHARS = 60
# Earlier values in the answer sentence: at most this many, each at most this long.
ANSWER_EARLIER_MAX = 2
# `earlier` lists the same older values (newest first) with their ids, so the list matches the
# answer's tail and the whole ask result stays under about 500 tokens (R3-a). An older value
# past the cap is still in history.
EARLIER_MAX = ANSWER_EARLIER_MAX
ANSWER_EARLIER_CHARS = 60
# An earlier value older than this (in days) shows its year in the answer's tail.
EARLIER_YEAR_DAYS = 330
# Words shown before the first word that differs from the current memory.
ANSWER_EARLIER_CONTEXT = 3

CONFIDENCE_LEVELS = ("don't know", "not sure", "fairly sure", "sure")
# Not a level of the scale above (`_lower` indexes it): the store could not be read, so ask
# says nothing about what memory knows.
UNAVAILABLE = "unavailable"
UNAVAILABLE_WHY = (
    "Memory could not be reached just now, which is not the same as not knowing, "
    "so try again and do not guess."
)

BRIEF_RULES = 8
BRIEF_RECENT = 8
RECENT_DAYS = 14
RULE_CHARS = 140
RECENT_CHARS = 120
HEADLINE_CHARS = 120
BRIEF_TOPIC_HITS = 5
BRIEF_TOPIC_DECISIONS = 5
BRIEF_OPEN_TOP = 2
# The part of a topic used to match subjects, and the part shown in the text.
TOPIC_MATCH_CHARS = 200
TOPIC_SHOW_CHARS = 80
# About 500 tokens at about 4 characters per token.
BRIEF_TEXT_CHARS = 2000

HOW_LINES_TEMPLATE = (
    "Call ask before you ask {owner} something memory may already know.",
    "Tell {owner} things in plain words and short sentences.",
    "Never show {owner} memory ids, card ids or flag numbers.",
)
_TEXT_DATE_SOURCES = ("explicit", "text", "text_inferred_year")


def how_lines(owner: str | None = None) -> tuple[str, ...]:
    """The three usage lines of `brief`, for the configured owner."""
    return tuple(line.format(owner=owner or owner_name()) for line in HOW_LINES_TEMPLATE)


def source_words(provenance: str | None, owner: str | None = None) -> str:
    return {
        "owner_words": f"{owner or owner_name()}'s own words",
        "bot_inferred": "a bot's note",
        "imported": "imported",
    }.get(provenance or "", "a bot's note")


# ---------------------------------------------------------------- one clock


def row_day(item: dict[str, Any], tz: tzinfo | None) -> date | None:
    """The day a memory is about: a date from its text or its writer as written, else the local
    day it was written."""
    if item.get("event_date") and item.get("event_date_source") in _TEXT_DATE_SOURCES:
        try:
            return date.fromisoformat(str(item["event_date"])[:10])
        except ValueError:
            pass
    dt = local_time(item.get("created_at"), tz)
    return dt.date() if dt is not None else None


def _sentence(text: str) -> str:
    return text if text.endswith((".", "!", "?")) else text + "."


# ---------------------------------------------------------------- common entities


def common_entities(store: MemoryStore, viewer: str | None, client_id: str) -> frozenset[str]:
    """The owner's entity, plus entities on more than GENERIC_ENTITY_SHARE of the current
    memories the caller may see (only when there are at least GENERIC_MIN_ROWS of them, as in
    the audit). Events are left out of the count, as in the audit."""
    visible_sql, visible_params = store._visible_clause(viewer, client_id)
    active = "m.forgotten_at IS NULL AND m.superseded_by IS NULL AND NOT (m.kind = 'event' AND m.note = 0)"
    total = store._conn.execute(
        f"SELECT COUNT(*) FROM memories m WHERE {active}{visible_sql}", visible_params
    ).fetchone()[0]
    common = {current_profile().owner_entity}
    if total >= GENERIC_MIN_ROWS:
        for entity_id, n in store._conn.execute(
            f"SELECT me.entity_id, COUNT(*) FROM memory_entities me JOIN memories m "
            f"ON m.id = me.memory_id WHERE {active}{visible_sql} GROUP BY me.entity_id",
            visible_params,
        ):
            if n / total > GENERIC_ENTITY_SHARE:
                common.add(entity_id)
    return frozenset(common)


def person_entities(store: MemoryStore) -> frozenset[str]:
    return frozenset(
        r[0] for r in store._conn.execute("SELECT id FROM entities WHERE type = 'person'")
    )


# ---------------------------------------------------------------- series

_item_words = functools.lru_cache(maxsize=4096)(item_words)


def same_series(
    a: dict[str, Any],
    b: dict[str, Any],
    common: frozenset[str] | None = None,
    persons: frozenset[str] = frozenset(),
) -> bool:
    """Whether two recall items are one item that changed over time.

    All must hold:
      1. both are plain facts or notes;
      2. they share an entity that is not common (`common`: the owner's entity and entities on
         most memories, see `common_entities`). "house" on both shoe sizes says nothing.
         Exception: a common entity other than the owner's still counts when an amount with
         the same label has a new value (series.same_labelled_value_changed), such as
         Tessa's phone plan going from $45 to $50 in a store where most notes are about Tessa.
         Rule 3 still keeps two people's values apart;
      3. they do not name different people: when both are linked to people (other than the
         owner) and no person is on both, they are about two people (the audit's rule);
      4. the words that name the item (series.item_words: amounts, dates and ids masked) of one
         memory all appear in the other. Two notes that each have a word the other lacks are
         two items. series.same_item reads an amount's label from the two words before it, so
         "The water bill this month for the house came to $82" and "The electric bill this
         month for the house came to $140" both have the label "house came" there, and their
         wording overlaps by 4 of 6 words. "water" and "electric" tell them apart. A subject
         alone is no proof of one item either: "Tessa mobile phone" and "Tessa work phone" can
         share the subject "tessa phone". A reworded note ("Tessa switched dentist, now Dr.
         Jones") therefore stays apart; the newer-note rule in build_ask lowers the confidence
         of the older answer and the newer note is shown under also;
      5. they have the same subject, or their wording overlaps by the SERIES_* thresholds;
      6. series.same_item says yes (with its veto: amounts whose labels name different
         payments are never one item).

    A series that is too small only shows an older value under also, and the confidence drops
    when a newer note is about the same thing. A series that is too big calls the wrong value
    current, so every doubt keeps two memories apart."""
    # Every rule must hold, so the cheap ones run first.
    if a["kind"] not in PLAIN_KINDS or b["kind"] not in PLAIN_KINDS:
        return False
    owner_ent = current_profile().owner_entity
    eff_common = frozenset({owner_ent}) if common is None else common
    ents_a, ents_b = set(a.get("entities") or []), set(b.get("entities") or [])
    shared_ents = ents_a & ents_b
    if not shared_ents - eff_common:
        if not shared_ents - {owner_ent}:
            return False
        older, newer = sorted((a, b), key=lambda r: (r["created_at"], r["id"]))
        if not same_labelled_value_changed(older["content"], newer["content"]):
            return False
    people_a = (ents_a & persons) - {owner_ent}
    people_b = (ents_b & persons) - {owner_ent}
    if people_a and people_b and not (people_a & people_b):
        return False
    subj_a = (a.get("subject") or "").strip().lower()
    subj_b = (b.get("subject") or "").strip().lower()
    same_subject = bool(subj_a) and subj_a == subj_b
    words_a, words_b = _item_words(a["content"]), _item_words(b["content"])
    if not (words_a <= words_b or words_b <= words_a):
        return False
    if not same_subject:
        # series.wording_similarity on the cached word sets.
        if not words_a or not words_b:
            return False
        shared = len(words_a & words_b)
        jaccard = shared / len(words_a | words_b)
        containment = shared / min(len(words_a), len(words_b))
        if not (
            shared >= SERIES_MIN_SHARED_WORDS
            and jaccard >= SERIES_MIN_JACCARD
            and containment >= SERIES_MIN_CONTAINMENT
        ):
            return False
    older, newer = sorted((a, b), key=lambda r: (r["created_at"], r["id"]))
    return same_item(older, newer)


@functools.lru_cache(maxsize=4096)
def value_types(text: str) -> frozenset[str]:
    """The VALUE_TYPES found in a text: an amount ($45, 10%), a time (6:30, 9 am, noon), a
    weekday, a date (2026-10-02, 10/2, Dec 10, October), or a name (see VALUE_TYPES)."""
    found = set()
    if _VT_AMOUNT.search(text):
        found.add("amount")
    if _VT_TIME.search(text):
        found.add("time")
    if _VT_WEEKDAY.search(text):
        found.add("weekday")
    if _VT_DATE.search(text):
        found.add("date")
    words = _VT_WORD.findall(text)
    for n, w in enumerate(words):
        if not w[0].isupper() or w.lower().split("'")[0] in _NOT_NAMES:
            continue
        if n > 0 or (len(words) > 1 and words[1][0].isupper()):
            found.add("name")
            break
    return frozenset(found)


def changed_value_series(
    a: dict[str, Any],
    b: dict[str, Any],
    persons: frozenset[str] = frozenset(),
    entity_words: dict[str, frozenset[str]] | None = None,
) -> bool:
    """R3-c P5: two notes are one item whose value changed, though their wording differs
    ("Our go-to plumber is Joe at Rivera Plumbing", later "Ace Plumbing is the plumber we use
    now"). All must hold:
      1. both are plain facts or notes, with the same non-empty subject;
      2. they do not name different people (the rule of same_series);
      3. the NEWER one has a word of CHANGE_WORDS;
      4. both hold a value of the same type (`value_types`);
      5. they share a content word that is not a word of the subject, does not name an
         entity linked to both, and does not name a person linked to either ("plumbing",
         "tidewave"; not "remy" in two notes about Remy: a shared person says nothing about
         which item it is).
         `entity_words` maps an entity id to the words of its name and aliases (see
         `entity_name_words`); without it the id's own words are used;
      6. a veto like series.same_item's: when every value in both notes has a label that names
         it (series.value_labels, without CHANGE_WORDS such as "raised") and no two labels of
         the same kind share a word that names the value, they are two items ("water bill
         $82" and "electric bill $140").
    A different fact under the same subject ("Tessa's dentist is Dr. Okafor", "Tessa now drives
    a Honda") fails 5; a newer note about something else fails 1 or 4; a change word only in
    the older note fails 3."""
    if a["kind"] not in PLAIN_KINDS or b["kind"] not in PLAIN_KINDS:
        return False
    subj = (a.get("subject") or "").strip().lower()
    if not subj or subj != (b.get("subject") or "").strip().lower():
        return False
    owner_ent = current_profile().owner_entity
    people_a = (set(a.get("entities") or []) & persons) - {owner_ent}
    people_b = (set(b.get("entities") or []) & persons) - {owner_ent}
    if people_a and people_b and not (people_a & people_b):
        return False
    older, newer = sorted((a, b), key=lambda r: (r["created_at"], r["id"]))
    if not CHANGE_WORDS & {w.lower() for w in _VT_WORD.findall(newer["content"])}:
        return False
    if not value_types(older["content"]) & value_types(newer["content"]):
        return False
    skip = set(_content_words(subj))
    ents_a, ents_b = set(a.get("entities") or []), set(b.get("entities") or [])
    for e in (ents_a & ents_b) | ((ents_a | ents_b) & persons):
        skip |= (entity_words or {}).get(e) or set(_content_words(e.replace("-", " ")))
    shared = set(_content_words(older["content"])) & set(_content_words(newer["content"]))
    if not shared - skip:
        return False
    return not _labels_name_different_values(older["content"], newer["content"])


def _labels_name_different_values(older_text: str, newer_text: str) -> bool:
    """The veto of `changed_value_series` (rule 6)."""
    from recallkeeper_mcp.series import _GENERIC_LABEL_WORDS, value_labels

    def naming(text: str) -> list[tuple[str, frozenset[str]]]:
        return [(k, frozenset(label - CHANGE_WORDS - _GENERIC_LABEL_WORDS))
                for k, _v, label in value_labels(text)]

    old, new = naming(older_text), naming(newer_text)
    if not old or not new or any(not label for _k, label in [*old, *new]):
        return False
    return not any(a & b for ka, a in old for kb, b in new if ka == kb)


def entity_name_words(store: MemoryStore, items: list[dict[str, Any]]) -> dict[str, frozenset[str]]:
    """The content words of the name, aliases and id of each entity linked to `items`."""
    import json

    ids = sorted({e for i in items for e in (i.get("entities") or [])})
    if not ids:
        return {}
    out: dict[str, frozenset[str]] = {}
    for r in store._conn.execute(
        f"SELECT id, name, aliases FROM entities WHERE id IN ({','.join('?' * len(ids))})", ids
    ):
        names = [r["id"].replace("-", " "), r["name"], *json.loads(r["aliases"] or "[]")]
        out[r["id"]] = frozenset(w for n in names for w in _content_words(n))
    return out


def reworded_series(a: dict[str, Any], b: dict[str, Any], topic: Topic,
                    persons: frozenset[str] = frozenset()) -> bool:
    """R3-d2 item 5: two notes without a shared subject are one item whose value changed,
    though their wording differs ("Bluegill Pool Service comes every Thursday", later "Bluegill
    switched us to every other Thursday for fall"). All must hold:
      1. both are plain facts or notes;
      2. they do not name different people (the rule of same_series);
      3. the NEWER one has a word of CHANGE_WORDS ("new" is not one);
      4. both hold a value of the same precise type (amount, time, weekday or date; a "name"
         alone is not enough: any capitalized word is one);
      5. `Topic.same` holds AND their note-to-note cosine is at least the topic floor;
      6. the veto of changed_value_series (labels that name different values).
    A link made only by this rule (or by changed_value_series) is a guess: build_ask then keeps
    the answer at most "fairly sure", and rule 1 makes it "not sure" when the older member is
    the better match (see decide_confidence)."""
    if a["kind"] not in PLAIN_KINDS or b["kind"] not in PLAIN_KINDS:
        return False
    owner_ent = current_profile().owner_entity
    people_a = (set(a.get("entities") or []) & persons) - {owner_ent}
    people_b = (set(b.get("entities") or []) & persons) - {owner_ent}
    if people_a and people_b and not (people_a & people_b):
        return False
    older, newer = sorted((a, b), key=lambda r: (r["created_at"], r["id"]))
    if not CHANGE_WORDS & {w.lower() for w in _VT_WORD.findall(newer["content"])}:
        return False
    if not (value_types(older["content"]) & value_types(newer["content"])) - {"name"}:
        return False
    cos = topic.cos(a, b)
    if cos is None or cos < topic.min_cosine or not topic.same(a, b):
        return False
    return not _labels_name_different_values(older["content"], newer["content"])


def group_series(
    items: list[dict[str, Any]],
    common: frozenset[str] | None = None,
    persons: frozenset[str] = frozenset(),
    entity_words: dict[str, frozenset[str]] | None = None,
    topic: Topic | None = None,
) -> list[list[dict[str, Any]]]:
    """Group ranked items into series, best ranked series first. A new item joins a series only
    when it is the same item as every member already in it (`same_series`,
    `changed_value_series`, or with `topic` `reworded_series`)."""
    eff_common = frozenset({current_profile().owner_entity}) if common is None else common
    groups: list[list[dict[str, Any]]] = []
    for item in items:
        for group in groups:
            if all(same_series(item, member, eff_common, persons)
                   or changed_value_series(item, member, persons, entity_words)
                   or (topic is not None and reworded_series(item, member, topic, persons))
                   for member in group):
                group.append(item)
                break
        else:
            groups.append([item])
    return groups


def _newest_first(group: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(group, key=lambda r: (r["created_at"], r["id"]), reverse=True)


_WORD = re.compile(r"[^\W_]+")


def _content_words(text: str, keep: frozenset[str] = frozenset()) -> list[str]:
    """Words of a text in order, lower case and stemmed, without stop words, recall's common
    words or words under 3 letters. A word in `keep` stays even when it is a common word
    (R3-c: a person named like a bot, see store._entity_named_bot_words)."""
    from recallkeeper_mcp.store_fts import _current_common_words

    common = _current_common_words()
    out = []
    for w in _WORD.findall(text.lower()):
        if len(w) < 3 or ((w in _STOP or w in common) and w not in keep):
            continue
        out.append(_stem(w))
    return out


# R3-c I: question words that ask for a rule or a decision. With one of them in the question,
# a rule or decision row that already has a question word counts one more in `date_order`.
# A first estimate.
GOVERNANCE_WORDS = frozenset(
    "decide decided decides decision decisions rule rules policy agreed".split()
)


def date_order(
    items: list[dict[str, Any]], text: str, keep: frozenset[str] = frozenset()
) -> list[dict[str, Any]]:
    """The order of the rows left after the date filter. Keys, in order:
      1. how many question words are found in the row's text or subject (stop words and
         common words such as "what", "was" and "the" do not count), plus one for a rule or
         decision row that has at least one such word when the question has a word of
         GOVERNANCE_WORDS (R3-c I; a decision about something else gets no bonus);
      2. how many pairs of question words that stand next to each other in the question also
         stand next to each other in the row ("water bill" beats "water heater ... bill");
      3. the higher cosine;
      4. the newest.

    recall's own order deep in its list rests on keyword (bm25) statistics over the whole
    table, hidden rows included. The date path reads up to DATE_POOL rows, so every key here is
    a value each visible row gives on its own, and a restricted caller gets the same answer as
    if hidden rows did not exist."""
    word_key = date_word_key(text, keep)

    def key(row: dict[str, Any]) -> tuple[Any, ...]:
        hits, pair_hits = word_key(row)
        return (-hits, -pair_hits, -(row.get("cosine") or 0.0), _neg_time(row["created_at"]), row["id"])

    return sorted(items, key=key)


def date_word_key(
    text: str, keep: frozenset[str] = frozenset()
) -> Callable[[dict[str, Any]], tuple[int, int]]:
    """Keys 1 and 2 of `date_order` for one row: (question words found, adjacent pairs found).
    `keep`: words counted although they are common words (see `_content_words`)."""
    q = _content_words(text, keep)
    words = set(q)
    pairs = set(zip(q, q[1:]))
    governance = bool(GOVERNANCE_WORDS & {w.lower() for w in _WORD.findall(text)})

    def key(row: dict[str, Any]) -> tuple[int, int]:
        r = _content_words(row["content"], keep)
        hits = len(words & (set(r) | set(_content_words(row.get("subject") or "", keep))))
        if governance and hits and row.get("kind") in ("rule", "decision"):
            hits += 1
        return hits, len(pairs & set(zip(r, r[1:])))

    return key


def meaning_order(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """R3-c P2: the order of recall's candidates when the question has no date phrase. Rows
    that passed recall's semantic floor (matched_by "semantic" or "both") come first, by
    cosine, highest first; the other rows (keyword, text) follow in recall's order.

    recall fuses a keyword rank and a meaning rank, so a row that only shares a word with the
    question can rank above the row that answers it by meaning. The quoted row decides the
    answer, so it should be the closest match by meaning when one passed the floor. The
    cosine is a value each visible row has on its own, so the order does not depend on hidden
    rows. Ties keep recall's order (sorted is stable)."""
    sem = [i for i in items if i.get("matched_by") in ("semantic", "both") and i.get("cosine") is not None]
    if not sem:
        return list(items)
    sem_ids = {id(i) for i in sem}
    rest = [i for i in items if id(i) not in sem_ids]
    return sorted(sem, key=lambda i: -i["cosine"]) + rest


def _neg_time(created_at: Any) -> float:
    dt = local_time(created_at, timezone.utc)
    return -dt.timestamp() if dt is not None else 0.0


def boost(items: list[dict[str, Any]], entity_id: str) -> list[dict[str, Any]]:
    """Inside recall's first BOOST_BAND rows, rows linked to the entity come first (each part
    keeps recall order). Rows after the band stay where they are."""
    band, rest = items[:BOOST_BAND], items[BOOST_BAND:]
    linked = [i for i in band if entity_id in (i.get("entities") or [])]
    others = [i for i in band if entity_id not in (i.get("entities") or [])]
    return linked + others + rest


# ---------------------------------------------------------------- ask


def _word_key(word: str) -> str:
    return word.strip(".,;:!?\"'()[]").casefold()


def _earlier_snippet(earlier: str, current: str, chars: int = ANSWER_EARLIER_CHARS) -> str:
    """At most `chars` characters of an earlier value. A longer text is shown from a few words
    before the first words of the EARLIER text that the current memory does not have
    (difflib on the word lists, ignoring case and edge punctuation), preferring the first such
    region with a digit in it. So the old value stays in view also when the newer note adds
    or rewords words at its start. Deterministic."""
    flat = re.sub(r"\s+", " ", earlier).strip()
    if len(flat) <= chars:
        return flat
    words = flat.split(" ")
    cur = re.sub(r"\s+", " ", current).strip().split(" ")
    matcher = difflib.SequenceMatcher(
        None, [_word_key(w) for w in words], [_word_key(w) for w in cur], autojunk=False
    )
    regions = [(i1, i2) for tag, i1, i2, _j1, _j2 in matcher.get_opcodes()
               if tag != "equal" and i2 > i1]
    # The first region that holds a digit (an amount, a date, a number) is most likely the old
    # value; a reworded start ("The piano lesson for Mia" for "Mia's piano lesson") is not.
    with_digit = [r for r in regions if any(ch.isdigit() for w in words[r[0]:r[1]] for ch in w)]
    first = (with_digit or regions or [(0, 0)])[0][0]
    start = max(0, first - ANSWER_EARLIER_CONTEXT)
    if start == 0:
        return snippet(flat, chars)
    return "..." + snippet(" ".join(words[start:]), chars - 3)


def _earlier_tail(
    current: dict[str, Any],
    earlier: list[dict[str, Any]],
    tz: tzinfo | None,
    today: date | None = None,
) -> str:
    """The tail of the answer sentence: "Earlier: <value> (<Mon D>)." for each of the newest
    ANSWER_EARLIER_MAX earlier values, newest first. Empty when there is none. Only a final
    full stop is dropped (a question keeps its "?"). A value written more than
    EARLIER_YEAR_DAYS days before `today` (else before the current memory) shows its year."""
    ref = today if today is not None else row_day(current, tz)
    parts = []
    for row in earlier[:ANSWER_EARLIER_MAX]:
        text = _earlier_snippet(row["content"], current["content"])
        if text.endswith(".") and not text.endswith("..."):
            text = text[:-1]
        written = local_time(row.get("created_at"), tz)
        old = ref is not None and written is not None and (ref - written.date()).days > EARLIER_YEAR_DAYS
        day_words = when_words(row.get("created_at"), tz) if old else short_day(row.get("created_at"), tz)
        parts.append(f"Earlier: {text} ({day_words}).")
    return "".join(" " + p for p in parts)


def _dispute(
    store: MemoryStore,
    memory_id: str,
    viewer: str | None,
    client_id: str,
    weighed: frozenset[str] = frozenset(),
) -> str | None:
    """One plain sentence when a pending conflict flag the caller may see holds this memory.

    A flag of severity low or higher (a review card) always counts. R3-d2 (blind q12): a flag
    of severity "info" counts too when every other memory it names is one of `weighed` (the
    candidates this ask weighed and the related rows it shows, all visible rows) AND is newer
    than this memory: the audit found that a newer note may not agree, so this one may be out
    of date ("Babysitter is Hailey, $18/hr" and later "Hailey's rate is $20/hr now"). An info
    flag with an OLDER note does not count: that is the routine update the audit marked as
    info ("Lumos Fiber internet $70/mo", later "Lumos Fiber internet bill $80"). Such a flag is
    no review card, so the sentence does not send the bot to review_cards. Only lowers."""
    kinds: list[str] = []
    others: set[str] = set()
    carded = False
    for f in _pending_flags(store, viewer, client_id, include_info=True, memory_id=memory_id):
        if f["row"]["flag_type"] != "conflict" or memory_id not in f["ids"]:
            continue
        rest = {mid for mid in f["ids"] if mid != memory_id}
        if f["row"]["severity"] == "info":
            named = f["named"]  # every named row is visible and current (_pending_flags)
            if not (rest and rest <= weighed and all(
                named[m]["created_at"] > named[memory_id]["created_at"] for m in rest
            )):
                continue
        carded = carded or f["row"]["severity"] != "info"
        others.update(rest)
        for k in f["detail"].get("differs_on") or []:
            if k not in kinds:
                kinds.append(k)
    if not others:
        return None
    what = _join([_DIFFERS_WORDS.get(k, "a detail") for k in kinds]) or "a detail"
    who = "Another note does" if len(others) == 1 else "Other notes do"
    if not carded:
        return f"{who} not agree with this one on {what}."
    return (
        f"{who} not agree with this one on {what}. "
        f"review_cards has the question for {owner_name()}."
    )


def _confidence(
    store: MemoryStore, top: dict[str, Any], disputed: bool
) -> tuple[str, str]:
    """The confidence band and one sentence why. With embeddings off there is no cosine, so
    the answer is never more than "not sure"."""
    cos = top.get("cosine")
    matched = top.get("matched_by")
    if disputed:
        return "not sure", "Other notes do not agree with this answer."
    if matched == "recent":
        # A date-only question: rows_in_range read the range, nothing was searched.
        return "not sure", (
            "This is the newest note dated in that range. No words of the question were matched."
        )
    if matched in ("keyword", "text"):
        # R3-c P1: recall kept this row for its words only: by meaning it did not pass recall's
        # semantic floor (vector_index.floor_passes), whatever its cosine. A word match alone is
        # never proof of the answer ("sink" in a drywall note), so it is at most "not sure".
        if cos is None and not store.embeddings.enabled:
            return "not sure", "Only words matched. Search by meaning is off."
        return "not sure", "It was found by its words only."
    if matched == "semantic" and cos is not None and cos < store.recall_floor.hard:
        # R3-c P7: matched by meaning only, and only through the soft floor (cosine between
        # soft and hard, with a high z). No word of the question matched, so it is a guess.
        return "not sure", "It is close by meaning only, and no word of the question matched."
    if matched == "both" and cos is not None and cos >= ASK_BOTH_MIN_COSINE:
        return "sure", "It matches the question by meaning and by words."
    if cos is not None and cos >= ASK_SURE_COSINE:
        return "sure", "It is a close match by meaning."
    if cos is not None and cos >= store.recall_floor.soft:
        return "fairly sure", "It is a good match by meaning, but not a close one."
    if cos is None:
        if not store.embeddings.enabled:
            return "not sure", "Only words matched. Search by meaning is off."
        return "not sure", "It was found by its words only."
    return "not sure", "It is only a weak match."


def _newer_about_same(
    current: dict[str, Any],
    series_ids: set[str],
    items: list[dict[str, Any]],
    common: frozenset[str],
    skip: Callable[[dict[str, Any]], bool] | None = None,
) -> tuple[str | None, dict[str, Any] | None]:
    """Whether a candidate outside the series is newer than the current memory and about the
    same thing: ("subject", row) when one has the same subject, else ("entity", row) when one
    shares an entity other than the owner's, else (None, None). A common entity such as a
    family member on most notes still counts here: this only lowers the confidence, it never
    merges anything. A row for which `skip` is true is left out (R3-d2: a newer note about
    another topic or one that agrees, see `Topic`)."""
    ents = set(current.get("entities") or []) - {current_profile().owner_entity}
    subject = (current.get("subject") or "").strip().lower()
    found: dict[str, Any] | None = None
    for i in items:
        if i["id"] in series_ids or i["created_at"] <= current["created_at"]:
            continue
        if skip is not None and skip(i):
            continue
        if subject and subject == (i.get("subject") or "").strip().lower():
            return "subject", i
        if found is None and ents & set(i.get("entities") or []):
            found = i
    return ("entity", found) if found is not None else (None, None)


# ---------------------------------------------------------------- owner words (R3-c E)


def owner_governed(item: dict[str, Any]) -> bool:
    """A rule or decision in the owner's own words (provenance owner_words). A bot's rule or
    decision is stored as a note, so it is never one."""
    return item.get("kind") in ("rule", "decision") and item.get("provenance") == "owner_words"


class Topic:
    """R3-d2: whether two visible candidate notes are about the same topic.

    Built once per ask from what ask already has: the candidates (recall's rows, so only rows
    the caller may see), their stored vectors from the vector index (store._note_vectors; no
    new embedding and no model call), the common entities, the person entities and the words
    of their names. `min_cosine` is TOPIC_MIN_COSINE, recall's hard floor
    (store.recall_floor.hard): two notes count as close by meaning when each is at least as
    close to the other as a question must be to a note for recall to keep it by meaning. It
    is reused, not tuned.

    same(a, b), the inclusion test (`same_topic`). Any one of:
      1. the same non-empty subject;
      2. an entity on both that is not common, not the owner's and not a person. A person
         alone says little about what a note is about ("Wren is allergic to peanuts" and
         "Halloween: Wren wants to be a bumblebee"), the argument of changed_value_series;
      3. a note-to-note cosine of at least `min_cosine` AND at least one shared content word
         (`_singular_words`) that is not a word of a linked person's name.

    related(a, b), the wider test for rules that only lower: same(a, b), or at least
    ABOUT_SAME_MIN_WORDS shared content words that are not a person's name.

    different(a, b), positive evidence of two topics, for the newer-note rule. All of:
      1. not related(a, b);
      2. the newer note has no word of UPDATE_WORDS (an update keeps lowering);
      3. both have a vector, and their cosine is below `min_cosine`;
      4. they share something (a content word or an entity other than the owner's), and the
         model still rates them unlike. Two notes that share NOTHING are not called different:
         a reworded update ("Trash pickup is on Tuesday mornings", later "Starting this month
         the garbage truck comes Thursday") shares no word, and the model rates the reworded
         updates of the real-model suite as low as 0.638 (the vet pair), as low as unrelated
         notes. So with no shared word the newer note keeps lowering (the safer side).

    agrees(a, b), a restatement (item 3): another bot wrote it, the cosine is at least
    ASK_SURE_COSINE (a close match by meaning), both or neither have a word of UPDATE_WORDS,
    and `may_differ` finds nothing that differs. The update-word test is there because
    `may_differ` calls two notes with the same weekday the same: "Bluegill comes every
    Thursday", later "Bluegill switched us to every other Thursday" (cosine 0.799 with the real
    model, a hair under the cosine test). A row that agrees neither makes the answer ambiguous
    (rules 2 and 3) nor counts as a newer note (rule 4)."""

    def __init__(
        self,
        vectors: dict[str, Any],
        common: frozenset[str],
        persons: frozenset[str],
        entity_words: dict[str, frozenset[str]],
        min_cosine: float,
    ) -> None:
        self.vectors = vectors
        self.common = common
        self.persons = persons
        self.entity_words = entity_words
        self.min_cosine = min_cosine

    def cos(self, a: dict[str, Any], b: dict[str, Any]) -> float | None:
        va, vb = self.vectors.get(a["id"]), self.vectors.get(b["id"])
        if va is None or vb is None:
            return None
        return float(va @ vb)

    def _person_words(self, a: dict[str, Any], b: dict[str, Any]) -> set[str]:
        out: set[str] = set()
        for e in (set(a.get("entities") or []) | set(b.get("entities") or [])) & self.persons:
            for w in self.entity_words.get(e) or _content_words(e.replace("-", " ")):
                out.add(w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "us")) else w)
        return out

    def same(self, a: dict[str, Any], b: dict[str, Any]) -> bool:
        subj_a = (a.get("subject") or "").strip().lower()
        if subj_a and subj_a == (b.get("subject") or "").strip().lower():
            return True
        shared = set(a.get("entities") or []) & set(b.get("entities") or [])
        if shared - self.common - self.persons - {current_profile().owner_entity}:
            return True
        cos = self.cos(a, b)
        if cos is None or cos < self.min_cosine:
            return False
        words = _singular_words(a["content"]) & _singular_words(b["content"])
        return bool(words - self._person_words(a, b))

    def related(self, a: dict[str, Any], b: dict[str, Any]) -> bool:
        """`same`, or at least ABOUT_SAME_MIN_WORDS shared content words that are not a
        person's name (the R3-c rule). The wider test, for the rules that only lower."""
        if self.same(a, b):
            return True
        words = _singular_words(a["content"]) & _singular_words(b["content"])
        return len(words - self._person_words(a, b)) >= ABOUT_SAME_MIN_WORDS

    def different(self, a: dict[str, Any], newer: dict[str, Any]) -> bool:
        if self.related(a, newer) or UPDATE_WORDS & _raw_words(newer["content"]):
            return False
        cos = self.cos(a, newer)
        if cos is None or cos >= self.min_cosine:
            return False
        ents = (
            set(a.get("entities") or []) & set(newer.get("entities") or [])
        ) - {current_profile().owner_entity}
        return bool(ents or _singular_words(a["content"]) & _singular_words(newer["content"]))

    def covers(self, question: str, row: dict[str, Any]) -> bool:
        """Whether the row's text or subject has a content word of the question that is not a
        word of a linked person's name."""
        words = _singular_words(question) & _singular_words(f"{row['content']} {row.get('subject') or ''}")
        return bool(words - self._person_words(row, row))

    def agrees(self, a: dict[str, Any], newer: dict[str, Any]) -> bool:
        if a.get("source_bot") == newer.get("source_bot"):
            return False
        if bool(UPDATE_WORDS & _raw_words(a["content"])) != bool(UPDATE_WORDS & _raw_words(newer["content"])):
            return False  # "comes every Thursday", later "switched us to every other Thursday"
        cos = self.cos(a, newer)
        return cos is not None and cos >= ASK_SURE_COSINE and not may_differ(a, newer)


def about_same_thing(
    a: dict[str, Any], b: dict[str, Any], common: frozenset[str], topic: Topic | None = None,
    *, wide: bool = False,
) -> bool:
    """Whether two rows are about the same thing, for the owner-words rules. With `topic`
    (build_ask always passes it, R3-d2): `Topic.same`, or `Topic.related` when `wide` (the
    rules that only lower: rule 6's "may differ" line and cap, rule 11). Without it (unit tests of the R3-c
    rule): the same non-empty subject, an entity on both that is not common (see
    `common_entities`), or at least ABOUT_SAME_MIN_WORDS content words on both
    (`_content_words`: stop words, recall's common words and words under 3 letters do not
    count). Each input is one visible row."""
    if topic is not None:
        return topic.related(a, b) if wide else topic.same(a, b)
    subj_a = (a.get("subject") or "").strip().lower()
    if subj_a and subj_a == (b.get("subject") or "").strip().lower():
        return True
    if (
        set(a.get("entities") or []) & set(b.get("entities") or [])
    ) - common - {current_profile().owner_entity}:
        return True
    shared = _singular_words(a["content"]) & _singular_words(b["content"])
    return len(shared) >= ABOUT_SAME_MIN_WORDS


@functools.lru_cache(maxsize=4096)
def _singular_words(text: str) -> frozenset[str]:
    """`_content_words` with a plain plural s also taken off short words ("bots" is "bot");
    series._stem only does that for words of five letters or more. Words ending in "ss" or
    "us" and words of three letters keep it ("glass", "bus"). Cached (R3-d2: the topic test
    reads it for every pair of candidates)."""
    out = set()
    for w in _content_words(text):
        if len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "us")):
            w = w[:-1]
        out.add(w)
    return frozenset(out)


def owner_lift(
    items: list[dict[str, Any]], common: frozenset[str], topic: Topic | None = None
) -> list[dict[str, Any]]:
    """R3-c P4: owner words go first. When the first row is not the owner's own rule or
    decision, and an owner rule or decision that passed recall's floor by meaning has a cosine
    at least the first row's minus ASK_OWNER_LIFT_MARGIN and is about the same thing as the
    first row (`about_same_thing` without `topic`, and with `topic` also `Topic.same`), the
    best such row moves to the front. Everything else keeps its order. Only cosines, kinds,
    provenance, subjects, entities, words and stored vectors of the visible candidates are
    read. Since R3-d2 the lift only chooses which row is quoted: rule 6 no longer keeps the
    owner's row above "not sure" when a bot note about the same thing is closer."""
    if not items:
        return items
    top = items[0]
    if owner_governed(top) or top.get("cosine") is None:
        return items
    lifted = [
        i for i in items[1:]
        if owner_governed(i)
        and i.get("matched_by") in ("semantic", "both")
        and i.get("cosine") is not None
        and i["cosine"] >= top["cosine"] - ASK_OWNER_LIFT_MARGIN
        # R3-d2: both the R3-c test and Topic.same must hold, so the lift happens less often
        # than in R3-c, never more ("Lights out on school nights" is not lifted over a school
        # pickup note on the one shared word "school").
        and about_same_thing(i, top, common)
        and (topic is None or topic.same(i, top))
    ]
    if not lifted:
        return items
    best = max(lifted, key=lambda i: i["cosine"])  # max keeps the first of equal cosines
    return [best] + [i for i in items if i is not best]


# ---------------------------------------------------------------- the owner's answers


def is_owner_answer(item: dict[str, Any]) -> bool:
    """Whether a row is the owner's answer to a question: tagged ANSWER_TAG (or another of
    ANSWER_TAGS) by the bot that asked the owner and saved the reply, or a fact, preference or
    event in the owner's own words (provenance owner_words). The owner's rules and decisions
    are not answers here: they keep their own path (`owner_lift`, rules 6 and 11), and a
    newer one already retires an older one when it is written (owner_updates.py). A bot's tag
    is its own say-so, as provenance is for a quoting token: it only changes which row ask
    quotes and how sure it is, never a rule."""
    if any(str(t).strip().lower() in ANSWER_TAGS for t in (item.get("tags") or [])):
        return True
    return item.get("provenance") == "owner_words" and not owner_governed(item)


def _question_words(question: str, row: dict[str, Any], topic: Topic) -> frozenset[str]:
    """The content words of the question that the row's text or subject has, without the
    words of a linked person's name."""
    words = _singular_words(question) & _singular_words(f"{row['content']} {row.get('subject') or ''}")
    return frozenset(words - topic._person_words(row, row))


def same_question(best: dict[str, Any], other: dict[str, Any], question: str, topic: Topic) -> bool:
    """Whether `other`, another owner answer, answers the same question as `best`: both are
    about the same topic (`Topic.same`, which counts the same non-empty subject), AND every
    question word `best` matched is in `other` too. The word test keeps an answer to a sibling
    question apart even when a bot gave both one broad subject: "title at the first store" and
    "title at the second store" share a topic, but the question names one store."""
    if not topic.same(best, other):
        return False
    return _question_words(question, best, topic) <= _question_words(question, other, topic)


def answer_first(
    items: list[dict[str, Any]], question: str, topic: Topic, hard_floor: float
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """Newest answer wins. When the owner has answered this question, their newest answer to it
    is quoted, ahead of older notes and of a bot's reworded note.

    An answer qualifies when it matched the question by meaning at recall's hard floor or
    above (`matched_by` semantic or both), its cosine is at least the best candidate's minus
    ASK_ANSWER_MARGIN, and it shares a content word with the question that is not a person's
    name (`Topic.covers`). It goes above the best ranked row only when it has at least as many
    of the question's words as that row. A match by words only never qualifies, so with search by meaning
    off nothing changes. Of the qualifying answers the closest by cosine names the question;
    every answer (any match type) that answers the same question (`same_question`) competes,
    and the newest of them goes first. Returns the new order and that answer, or the items
    unchanged and None."""
    if not items:
        return items, None
    top_cos = max((i.get("cosine") or 0.0) for i in items)
    strong = [
        i for i in items
        if is_owner_answer(i)
        and i.get("matched_by") in ("semantic", "both")
        and i.get("cosine") is not None
        and i["cosine"] >= hard_floor
        and i["cosine"] >= top_cos - ASK_ANSWER_MARGIN
        and topic.covers(question, i)
    ]
    if not strong:
        return items, None
    best = max(strong, key=lambda i: i["cosine"])  # max keeps the first of equal cosines
    top = items[0]
    if top is not best and not is_owner_answer(top) and (
        len(_question_words(question, best, topic)) < len(_question_words(question, top, topic))
    ):
        # The best ranked row names more of the question than the answer does: the answer
        # shares a word or two with the question but is about something else ("school
        # pickup" against a bedtime answer that says "school nights").
        return items, None
    rivals = [i for i in items if is_owner_answer(i) and (i is best or same_question(best, i, question, topic))]
    chosen = max(rivals, key=lambda i: (i["created_at"], i.get("cosine") or 0.0))
    return [chosen] + [i for i in items if i is not chosen], chosen


def asks_if_current(question: str) -> bool:
    """Whether the question asks if something is still true now (CURRENCY_WORDS or
    CURRENCY_PHRASES as whole words; quoted text counts too)."""
    low = re.sub(r"\s+", " ", question.lower())
    return bool(CURRENCY_WORDS & set(_WORD.findall(low))) or any(
        re.search(r"(?<!\w)" + re.escape(p) + r"(?!\w)", low) for p in CURRENCY_PHRASES
    )


def asks_past_value(question: str) -> bool:
    """Whether the question asks about an earlier value (PAST_WORDS or PAST_PHRASES as whole
    words; "old" right after "how" does not count)."""
    low = re.sub(r"\s+", " ", question.lower())
    words = _WORD.findall(low)
    for n, w in enumerate(words):
        if w in PAST_WORDS and not (w == "old" and n > 0 and words[n - 1] == "how"):
            return True
    return any(re.search(r"(?<!\w)" + re.escape(p) + r"(?!\w)", low) for p in PAST_PHRASES)


# ---------------------------------------------------------------- can two notes differ (R3-d2)

# Words that say a value was given up or replaced, for `may_differ` and the topic rule of the
# newer-note rule. CHANGE_WORDS plus a few more. They are only read by lowering rules (or to
# withhold an exemption), so a longer list can only make ask less sure.
UPDATE_WORDS = CHANGE_WORDS | frozenset(
    "new renamed replaced cancelled canceled stopped ended closed transferred "
    "starting longer".split()
)
NEGATION_WORDS = frozenset(
    "no not never without nobody nothing none cannot nor".split()
)
_PRECISE_TYPES = ("amount", "time", "weekday", "date")
_V_AMOUNT = re.compile(r"\$\s?\d[\d,]*(?:\.\d+)?|\b\d[\d,]*(?:\.\d+)?\s?(?:%|dollars\b|cents\b)", re.IGNORECASE)
_RAW_WORD = re.compile(r"[a-z]+(?:'[a-z]+)?")


_AMOUNT_PARTS = re.compile(r"^([^\d]*)(\d[\d,]*(?:\.\d+)?)(.*)$")


def _norm(value: str) -> str:
    return re.sub(r"[\s.,]", "", value.lower())


def _norm_amount(value: str) -> str:
    """Normalize money/percent amounts while preserving and canonicalizing decimals."""
    compact = re.sub(r"\s+", "", value.lower())
    m = _AMOUNT_PARTS.match(compact)
    if not m:
        return re.sub(r"[\s,]", "", value.lower())
    prefix, num_text, suffix = m.groups()
    cleaned = num_text.replace(",", "")
    try:
        text = format(Decimal(cleaned), "f")
    except InvalidOperation:
        text = cleaned
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return f"{prefix}{text or '0'}{suffix}"


# Three-letter month names: "Oct 25" is a date, not a name.
_MONTH_ABBR = frozenset("jan feb mar apr jun jul aug sep sept oct nov dec".split())


@functools.lru_cache(maxsize=4096)
def note_values(text: str) -> dict[str, frozenset[str]]:
    """The values of a text by type: amounts, times, weekdays and dates (the precise types of
    VALUE_TYPES, normalized: "$1,450" is "$1450", "8 pm" is "8pm", "Thursdays" is "thursday"),
    and "name": the lower-case capitalized words of `value_types` that are not the owner's
    or a bot's name ("Reminder from Pat" names no one when Pat is the owner) or a short month name. Cached; the
    result must not be changed by the caller."""
    from recallkeeper_mcp.store_fts import _bot_name_words

    out = {
        "amount": frozenset(_norm_amount(m) for m in _V_AMOUNT.findall(text)),
        "time": frozenset(_norm(m.group(0)) for m in _VT_TIME.finditer(text)),
        "weekday": frozenset(m.group(0).lower().rstrip("s") for m in _VT_WEEKDAY.finditer(text)),
        "date": frozenset(_norm(m.group(0)) for m in _VT_DATE.finditer(text)),
    }
    skip = set(owner_name().lower().split()) | set(_bot_name_words()) | _MONTH_ABBR
    words = _VT_WORD.findall(text)
    names = set()
    for n, w in enumerate(words):
        low = w.lower().split("'")[0]
        if not w[0].isupper() or low in _NOT_NAMES or low in skip:
            continue
        if n > 0 or (len(words) > 1 and words[1][0].isupper()):
            names.add(low)
    out["name"] = frozenset(names)
    return out


@functools.lru_cache(maxsize=4096)
def _raw_words(text: str) -> frozenset[str]:
    return frozenset(_RAW_WORD.findall(text.lower().replace("’", "'")))


def _negated(text: str) -> bool:
    return any(w in NEGATION_WORDS or w.endswith("n't") for w in _raw_words(text))


def may_differ(a: dict[str, Any], b: dict[str, Any]) -> bool:
    """R3-d2 (review R6): whether two notes can say different things about one item. Reads the
    two visible rows only.
      1. A precise value type (amount, time, weekday, date) that both hold with different
         values: yes.
      2. Only one is negated (NEGATION_WORDS or a word ending in "n't"): yes ("No bot buys
         anything" and "Bots can reorder staples"; "Never book anything before nine on
         Mondays" and "Booking before nine on Mondays is fine now").
      3. Both hold a precise value type with the same values: no, even with a change word
         ("trash is wednesday now" after "trash day moved to Wednesday").
      4. Else yes when one names something (see `note_values`) whose word is not in the
         other, or when only one has a word of UPDATE_WORDS.
      5. Else no: the notes agree as far as ask can read them.
    Used only to decide whether a "may differ" line and its cap are shown, whether an owner
    rule lowers a bot note (rule 11) and whether a newer note is a duplicate."""
    va, vb = note_values(a["content"]), note_values(b["content"])
    shared = [t for t in _PRECISE_TYPES if va[t] and vb[t]]
    if any(va[t] != vb[t] for t in shared):
        return True
    if _negated(a["content"]) != _negated(b["content"]):
        return True
    if shared:
        return False
    wa, wb = _raw_words(a["content"]), _raw_words(b["content"])
    if (va["name"] - wb) or (vb["name"] - wa):
        return True
    return bool(UPDATE_WORDS & wa) != bool(UPDATE_WORDS & wb)


def _name_only_both(
    store: MemoryStore,
    question: str,
    row: dict[str, Any],
    viewer: str | None = None,
    client_id: str = "fleet",
) -> bool:
    """R3-d2 (review K): `row` is a "both" match, and the only question words in its text or
    subject are person names that are also bot names (store._entity_named_bot_words). Reads
    the question, the row and the caller-visible entities only."""
    if row.get("matched_by") != "both":
        return False
    keep = frozenset(store._entity_named_bot_words(question, viewer=viewer, client_id=client_id))
    if not keep:
        return False
    text = f"{row['content']} {row.get('subject') or ''}"
    plain = set(_content_words(question)) & set(_content_words(text))
    with_names = set(_content_words(question, keep)) & set(_content_words(text, keep))
    return not plain and bool(with_names)


def owner_rule_line(row: dict[str, Any], tz: tzinfo | None) -> str:
    """The plain line shown with the owner's rule or decision under also (rule 11)."""
    return f"{owner_name_start()} said this in their own words on {when_words(row.get('created_at'), tz)}."


def subject_rival_for(
    question: str, current: dict[str, Any], outside: list[dict[str, Any]]
) -> dict[str, Any] | None:
    """R3-d2 (review R4, lowering only): a candidate outside the quoted series whose subject
    has at least two content words, all of them in the question, while the quoted memory's
    subject is not wholly in the question (an empty subject is not). The question names that
    row's subject, so the quoted row may be about something else ("Is the kids' dentist on
    Main Street?" quoting Tessa's dentist on Main Street). The best ranked such row, or None.
    Reads the question and the visible rows' subjects only."""
    q = _singular_words(question)
    cur = _singular_words(current.get("subject") or "")
    if cur and cur <= q:
        return None
    for row in outside:
        subj = _singular_words(row.get("subject") or "")
        if len(subj) >= 2 and subj <= q and subj != cur:
            return row
    return None


def owner_differs_line(row: dict[str, Any], tz: tzinfo | None) -> str:
    """The plain line shown with a bot note that may differ from the owner's own words."""
    return f"A bot noted on {when_words(row.get('created_at'), tz)} that it may differ."


def _lower(level: str) -> str:
    return CONFIDENCE_LEVELS[max(1, CONFIDENCE_LEVELS.index(level) - 1)]


def _brief_item(item: dict[str, Any], chars: int, tz: tzinfo | None) -> dict[str, str]:
    return {
        "said_by": _display_bot(item.get("source_bot")),
        "when": when_words(item.get("created_at"), tz),
        "text": snippet(item["content"], chars),
    }


def _also(
    groups: list[list[dict[str, Any]]],
    rival: dict[str, Any] | None,
    tz: tzinfo | None,
) -> list[dict[str, str]]:
    """Up to ALSO_MAX other matches. Never the quoted answer or any member of its series
    (groups[0]). Each other series is shown once, by its newest member. When a rule found a
    rival note (ambiguity or a newer note), it comes first, and its series is not shown again."""
    rows: list[dict[str, Any]] = []
    rival_group: set[str] = set()
    if rival is not None:
        rows.append(rival)
        for g in groups[1:]:
            if any(r["id"] == rival["id"] for r in g):
                rival_group = {r["id"] for r in g}
    for g in groups[1:]:
        if rival_group and g[0]["id"] in rival_group:
            continue
        rows.append(_newest_first(g)[0])
    out = [_brief_item(r, ALSO_CHARS, tz) for r in rows[:ALSO_MAX]]
    if rival is not None and rival.get("_owner_differs") and out:
        # R3-c P4: a bot note that may differ from the owner's own words says so.
        out[0]["note"] = owner_differs_line(rival, tz)
    elif rival is not None and rival.get("_owner_rule") and out:
        # R3-d2 (rule 11): the owner's own rule or decision that a bot note may go against.
        out[0]["note"] = owner_rule_line(rival, tz)
    return out


# R3-d2 (blind q27): a question in two parts is two questions joined by "and" where the second
# starts with one of these words ("who brings propane to the cabin and when are we closing it
# up?"). A first estimate.
PART_START_WORDS = frozenset(
    "who whom whose what when where which why how is are was were do does did can could will "
    "should".split()
)
_QUESTION_WORDS = frozenset("who whom whose what when where which why how".split())


def question_parts(question: str) -> list[str]:
    """The two parts of a question in two parts (see PART_START_WORDS), else []. Only the
    first such "and" splits."""
    m = re.search(r"\band\s+(" + "|".join(sorted(PART_START_WORDS)) + r")\b", question, re.IGNORECASE)
    if m is None:
        return []
    first, second = question[: m.start()].strip(" ,;"), question[m.start() + 3 :].strip()
    if not _part_words(first) or not _part_words(second):
        return []
    return [first, second]


def _part_words(text: str) -> set[str]:
    return {w for w in _singular_words(text) if w not in _QUESTION_WORDS}


def _prefix(word: str) -> str:
    return word[:4] if len(word) >= 4 else word


def missing_part(question: str, row: dict[str, Any]) -> str | None:
    """R3-d2 (blind q27, lowering only): the part of a question in two parts that the row does
    not answer: fewer than half of that part's content words are in the row's text or subject
    (words compared by their first four letters, so "closing" finds "close"). None when the
    question has one part, or the row covers both, or neither (then it is no answer to a
    two-part question at all, and the other rules decide). A crude test, kept simple on
    purpose: it can only lower the answer to "fairly sure"."""
    parts = question_parts(question)
    if not parts:
        return None
    have = {_prefix(w) for w in _singular_words(f"{row['content']} {row.get('subject') or ''}")}
    missing = []
    for part in parts:
        words = _part_words(part)
        hit = sum(_prefix(w) in have for w in words)
        if hit * 2 < len(words):
            missing.append(part)
    return missing[0] if len(missing) == 1 else None


def _dont_know(searched: dict[str, Any], why: str) -> dict[str, Any]:
    return {
        "status": "ok",
        "answer": None,
        "confidence": "don't know",
        "why": why,
        "disputed": False,
        "dispute": None,
        "answered": False,
        "said_by": None,
        "when": None,
        "source": None,
        "current": None,
        "earlier": [],
        "earlier_total": 0,
        "also": [],
        "related": [],
        "sources": None,
        "searched": searched,
    }


def related(
    store: MemoryStore,
    current: dict[str, Any],
    series_ids: set[str],
    common: frozenset[str],
    viewer: str | None,
    client_id: str,
    tz: tzinfo | None,
) -> list[dict[str, str]]:
    """Up to RELATED_MAX current memories that share an entity with the quoted memory, newest
    first, never a member of its series. The owner's entity and common entities do not count
    (the series rule). One SQL read with the caller's visibility (`_visible_clause`) and state
    (`_active_filter`) applied before ORDER BY and LIMIT, so in this read a hidden row never
    shows, never moves a row and never changes the count. It reads entity links only: no text
    search. Its input, the quoted memory, comes from recall, whose keyword order can still
    depend on hidden rows (CHANGELOG, R3-a2, review P1)."""
    ents = sorted(set(current.get("entities") or []) - common - {current_profile().owner_entity})
    if not ents:
        return []
    visible_sql, visible_params = store._visible_clause(viewer, client_id)
    skip = sorted(series_ids)
    rows = store._conn.execute(
        f"SELECT m.id, m.source_bot, m.created_at, m.content FROM memories m "
        f"WHERE {store._active_filter(False)}{visible_sql} "
        f"AND m.id IN (SELECT memory_id FROM memory_entities "
        f"WHERE entity_id IN ({','.join('?' * len(ents))})) "
        f"AND m.id NOT IN ({','.join('?' * len(skip))}) "
        "ORDER BY m.created_at DESC, m.id DESC LIMIT ?",
        (*visible_params, *ents, *skip, RELATED_MAX),
    ).fetchall()
    return [
        {
            "id": r["id"],
            "said_by": _display_bot(r["source_bot"]),
            "when": when_words(r["created_at"], tz),
            "text": snippet(_plain_content(r), RELATED_CHARS),
        }
        for r in rows
    ]


def series_sources(group: list[dict[str, Any]]) -> dict[str, Any]:
    """Receipts for the top series (only the members recall returned, so only rows the caller
    may see): how many different bots wrote them, whether any member is in the owner's own
    words, and their kinds. Information only: no confidence rule reads it (R3-a)."""
    return {
        "distinct_sayers": len({r.get("source_bot") for r in group}),
        "owner_words": any(r.get("provenance") == "owner_words" for r in group),
        "kinds": sorted({r["kind"] for r in group}),
    }


def unavailable_ask() -> dict[str, Any]:
    """The ask result when the store raised an error: the same keys as every answer, with
    status and confidence "unavailable". No error text: it could name the database or a row."""
    out = _dont_know({"entity": None, "range": None}, UNAVAILABLE_WHY)
    out["status"] = UNAVAILABLE
    out["confidence"] = UNAVAILABLE
    return out


def unavailable_brief(topic: str | None) -> dict[str, Any]:
    """The brief result when the store raised an error. text says so, so a bot that reads only
    text sees it. rules, recent and open are null, as is topic when one was asked for."""
    out: dict[str, Any] = {
        "status": UNAVAILABLE,
        "why": UNAVAILABLE_WHY,
        "text": UNAVAILABLE_WHY,
        "rules": None,
        "recent": None,
        "open": None,
        "how": list(how_lines()),
    }
    if topic is not None and topic.strip():
        out["topic"] = None
    return out


def _age_words(days: int) -> str:
    months = round(days / 30.4)
    if months >= 24:
        return f"about {round(days / 365)} years"
    return f"about {months} months"


def decide_confidence(
    store: MemoryStore,
    current: dict[str, Any],
    best: dict[str, Any],
    series_ids: set[str],
    items: list[dict[str, Any]],
    common: frozenset[str],
    disputed: bool,
    today: date | None,
    tz: tzinfo | None,
    date_tie: dict[str, Any] | None = None,
    asks_current: bool = False,
    *,
    series: list[dict[str, Any]] | None = None,
    changed_link: bool = False,
    past: bool = False,
    name_only_both: bool = False,
    subject_rival: dict[str, Any] | None = None,
    topic: Topic | None = None,
    reworded_link: bool = False,
    question: str = "",
    answer: bool = False,
) -> tuple[str, str, dict[str, Any] | None]:
    """(confidence, why, rival) for the quoted memory `current`.

    The base level comes from `_confidence` on the quoted memory. Then each rule below can only
    lower it. A rule that lowers the answer to "not sure" decides `why` on its own: the base
    sentence ("It matches the question by meaning and by words.") is dropped, so `why` never
    reads as support for an answer that is not sure.

      1. Older best match: the best match in the series is an older member whose cosine
         beats the current member's by more than ASK_OLDER_BEST_MARGIN (R3-c P6; with a
         missing cosine the rule still applies). One level down. Justification for the
         margin, which lets an answer stay one level higher: within the margin the cosines
         are a tie (the ambiguity rule uses the same width), and a newer value of one series
         is the answer to a question that does not name a date. A question with a past-value
         word is handled by rule 9, so the margin does not hide it (review R7).
         R3-d2 (review R3): when the series was joined only by `changed_value_series`
         (`changed_link`) and an older member matches better by any amount, not sure.
      2. Ambiguity: a note outside the series that passed recall's floor by meaning has a
         cosine within ASK_AMBIGUITY_MARGIN of the quoted note, either side. Not sure.
      3. Closer match: a note outside the series has a higher cosine. Not sure.
      4. Newer note: a note outside the series is newer than the quoted note and has the same
         subject, or passed recall's floor by meaning with a cosine at least the quoted cosine
         minus ASK_NEWER_MARGIN. Not sure. A newer note that only shares an entity other than
         the owner's lowers one level.
      5. Age cap: a plain fact or note written more than ASK_STALE_DAYS before `today` is at
         most "fairly sure", because an update can be missing from recall's candidates.
         Events, rules, decisions and preferences are exempt.
      6. Owner words (R3-c P4, made lowering only in R3-d2 after review R1): when the quoted
         memory is the owner's own rule or decision (`owner_governed`) and the rival of rules
         2 to 4 is a non-owner row about the same thing (`about_same_thing`), rules 2 to 4
         still lower the answer as they would for any memory ("not sure"); the rival comes
         first under also with the line "A bot noted on <date> that it may differ." and `why`
         says so. R3-c let such a rival leave the answer at "fairly sure"; the review showed
         an out-of-date owner decision ("We use Ace Plumbing", then a bot fact "Ace went out
         of business") answered at "fairly sure", so that raise is gone. A newer non-owner
         candidate about the same thing that no other rule used (for example one matched by
         words only) caps the answer at "fairly sure" and is shown the same way.

      7. Date tie (R3-c J): `date_tie` is a row of another series that ties the quoted
         series on the question-word keys of `date_order`, with at least one question word
         (build_ask sets it on the date path). Not sure: only the cosine chose. Rule 6 does not excuse it.

      8. Still true (R3-c, lowering only): `asks_current` (the question has a word of
         CURRENCY_WORDS or CURRENCY_PHRASES, see `asks_if_current`) and the quoted memory
         is a plain fact or note written more than ASK_STALE_DAYS before `today`. Not sure.

      9. Past value (R3-d2, review R7, lowering only): `past` (the question has a word of
         PAST_WORDS or PAST_PHRASES, see `asks_past_value`) and the quoted series has older
         members. Not sure, and `why` quotes the older member.

     10. Name only (R3-d2, review K, lowering only): `name_only_both` (the quoted memory is a
         "both" match whose only shared question word is a person's name that is also a bot's
         name). At most "fairly sure".

     11. Owner words, mirror (R3-d2, review R5, lowering only): the quoted memory is not the
         owner's own words, and an owner rule or decision outside its series (any match type)
         is about the same thing (`about_same_thing`) and may say something else
         (`may_differ`). Not sure; the owner's row comes first under also with the line
         "<owner> said this in their own words on <date>.".

     12. Subject named (R3-d2, review R4, lowering only): `subject_rival` (see
         `subject_rival_for`). Not sure; that row comes first under also.

     14. Two parts (R3-d2, blind q27, lowering only): the question is in two parts and the
         quoted memory answers only one (`missing_part`). At most "fairly sure", and `why`
         names the part.

     13. Reworded link (R3-d2 item 5, lowering only): `reworded_link` (the quoted series was
         joined by `reworded_series` alone). At most "fairly sure".

    Rule 6's "may differ" line and its cap apply only when the bot note may differ from the
    owner's row (`may_differ`, review R6): a note that agrees is shown without it.

     15. The owner's answer (`answer`, see `answer_first`): the quoted memory is the owner's
         newest answer to this question. build_ask then passes in `items` only its series and
         the candidates newer than it that are not owner answers: an older note cannot
         overrule the owner's newer answer, and another answer answers another question. The
         base is "sure" (unless a dispute holds it), and rule 1 and the age cap do not apply.
         Every other rule still lowers as usual: a newer note about the same thing may be an
         update, so it lowers the answer and comes first under also.

    `rival` is the note a rule found (ambiguity, closer match or newer note), shown first
    under also. For rule 6 it is a copy with the key "_owner_differs" set."""
    series = series if series is not None else [current]
    missing = missing_part(question, current) if question else None
    level, base_why = _confidence(store, current, disputed)
    if answer and not disputed:
        level = "sure"
        base_why = f"It is {owner_name()}'s own answer, and the newest one found to this question."
    base_level = level
    notes: list[str] = []
    rival: dict[str, Any] | None = None
    deciding: list[str] = []  # sentences of rules that set "not sure"

    def lower_to_not_sure(sentence: str) -> None:
        nonlocal level
        level = "not sure"
        deciding.append(sentence)

    owner_differs: dict[str, Any] | None = None
    is_owner = owner_governed(current)

    def excused(rows: list[dict[str, Any]]) -> bool:
        """Rule 6 (R3-d2: lowering only): when the quoted memory is the owner's own words and
        the rival is a non-owner row about the same thing, keep that row to be shown with the
        "may differ" line. It never stops the rule from lowering the answer: it returns False
        always, so each caller lowers as without rule 6."""
        nonlocal owner_differs
        if not is_owner or not rows or owner_differs is not None:
            return False
        top = max(rows, key=lambda r: r.get("cosine") or 0.0)
        if (top.get("provenance") != "owner_words" and about_same_thing(current, top, common, topic, wide=True)
                and may_differ(current, top)):
            owner_differs = top
        return False

    older_best = best is not current
    older_closer = older_best and (
        best.get("cosine") is None or current.get("cosine") is None
        or best["cosine"] > current["cosine"]
    )
    if older_best and best.get("cosine") is not None and current.get("cosine") is not None:
        older_best = best["cosine"] - current["cosine"] > ASK_OLDER_BEST_MARGIN
    if answer:
        older_best = older_closer = False  # rule 15: the newest answer wins
    if changed_link and older_closer:
        # R3-d2 (review R3): the series was joined only by changed_value_series, a guess, and
        # the question matches the older member better. Not sure.
        lower_to_not_sure(
            "The closest match is an older note, and the newer note was linked to it only "
            "because a value changed."
        )
    elif older_best and level != "not sure":
        level = _lower(level)
        notes.append("The closest match is an older note about the same item.")
        if level == "not sure":
            deciding.append(notes[-1])

    if date_tie is not None:
        rival = date_tie
        lower_to_not_sure("Two notes from that time match the words of the question equally well.")

    # R3-d2 items 2 and 3: a newer note about another topic, or another bot's note that says
    # the same thing, does not lower the answer (see `Topic`). Only when the quoted note
    # shares a content word with the question that is not a person's name: a note that has
    # nothing but a name in common with the question ("what's Marcus's blood type?" and
    # "Marcus likes his coffee black") is too weak a match to trust over another note.
    trusted = topic is not None and topic.covers(question, current)

    def not_an_update(row: dict[str, Any]) -> bool:
        return trusted and (topic.different(current, row) or topic.agrees(current, row))

    def agreeing(row: dict[str, Any]) -> bool:
        # R3-d2 item 3: another bot's note that says the same thing.
        return trusted and topic.agrees(current, row)

    cos_current = current.get("cosine")
    outside = [i for i in items if i["id"] not in series_ids]
    by_meaning = [
        i for i in outside
        if i.get("matched_by") in ("semantic", "both") and i.get("cosine") is not None
    ]
    if cos_current is not None and ASK_AMBIGUITY_MARGIN > 0:
        close = [i for i in by_meaning if abs(i["cosine"] - cos_current) <= ASK_AMBIGUITY_MARGIN
                 and not agreeing(i)]
        if close and not excused(close):
            rival = max(close, key=lambda i: i["cosine"])
            lower_to_not_sure("Two different notes match the question about equally well.")
    if rival is None and cos_current is not None:
        closer = [i for i in outside if (i.get("cosine") or 0.0) > cos_current and not agreeing(i)]
        if closer and not excused(closer):
            rival = max(closer, key=lambda i: i.get("cosine") or 0.0)
            lower_to_not_sure("Another note matches the question more closely by meaning.")

    newer_kind, newer_row = _newer_about_same(current, series_ids, items, common, not_an_update)
    newer_close = None
    if cos_current is not None:
        cands = [
            i for i in by_meaning
            if i["created_at"] > current["created_at"]
            and i["cosine"] >= cos_current - ASK_NEWER_MARGIN
            and not not_an_update(i)
        ]
        if cands:
            newer_close = max(cands, key=lambda i: i["cosine"])
    if newer_close is not None and excused([newer_close]):
        pass
    elif newer_kind is not None and newer_row is not None and excused([newer_row]):
        pass
    elif newer_close is not None:
        if rival is None:
            rival = newer_close
        lower_to_not_sure(
            f'A newer note may say something different: "{snippet(newer_close["content"], 100)}"'
        )
    elif newer_kind == "subject":
        # A newer note with the same subject is most likely the new state of this item
        # ("wifi renamed to ..."), so the quoted note may be out of date.
        lower_to_not_sure("A newer note about the same thing may say something else.")
    elif newer_kind == "entity":
        notes.append("A newer note about the same thing may say something else.")
        if level != "not sure":
            level = _lower(level)
            if level == "not sure":
                deciding.append(notes[-1])

    if is_owner and owner_differs is None:
        # Rule 6, lowering part: any newer candidate (any match type) that is not in the
        # owner's words and is about the same thing may say something else, so the answer is
        # never "sure" while it is shown.
        newer_bots = [
            i for i in outside
            if i["created_at"] > current["created_at"] and i.get("provenance") != "owner_words"
            and about_same_thing(current, i, common, topic, wide=True) and may_differ(current, i)
        ]
        if newer_bots:
            owner_differs = max(newer_bots, key=lambda r: (r.get("cosine") or 0.0, r["created_at"]))

    if owner_differs is not None:
        if level == "sure":
            level = "fairly sure"
        line = owner_differs_line(owner_differs, tz)
        notes.append(line)
        if level == "not sure":
            deciding.append(line)
        if rival is None or rival["id"] == owner_differs["id"]:
            rival = dict(owner_differs, _owner_differs=True)

    if not is_owner:
        # Rule 11 (R3-d2, review R5, lowering only): the mirror of rule 6. An owner rule or
        # decision about the same thing (any match type) that may say something else than the
        # quoted note: not sure, and the owner's row comes first under also.
        owners = [
            i for i in outside
            if owner_governed(i) and about_same_thing(current, i, common, topic, wide=True)
            and may_differ(i, current)
        ]
        if owners:
            top_owner = max(owners, key=lambda r: (r.get("cosine") or 0.0, r["created_at"]))
            rival = dict(top_owner, _owner_rule=True)
            lower_to_not_sure(
                f"{owner_name_start()}'s own rule or decision about this may say something else."
            )

    if subject_rival is not None:
        # Rule 12 (R3-d2, review R4, lowering only): see `subject_rival_for`.
        rival = subject_rival
        lower_to_not_sure("Another note's subject is named in the question, and this note's is not.")

    if past and len(series) > 1 and level != "not sure":
        # Rule 9 (R3-d2, review R7, lowering only).
        older = best if best is not current else series[1]
        lower_to_not_sure(
            f'The question may ask about an earlier value: "{snippet(older["content"], 100)}"'
        )

    if missing is not None and level in ("sure", "fairly sure"):
        # Rule 14 (R3-d2, blind q27, lowering only): see `missing_part`.
        level = "fairly sure"
        notes.append(f'The question has two parts; this note may not answer "{snippet(missing, 80)}".')

    if reworded_link and level == "sure":
        # Rule 13 (R3-d2 item 5, lowering only): see `reworded_series`.
        level = "fairly sure"
        notes.append("The newer note was linked to the older one by its topic and a changed value.")

    if name_only_both and level == "sure":
        # R3-d2 (review K, lowering only): the only question word that matched is a person's
        # name that is also a bot's name (store._entity_named_bot_words), so the "both" match
        # rests on one name.
        level = "fairly sure"
        notes.append("Only a name in the question matched its words.")

    if asks_current and level != "not sure" and today is not None and current.get("kind") in PLAIN_KINDS:
        written = local_time(current.get("created_at"), tz)
        if written is not None and (today - written.date()).days > ASK_STALE_DAYS:
            age = _age_words((today - written.date()).days)
            lower_to_not_sure(
                f"The question asks if this is still true, and this note is {age} old."
            )

    if level == "sure" and not answer and today is not None and current.get("kind") in PLAIN_KINDS:
        written = local_time(current.get("created_at"), tz)
        if written is not None and (today - written.date()).days > ASK_STALE_DAYS:
            level = "fairly sure"
            age = _age_words((today - written.date()).days)
            notes.append(f"This note is {age} old, and nothing newer was found.")

    if level == "not sure" and base_level != "not sure":
        why = " ".join(dict.fromkeys(deciding))
    else:
        why = " ".join([base_why, *dict.fromkeys(notes + deciding)])
    return level, why, rival


def build_ask(
    store: MemoryStore,
    question: str,
    candidates: list[dict[str, Any]],
    *,
    entity: str | None,
    viewer: str | None,
    client_id: str,
    span: DateRange | None,
    tz: tzinfo | None = None,
    with_dispute: bool = True,
    today: date | None = None,
) -> dict[str, Any]:
    """The answer from recall's candidates (already limited to what the caller may see).
    `span` is the question's date range (cues.date_range). `today` is the local date for the
    age cap (store.ask always passes it; without it the age cap is skipped). Caller holds the
    store lock."""
    conn = store._conn
    common = common_entities(store, viewer, client_id)
    persons = person_entities(store)
    entity_name: str | None = None
    boost_id: str | None = None
    if entity:
        row = resolve_entity(conn, entity)
        if row is not None and not store._can_view_entity(row["id"], viewer, client_id):
            row = None
        entity_name = row["name"] if row else None
    else:
        cued = [
            e
            for e in entity_cues(question, EntityMatcher(conn))
            if e not in common and store._can_view_entity(e, viewer, client_id)
        ]
        if len(cued) == 1:
            boost_id = cued[0]
            row = resolve_entity(conn, boost_id)
            entity_name = row["name"] if row else None
    searched = {"entity": entity_name, "range": span.as_dict() if span else None}

    items = list(candidates)
    if span is not None:
        items = [i for i in items if (d := row_day(i, tz)) is not None and span.contains(d)]
        if not items:
            # R3-d2 (blind q23): recall's candidates hold no row of that range (a note can say
            # "Outback" where the question says "car"). Read the range itself, with the one
            # entity the question names (or the caller passed) when there is one, before
            # saying "don't know". Same visibility as recall; the rows are matched "recent",
            # so the answer is at most "not sure".
            items = store.rows_in_range(
                span.start, span.end, entity=entity or boost_id, viewer=viewer,
                client_id=client_id, limit=DATE_POOL, tz=tz,
            )
        keep = frozenset(store._entity_named_bot_words(question, viewer=viewer, client_id=client_id))
        items = date_order(items, span.without_phrase(question), keep)
    else:
        items = meaning_order(items)
    if not items:
        if span is not None:
            return _dont_know(searched, f"None of the best matches is {span.describe()}.")
        return _dont_know(searched, "Nothing relevant is stored.")
    if boost_id is not None:
        items = boost(items, boost_id)
    names = entity_name_words(store, items)
    topic = Topic(
        store._note_vectors([i["id"] for i in items]), common, persons, names,
        store.recall_floor.hard,
    )
    chosen: dict[str, Any] | None = None
    if span is None:
        items = owner_lift(items, common, topic)
        items, chosen = answer_first(items, question, topic, store.recall_floor.hard)

    groups = group_series(items, common, persons, names, topic)
    top_group = groups[0]
    best = top_group[0]  # the best ranked member: groups keep the order above
    ordered = _newest_first(top_group)
    current = ordered[0]
    # Rule 15: the owner's newest answer is quoted (a newer bot note in its own series would be
    # the current value instead, and then the usual rules apply).
    answer = chosen is not None and current is chosen
    # The dispute is always computed (from flags whose memories the caller may all see), so
    # the confidence drops. Its text is left out when the token may not call review_cards.
    series_ids = {r["id"] for r in top_group}
    shown_related = related(store, current, series_ids, common, viewer, client_id, tz)
    dispute = _dispute(
        store, current["id"], viewer, client_id,
        frozenset(i["id"] for i in items) | frozenset(r["id"] for r in shown_related),
    )
    date_tie = None
    if span is not None and len(groups) > 1:
        # R3-c J: on the date path the rows are in date_order. When the best row of the next
        # series has the same question-word keys as the quoted series' best row, and at least
        # one question word, only the cosine chose between two rows the words cannot tell
        # apart. With no question word in either, the cosine rules decide as without a date.
        word_key = date_word_key(span.without_phrase(question), keep)
        tied = word_key(groups[1][0])
        if tied[0] >= 1 and tied == word_key(best):
            date_tie = groups[1][0]
    links = [(a, b) for n, a in enumerate(top_group) for b in top_group[n + 1:]]
    changed_link = any(not same_series(a, b, common, persons) for a, b in links)
    # R3-d2 item 5: a series joined by reworded_series alone is a guess.
    reworded_link = any(
        not same_series(a, b, common, persons) and not changed_value_series(a, b, persons, names)
        for a, b in links
    )
    weighed = items
    if answer:
        # Rule 15: older notes cannot overrule the owner's newer answer, and another owner
        # answer answers another question (answer_first chose this one for this question).
        weighed = [
            i for i in items
            if i["id"] in series_ids
            or (i["created_at"] > current["created_at"] and not is_owner_answer(i))
        ]
    confidence, why, rival = decide_confidence(
        store, current, best, series_ids, weighed, common, dispute is not None, today, tz,
        date_tie=date_tie, asks_current=asks_if_current(question),
        series=ordered, changed_link=changed_link, past=asks_past_value(question),
        name_only_both=_name_only_both(store, question, current, viewer=viewer, client_id=client_id),
        subject_rival=subject_rival_for(
            question, current, [i for i in items if i["id"] not in series_ids]
        ),
        topic=topic, reworded_link=reworded_link, question=question, answer=answer,
    )
    said_by = _display_bot(current.get("source_bot"))
    when = when_words(current.get("created_at"), tz)
    text = snippet(current["content"], ANSWER_CHARS)
    return {
        "status": "ok",
        "answer": _sentence(f"{said_by} noted on {when}: {text}")
        + _earlier_tail(current, ordered[1:], tz, today),
        "confidence": confidence,
        "why": why,
        "disputed": dispute is not None,
        "dispute": dispute if with_dispute else None,
        # Check before asking: true when the owner already answered this question and nothing
        # newer or disputed puts that in doubt (rule 15 at "sure"). A bot that sees it uses
        # the answer and does not ask the owner again.
        "answered": answer and confidence == "sure" and dispute is None,
        "said_by": said_by,
        "when": when,
        "source": source_words(current.get("provenance")),
        "current": {
            "id": current["id"],
            "said_by": said_by,
            "when": when,
            "source": source_words(current.get("provenance")),
            "text": text,
        },
        "earlier": [
            {"id": r["id"], **_brief_item(r, EARLIER_CHARS, tz)}
            for r in ordered[1:1 + EARLIER_MAX]
        ],
        # How many earlier values recall found (rows the caller may see), so a bot knows when
        # `earlier` shows only the newest of them.
        "earlier_total": len(ordered) - 1,
        "also": _also(groups, rival, tz),
        "related": shown_related,
        "sources": series_sources(top_group),
        "searched": searched,
    }


# ---------------------------------------------------------------- brief


def _plain_content(row: Any) -> str:
    raw = str(row["content"])
    return decrypt_content(raw, memory_id=str(row["id"])) if is_encrypted(raw) else raw


def _escape_like(term: str) -> str:
    return re.sub(r"([\\%_])", r"\\\1", term)


def _governed_item(row: Any, chars: int, tz: tzinfo | None) -> dict[str, str]:
    return {
        "kind": row["kind"],
        "said_by": _display_bot(row["source_bot"]),
        "when": when_words(row["created_at"], tz),
        "text": snippet(_plain_content(row), chars),
    }


def _text_line(row: Any, chars: int, tz: tzinfo | None) -> str:
    """One memory as a line of brief's text: "[YYYY-MM-DD] Name: text". The day is the same
    local day as `when` (dates.local_day)."""
    return (
        f"[{local_day(row['created_at'], tz)}] {_display_bot(row['source_bot'])}: "
        f"{snippet(_plain_content(row), chars)}"
    )


def build_brief(
    store: MemoryStore,
    *,
    viewer: str | None,
    client_id: str,
    topic: str | None,
    topic_hits: list[dict[str, Any]] | None,
    now: datetime,
    denied: frozenset[str] = frozenset(),
    tz: tzinfo | None = None,
) -> dict[str, Any]:
    """The catch-up. Caller holds the store lock. `topic_hits` are recall's results for the
    topic (None without a topic).

    `denied` is the token's denied tools. brief never shows what those tools would: `rules`
    and the topic's `decisions` are null when decisions is denied, `open` is null when
    review_cards is denied, and `recent` and the topic's `hits` are null when recall is denied
    (recent is what recall returns for an empty query). The keys stay; the text leaves those
    parts out."""
    from recallkeeper_mcp.bubbles import PRIORITY_TAGS
    from recallkeeper_mcp.cards import review_cards
    from recallkeeper_mcp.scopes import current_call_scope

    conn = store._conn
    visible_sql, visible_params = store._visible_clause(viewer, client_id)
    active_project = current_call_scope().project
    current = "m.forgotten_at IS NULL AND m.superseded_by IS NULL AND m.hidden_by IS NULL"
    governed = "m.kind IN ('rule', 'decision') AND m.note = 0"
    rules: list[dict[str, str]] | None = None
    rule_lines: list[str] | None = None
    if "decisions" not in denied:
        if active_project is None:
            rules_rows = conn.execute(
                f"SELECT m.* FROM memories m WHERE {current} AND {governed} "
                f"AND m.provenance = 'owner_words'{visible_sql} "
                "ORDER BY m.created_at DESC, m.id DESC LIMIT ?",
                (*visible_params, BRIEF_RULES),
            ).fetchall()
        else:
            from recallkeeper_mcp.site_profile import current_profile

            topic_norm = " ".join((topic or "").lower().split())
            owning_teams = current_profile().teams_for_project(active_project)
            case_parts = ["WHEN m.scope = 'project' AND m.scope_key = ? THEN 0"]
            case_params: list[Any] = [active_project]
            next_tier = 1
            if owning_teams:
                t_marks = ",".join("?" * len(owning_teams))
                case_parts.append(
                    f"WHEN m.scope = 'team' AND m.scope_key IN ({t_marks}) THEN {next_tier}"
                )
                case_params.extend(owning_teams)
                next_tier += 1
            if topic_norm:
                match_sql = "LOWER(TRIM(m.subject)) IN (?, ?)"
                case_params.extend((active_project, topic_norm))
            else:
                match_sql = "LOWER(TRIM(m.subject)) = ?"
                case_params.append(active_project)
            case_parts.append(
                f"WHEN {match_sql} "
                "OR EXISTS (SELECT 1 FROM json_each(m.tags) je "
                f"WHERE LOWER(CAST(je.value AS TEXT)) IN (?, 'global')) THEN {next_tier}"
            )
            case_params.append(active_project)
            else_tier = next_tier + 1
            rules_rows = conn.execute(
                f"SELECT m.* FROM memories m WHERE {current} AND {governed} "
                f"AND m.provenance = 'owner_words'{visible_sql} "
                f"ORDER BY CASE {' '.join(case_parts)} ELSE {else_tier} END, "
                "CASE WHEN m.kind = 'rule' THEN 0 ELSE 1 END, "
                "m.created_at DESC, m.id DESC LIMIT ?",
                (*visible_params, *case_params, BRIEF_RULES),
            ).fetchall()
        rules = [_governed_item(r, RULE_CHARS, tz) for r in rules_rows]
        rule_lines = [_text_line(r, RULE_CHARS, tz) for r in rules_rows]
    recent: list[dict[str, str]] | None = None
    recent_lines: list[str] = []
    if "recall" not in denied:
        since = (now.astimezone(timezone.utc) - timedelta(days=RECENT_DAYS)).replace(microsecond=0)
        if active_project is None:
            recent_rows = conn.execute(
                f"SELECT m.* FROM memories m WHERE {current} AND NOT ({governed}) "
                f"AND m.sensitivity = 'normal' AND m.created_at >= ?{visible_sql} "
                "ORDER BY m.created_at DESC, m.id DESC LIMIT ?",
                (since.isoformat(), *visible_params, BRIEF_RECENT),
            ).fetchall()
        else:
            likes = " OR ".join("m.tags LIKE ? ESCAPE '\\'" for _tag in PRIORITY_TAGS)
            tag_params = [f'%"{_escape_like(tag)}"%' for tag in PRIORITY_TAGS]
            tag_order = "CASE " + " ".join(
                f"WHEN m.tags LIKE ? ESCAPE '\\' THEN {i}" for i, _tag in enumerate(PRIORITY_TAGS)
            ) + f" ELSE {len(PRIORITY_TAGS)} END"
            recent_rows = conn.execute(
                f"SELECT m.* FROM memories m WHERE {current} AND NOT ({governed}) "
                f"AND m.sensitivity = 'normal'{visible_sql} "
                "AND ((m.scope = 'project' AND m.scope_key = ?) "
                "OR (m.scope = 'shared' AND (LOWER(TRIM(m.subject)) = ? "
                "OR EXISTS (SELECT 1 FROM json_each(m.tags) je "
                "WHERE LOWER(CAST(je.value AS TEXT)) = ?)))) "
                f"AND (({likes}) OR m.created_at >= ?) "
                f"ORDER BY {tag_order}, "
                "CASE WHEN m.scope = 'project' THEN 0 ELSE 1 END, "
                "m.created_at DESC, m.id DESC LIMIT ?",
                (
                    *visible_params,
                    active_project,
                    active_project,
                    active_project,
                    *tag_params,
                    since.isoformat(),
                    *tag_params,
                    BRIEF_RECENT,
                ),
            ).fetchall()
        recent = [
            {
                "kind": "note" if r["note"] else r["kind"],
                "said_by": _display_bot(r["source_bot"]),
                "when": when_words(r["created_at"], tz),
                "text": snippet(_plain_content(r), RECENT_CHARS),
            }
            for r in recent_rows
        ]
        recent_lines = [_text_line(r, RECENT_CHARS, tz) for r in recent_rows]
    open_: dict[str, Any] | None = None
    if "review_cards" not in denied:
        cards = review_cards(
            store, limit=BRIEF_OPEN_TOP, viewer=viewer, client_id=client_id, with_last_run=False
        )
        open_ = {
            "cards": cards["pending_cards"],
            "top": [snippet(c["headline"], HEADLINE_CHARS) for c in cards["cards"][:BRIEF_OPEN_TOP]],
        }
    out: dict[str, Any] = {
        "status": "ok",
        "why": None,  # one sentence when status is unavailable, so the keys never change
        "text": "",
        "rules": rules,
        "recent": recent,
        "open": open_,
        "how": list(how_lines()),
    }
    topic_block: dict[str, Any] | None = None
    topic_lines: list[str] | None = None
    if topic is not None and topic.strip():
        decisions: list[dict[str, str]] | None = None
        if "decisions" not in denied:
            like = f"%{_escape_like(topic.strip().lower()[:TOPIC_MATCH_CHARS])}%"
            dec_rows = conn.execute(
                f"SELECT m.* FROM memories m WHERE {current} AND {governed} "
                f"AND LOWER(m.subject) LIKE ? ESCAPE '\\'{visible_sql} "
                "ORDER BY m.created_at DESC, m.id DESC LIMIT ?",
                (like, *visible_params, BRIEF_TOPIC_DECISIONS),
            ).fetchall()
            decisions = [
                {**_governed_item(r, RULE_CHARS, tz), "source": source_words(r["provenance"])}
                for r in dec_rows
            ]
            topic_lines = [_text_line(r, RULE_CHARS, tz) for r in dec_rows]
        hits: list[dict[str, str]] | None = None
        if "recall" not in denied:
            hit_rows = (topic_hits or [])[:BRIEF_TOPIC_HITS]
            hits = [{"kind": h["kind"], **_brief_item(h, RECENT_CHARS, tz)} for h in hit_rows]
            topic_lines = (topic_lines or []) + [_text_line(h, RECENT_CHARS, tz) for h in hit_rows]
        topic_block = {"topic": snippet(topic.strip(), TOPIC_SHOW_CHARS), "hits": hits, "decisions": decisions}
        out["topic"] = topic_block
    out["text"] = _brief_text(
        rule_lines, recent_lines, open_,
        topic_block["topic"] if topic_block else None, topic_lines,
    )
    return out


def _brief_text(
    rule_lines: list[str] | None,
    recent_lines: list[str],
    open_: dict[str, Any] | None,
    topic: str | None,
    topic_lines: list[str] | None,
) -> str:
    """Plain text of at most BRIEF_TEXT_CHARS characters. The open questions and the how lines
    always fit. The other lines are added in order while they fit. A part that is None (its
    tool is denied) is left out. Every line that shows a memory starts with
    "[YYYY-MM-DD] Name:" (see `_text_line`)."""
    if open_ is None:
        open_lines: list[str] = []
    elif open_["cards"]:
        n = open_["cards"]
        noun = "question" if n == 1 else "questions"
        open_lines = [f"Open review {noun} for {owner_name()}: {n}."]
        open_lines += [f"- {h}" for h in open_["top"]]
        open_lines.append(f"Call review_cards and ask {owner_name()} in plain words.")
    else:
        open_lines = [f"No open review questions for {owner_name()}."]
    how_block = ["How to use memory:"] + [f"- {h}" for h in how_lines()]
    fixed = "\n".join(open_lines + how_block)
    budget = BRIEF_TEXT_CHARS - len(fixed) - 2

    sections: list[list[str]] = []
    if rule_lines is None:
        pass
    elif rule_lines:
        sections.append([f"Rules and decisions in {owner_name()}'s own words:", *rule_lines])
    else:
        sections.append([f"No rules or decisions in {owner_name()}'s own words."])
    if recent_lines:
        sections.append([f"New in the last {RECENT_DAYS} days:", *recent_lines])
    if topic is not None and topic_lines is not None:
        lines = [f"About {topic}:", *topic_lines]
        if len(lines) == 1:
            lines.append("Nothing is stored about this.")
        sections.append(lines)

    kept: list[str] = []
    used = 0
    for lines in sections:
        head, body = lines[0], lines[1:]
        if used + len(head) + 1 > budget:
            break
        part = [head]
        size = len(head) + 1
        for line in body:
            if used + size + len(line) + 1 > budget:
                break
            part.append(line)
            size += len(line) + 1
        if len(part) == 1 and body:
            break  # a heading with no line under it says nothing
        kept.extend(part)
        used += size
    return "\n".join(kept + ["", fixed]) if kept else fixed
