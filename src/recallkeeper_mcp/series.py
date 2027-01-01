"""Routine updates: a newer memory that restates the same item with a new amount.

A bill, a price or a balance changes over time. When a later memory repeats an earlier one
with only the amount changed, that is an update, not a disagreement. The audit must not ask
the owner about it, and a read tool may present the newest amount as current and the earlier
amounts as history.

The test is deliberately strict. A pair counts as a routine update only when ALL of these hold:

  1. the only kind of value that differs is money;
  2. both memories are plain facts or notes (never a rule, a decision or a preference);
  3. they share an entity that is not on most memories;
  4. the newer one is later than the older one: written at least a day after it, or naming
     different dates;
  5. they are the same item: the same subject, or the same wording once every value is masked,
     or an amount with the same label (words written around it) that has a new value.

Anything else stays a conflict, and the owner sees it as a card. The thresholds below are a
first estimate and are meant to be tuned from the audit's own counts.
"""

from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
from typing import Any

from recallkeeper_mcp.dates import find_dates

UPDATE_TYPES = ("money",)
PLAIN_KINDS = ("fact", "note")
MIN_UPDATE_GAP = timedelta(hours=24)
MIN_JACCARD = 0.5
MIN_CONTAINMENT = 0.75
MIN_SHARED_WORDS = 3

_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
_PHONE = re.compile(r"(?<!\d)(?:\(\d{3}\)\s?|\d{3}[-.\s])\d{3}[-.\s]\d{4}(?!\d)")
_MONEY = re.compile(r"\$\s?\d[\d,]*(?:\.\d+)?")
_PCT = re.compile(r"\d+(?:\.\d+)?\s?%")
_ID = re.compile(r"(?<![\d/.\-$])\d{7,}(?![\d/\-])")
_NUMBER = re.compile(r"\d+(?:st|nd|rd|th)?")
_MONTH = re.compile(
    r"\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|"
    r"sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\b\.?",
    re.IGNORECASE,
)
_WORD = re.compile(r"[a-z][a-z'-]{2,}")
_STOP = frozenset(
    "the and for with that this from are was were has have had not but its into over after "
    "before than then they them their there which will would should could also only just "
    "about per each all any one two new old now still more most been being out off our his "
    "her him she you your".split()
)


# Words that say an amount is a payment but not which one. A shared label needs a word outside
# this list, so "mortgage monthly payment" and "car monthly payment" are not one item.
_GENERIC_LABEL_WORDS = frozenset(
    "amount total due monthly weekly yearly annual quarterly payment payments paid pay pays cost "
    "costs price fee fees charge charges balance bill bills rate about approximately now current "
    "latest new old per month year week statement shows show was were not number account id code".split()
)
LABEL_WORDS = 2


def _stem(word: str) -> str:
    return word[:-1] if len(word) > 4 and word.endswith("s") and not word.endswith("ss") else word


def _norm_numeric(value: str) -> str:
    """Normalize money/percent text while keeping decimal points and dropping trailing zeros."""
    compact = re.sub(r"[,\s]", "", value)
    m = re.match(r"^([^\d]*)(\d+(?:\.\d+)?)(.*)$", compact)
    if not m:
        return compact
    prefix, num_text, suffix = m.groups()
    try:
        text = format(Decimal(num_text), "f")
    except InvalidOperation:
        return compact
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return f"{prefix}{text or '0'}{suffix}"


def value_labels(text: str) -> list[tuple[str, str, frozenset[str]]]:
    """Each amount, percent and long id in the text: (kind, value, label). The label is the last
    two content words before the value."""
    found = []
    for kind, rx in (("money", _MONEY), ("percent", _PCT), ("id", _ID)):
        for m in rx.finditer(text):
            raw = m.group(0)
            norm = re.sub(r"[,\s]", "", raw) if kind == "id" else _norm_numeric(raw)
            found.append((m.start(), kind, norm, m))
    found.sort(key=lambda f: f[0])
    out = []
    for start, kind, value, _m in found:
        before = text[max(0, start - 256) : start]
        for rx in (_EMAIL, _PHONE, _MONEY, _PCT, _ID, _MONTH, _NUMBER):
            before = rx.sub(" ", before)
        words = [_stem(w) for w in _WORD.findall(before.lower()[-80:]) if w not in _STOP]
        out.append((kind, value, frozenset(words[-LABEL_WORDS:])))
    return out


def amount_labels(text: str) -> list[tuple[str, frozenset[str]]]:
    """The dollar amounts of value_labels, as (value, label)."""
    return [(value, label) for kind, value, label in value_labels(text) if kind == "money"]


def _labels_match(a: frozenset[str], b: frozenset[str]) -> bool:
    """The same label: equal, or one inside the other, and sharing a word that names the value."""
    common = a & b
    return bool(common - _GENERIC_LABEL_WORDS) and (a <= b or b <= a)


def _labels_say_different_items(older_text: str, newer_text: str) -> bool:
    """Every value in both texts has a label that names it, and no label matches.

    Then similar wording around the values means little: "water bill $82" and "electric bill
    $140" in two near-identical notes are two payments."""
    old, new = value_labels(older_text), value_labels(newer_text)
    if not old or not new:
        return False
    if any(not (label - _GENERIC_LABEL_WORDS) for _k, _v, label in [*old, *new]):
        return False
    return not any(_labels_match(a, b) for ka, _va, a in old for kb, _vb, b in new if ka == kb)


def same_labelled_value_changed(older_text: str, newer_text: str) -> bool:
    """A value in the newer text has the same kind and label as a value in the older text and a
    different value: the same payment or figure, with a new number."""
    old, new = value_labels(older_text), value_labels(newer_text)
    for ka, va, a in old:
        for kb, vb, b in new:
            if ka == kb and va != vb and _labels_match(a, b):
                return True
    return False


def item_words(text: str) -> frozenset[str]:
    """The words that name the item, with every amount, date, id and contact detail removed."""
    masked = text
    for rx in (_EMAIL, _PHONE, _MONEY, _PCT, _MONTH, _NUMBER):
        masked = rx.sub(" ", masked)
    words = set()
    for w in _WORD.findall(masked.lower()):
        if w in _STOP:
            continue
        words.add(w[:-1] if len(w) > 4 and w.endswith("s") and not w.endswith("ss") else w)
    return frozenset(words)


def wording_similarity(a: str, b: str) -> tuple[float, float, int]:
    """Jaccard overlap, containment of the smaller set, and the number of shared words."""
    wa, wb = item_words(a), item_words(b)
    if not wa or not wb:
        return 0.0, 0.0, 0
    shared = len(wa & wb)
    return shared / len(wa | wb), shared / min(len(wa), len(wb)), shared


def _when(row: dict[str, Any]) -> datetime | None:
    try:
        parsed = datetime.fromisoformat(str(row["created_at"]))
    except (KeyError, ValueError):
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def _named_dates(text: str) -> set[str]:
    return {f.iso for f in find_dates(text)}


def is_later_update(older: dict[str, Any], newer: dict[str, Any]) -> bool:
    """The newer memory was written a day or more after the older one, or names other dates."""
    t_old, t_new = _when(older), _when(newer)
    if t_old is not None and t_new is not None and t_new - t_old >= MIN_UPDATE_GAP:
        return True
    d_old, d_new = _named_dates(older["content"]), _named_dates(newer["content"])
    return bool(d_old) and bool(d_new) and not (d_old & d_new)


def same_item(older: dict[str, Any], newer: dict[str, Any]) -> bool:
    """The two memories describe one item.

    In order: an amount with one label and a new value says yes. Amounts that all carry a label
    naming their payment, with no label in common, say no, whatever the subject or wording. Then
    the same subject says yes, and the same wording once values are masked says yes."""
    if same_labelled_value_changed(older["content"], newer["content"]):
        return True
    if _labels_say_different_items(older["content"], newer["content"]):
        return False
    subj_old, subj_new = (older.get("subject") or "").strip().lower(), (newer.get("subject") or "").strip().lower()
    if subj_old and subj_old == subj_new:
        return True
    jaccard, containment, shared = wording_similarity(older["content"], newer["content"])
    return shared >= MIN_SHARED_WORDS and jaccard >= MIN_JACCARD and containment >= MIN_CONTAINMENT


def routine_checks(
    older: dict[str, Any],
    newer: dict[str, Any],
    differs_on: list[str],
    shares_entity: bool,
) -> dict[str, bool]:
    """Each condition of a routine update on its own, so the audit can count which one fails."""
    return {
        "money_only": tuple(differs_on) == UPDATE_TYPES,
        "entity": bool(shares_entity),
        "plain": older["effective_kind"] in PLAIN_KINDS and newer["effective_kind"] in PLAIN_KINDS,
        "later": is_later_update(older, newer),
        "item": same_item(older, newer),
    }


def is_routine_update(
    older: dict[str, Any],
    newer: dict[str, Any],
    differs_on: list[str],
    shares_entity: bool,
) -> bool:
    """Whether `newer` is a routine update of `older` and so no conflict.

    `older` and `newer` are memory rows with content, effective_kind, created_at and subject.
    `differs_on` is what audit.differing_types found. `shares_entity` is True when they share
    an entity that is not on most memories.
    """
    return all(routine_checks(older, newer, differs_on, shares_entity).values())
