"""Automatic entity learning (R3-b item 8). Rules only, no model. Runs in the nightly upkeep.

Entity names are visible to every viewer, so names are learned ONLY from current memories of
normal sensitivity (never from a medical or id row, never from a summary note). A restricted
viewer therefore sees the same entities as if the private rows did not exist.

A candidate name is a run of 1 to 3 capitalized words (each an upper-case letter and then lower
case letters; a possessive 's is dropped) that:
  - does not start a sentence (the first word of the text, or a word after . ! ? : ; or a new
    line, is never part of a candidate),
  - has no word in the stop list (days, months, titles, bot names, the owner, common words),
  - is not already an entity name or alias, and does not contain one.
It becomes a new entity (source auto, type thing: the conservative guess) only when it is found
in at least MIN_ROWS rows, written by at least MIN_BOTS different bots, on at least MIN_DAYS
different days. Its rows are linked (add_entity), and an entity_added receipt is written.

Clear variant: a one-word candidate that is the first or last word of exactly ONE existing
person or org entity becomes an alias of that entity instead (alias_added receipt), with the same
evidence thresholds. Two entities sharing the word is ambiguous: nothing is done and it is
counted. Undo removes the learned name or alias and blocks it from being learned again.
"""

from __future__ import annotations

import re
from collections import defaultdict
from datetime import date
from typing import TYPE_CHECKING, Any

from recallkeeper_mcp.scopes import shared_only_sql
from recallkeeper_mcp.entities import EntityMatcher, add_entity, norm_text, slugify, update_entity

if TYPE_CHECKING:
    from recallkeeper_mcp.store import MemoryStore

MIN_ROWS = 3
MIN_BOTS = 2
MIN_DAYS = 2
MAX_WORDS = 3

_STOP = frozenset(
    """
    monday tuesday wednesday thursday friday saturday sunday today tomorrow yesterday tonight
    january february march april may june july august september october november december
    jan feb mar apr jun jul aug sep sept oct nov dec
    mr mrs ms dr st mt prof sir madam mom dad mum mama papa grandma grandpa aunt uncle
    i i'm im ok okay yes no not and or but the a an of in on at to for with from by
    he she they we you it his her their our my your its this that these those there here
    please thanks thank note notes update updated reminder todo summary recallkeeper owner
    am pm usd eur gbp tv pdf url id ids pin sms email phone
    north south east west new old big small
    christmas thanksgiving halloween easter hanukkah ramadan diwali eid
    english spanish french german italian chinese japanese korean american british canadian
    internet wifi covid zoom google amazon apple netflix uber
    """.split()
)

_WORD = re.compile(r"[A-Z][a-z]+(?:['’][a-z]+)?")


def _stop_words() -> frozenset[str]:
    from recallkeeper_mcp.store_fts import _current_common_words

    return _STOP | _current_common_words()


def candidates_in(text: str, stop: frozenset[str]) -> set[str]:
    """The candidate names in one text (see the module docstring)."""
    out: set[str] = set()
    run: list[str] = []
    too_long = False

    def end_run() -> None:
        nonlocal too_long
        if run and not too_long and len(run) <= MAX_WORDS:
            out.add(" ".join(run))
        run.clear()
        too_long = False

    sentence_start = True
    last_end = 0
    for m in re.finditer(r"\S+", text):
        if "\n" in text[last_end:m.start()]:
            sentence_start = True
        last_end = m.end()
        raw = m.group(0)
        trimmed = raw.rstrip("\"')]}")
        ends_sentence = trimmed.endswith((".", "!", "?", ":", ";"))
        ends_clause = ends_sentence or trimmed.endswith(",")
        core = re.sub(r"['\u2019]s$", "", raw.strip("\"'()[]{}.,!?:;"))
        shaped = bool(_WORD.fullmatch(core))
        if shaped and (sentence_start or core.lower() in stop):
            # A capital that starts a sentence, or a stop word with a capital ("Old", "Juno"),
            # cannot be told from part of a longer name, so the whole capitalized run around it
            # is no candidate ("Juno Smith ...", "Grand Old Harbor").
            run.clear()
            too_long = True
        elif not shaped:
            end_run()
        else:
            run.append(core)
            too_long = too_long or len(run) > MAX_WORDS
        if ends_clause:
            end_run()
        sentence_start = ends_sentence
    end_run()
    return out


def _known(conn: Any) -> tuple[EntityMatcher, dict[str, list[str]], list[Any]]:
    matcher = EntityMatcher(conn)
    entities = conn.execute("SELECT id, name, type, aliases FROM entities").fetchall()
    by_word: dict[str, list[str]] = defaultdict(list)
    for e in entities:
        if e["type"] not in ("person", "org"):
            continue
        words = norm_text(e["name"]).split()
        if not words:
            continue
        for w in {words[0], words[-1]}:
            by_word[w].append(e["id"])
    return matcher, by_word, entities


def _blocked(conn: Any, scope: str) -> bool:
    row = conn.execute("SELECT disabled FROM summary_state WHERE scope = ?", (scope,)).fetchone()
    return bool(row and row[0])


def learn_entities(
    store: MemoryStore, today: date | None = None, now: str | None = None, *, dry_run: bool = False
) -> dict[str, int]:
    """Learn new names and clear variants from normal rows. Counts only (the audit diagnostics
    of this job); with dry_run nothing is written."""
    from recallkeeper_mcp.store import utc_now_iso
    from recallkeeper_mcp.summaries import SUMMARY_ROW_SQL

    now = now or utc_now_iso()
    conn = store._conn
    counts = {
        "candidates": 0, "below_threshold": 0, "known": 0, "blocked": 0, "ambiguous": 0,
        "entities_added": 0, "aliases_added": 0, "skipped": 0,
    }
    stop = _stop_words()
    with store._write_lock:
        matcher, by_word, _entities = _known(conn)
        evidence: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
        for r in conn.execute(
            f"SELECT m.id, m.content, m.source_bot, m.created_at FROM memories m "
            f"WHERE m.forgotten_at IS NULL AND m.superseded_by IS NULL AND m.sensitivity = 'normal' "
            f"{shared_only_sql('m')} AND NOT {SUMMARY_ROW_SQL} ORDER BY m.rowid"
        ):
            for name in candidates_in(r["content"], stop):
                evidence[name].append((r["id"], r["source_bot"], str(r["created_at"])[:10]))
        counts["candidates"] = len(evidence)
        plans: list[tuple[str, str, list[str]]] = []  # (kind, name, row ids)
        for name in sorted(evidence):
            rows = evidence[name]
            ids = sorted({x[0] for x in rows})
            if len(ids) < MIN_ROWS or len({x[1] for x in rows}) < MIN_BOTS or len({x[2] for x in rows}) < MIN_DAYS:
                counts["below_threshold"] += 1
                continue
            if matcher.match(name):
                counts["known"] += 1
                continue
            key = norm_text(name)
            if " " not in key and key in by_word:
                owners = sorted(set(by_word[key]))
                if len(owners) > 1:
                    counts["ambiguous"] += 1
                    continue
                if _blocked(conn, f"alias:{owners[0]}:{key}"):
                    counts["blocked"] += 1
                    continue
                plans.append(("alias", name, ids, owners[0]))
                continue
            if _blocked(conn, f"entity:{key}") or not slugify(name):
                counts["blocked"] += 1
                continue
            plans.append(("entity", name, ids, None))
        if dry_run:
            counts["entities_added"] = sum(1 for p in plans if p[0] == "entity")
            counts["aliases_added"] = sum(1 for p in plans if p[0] == "alias")
            return counts
        for kind, name, ids, owner in plans:  # type: ignore[misc]
            try:
                done = _apply(store, kind, name, ids, owner, now, counts)
            except ValueError:
                # The entities code refused this name (for example it resolves to an existing
                # entity another way): skip it, never stop the job.
                counts["skipped"] += 1
                continue
            if done:
                matcher, by_word, _entities = _known(conn)
    return counts


def _apply(store: MemoryStore, kind: str, name: str, ids: list[str], owner: str | None, now: str,
           counts: dict[str, int]) -> bool:
    from recallkeeper_mcp.receipts import write_receipt

    conn = store._conn
    with store._write_transaction():
        if kind == "alias":
            update_entity(conn, owner, add_aliases=[name], commit=False)
            ent_name = conn.execute("SELECT name FROM entities WHERE id = ?", (owner,)).fetchone()[0]
            write_receipt(
                store, "alias_added",
                f"Recallkeeper learned that {name} is another name for {ent_name}.",
                memory_ids=ids, ref={"entity_id": owner, "alias": name}, now=now,
            )
            counts["aliases_added"] += 1
        else:
            if conn.execute("SELECT 1 FROM entities WHERE id = ?", (slugify(name),)).fetchone():
                counts["known"] += 1
                return False
            out = add_entity(conn, name, "thing", [], "", commit=False)
            conn.execute("UPDATE entities SET source = 'auto' WHERE id = ?", (out["id"],))
            write_receipt(
                store, "entity_added",
                f"Recallkeeper learned the name {name} from notes by different bots on different days.",
                memory_ids=ids,
                ref={"entity_id": out["id"], "name_key": norm_text(name), "aliases": []},
                now=now,
            )
            counts["entities_added"] += 1
    return True


