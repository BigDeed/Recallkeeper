"""Review cards: the audit's pending flags, written for the owner in plain words.

A card groups the flags that are about one question.

Conflict cards are cliques: every pair of memories on a conflict card has a pending conflict
flag, so picking one answer only ever replaces memories that really disagree with it. Four
memories flagged pairwise give one card. A chain (A against B, B against C, A and C never
flagged) gives two cards. A component that is not a clique is split greedily: start at the
memory with the most flags, add neighbours that are flagged against every member (most flags
first), make a card from the flags among the members, remove those flags, repeat. A memory can
then sit on two cards. Answering one replaces memories, which makes the other card's flags
name a memory that is no longer current, so that card drops out.

Every other flag is a card of its own. One question about a memory at a time: a card that
shares a memory with a card of higher priority waits (stays pending, not counted). Priority:
conflict, then stale_series and stale_dated, then unverified_rule. stale_event flags have no
card: they stay in review_queue.

Every string on a card is written here from the memory rows and the flag fields, never from the
flag summary (the summary quotes id prefixes). The owner never sees ids or flag numbers. card_id is
for the calling bot only: it is a hash of the card type and the sorted memory ids, so it stays
the same across audit runs while the same flags are pending.

answer_card applies one answer in one write transaction: it changes the memories (supersede,
forget or a new memory in the owner's words) and closes every flag on the card. A tap selects
between memories that already exist, so the winning memory keeps its provenance. The flag rows
record who decided. New wording for a rule or decision is only saved when it can be saved as
the owner's own words; it is never silently stored as a weaker note.
"""

from __future__ import annotations

import hashlib
import heapq
import json
import re
from typing import TYPE_CHECKING, Any

from recallkeeper_mcp.about import snippet
from recallkeeper_mcp.audit import (
    _flag_visible,
    _scoped_run,
    _utc,
    _visible_flag_rows,
    flag_memory_ids,
)
from recallkeeper_mcp.bots import REGISTRY, require_bot
from recallkeeper_mcp.config import owner_name, owner_name_start
from recallkeeper_mcp.crypto_at_rest import decrypt_content, is_encrypted
from recallkeeper_mcp.dates import when_words
from recallkeeper_mcp.entities import entities_of
from recallkeeper_mcp.provenance import GOVERNED_KINDS, default_provenance
from recallkeeper_mcp.sensitivity import rank

if TYPE_CHECKING:
    from recallkeeper_mcp.store import MemoryStore

CARD_TYPES = ("conflict", "stale_series", "stale_dated", "unverified_rule")
NO_SUCH_CARD = "No such card"
MAX_CARDS = 50

_FOR_BOT = (
    "Tell {owner} the headline, the answers and the question in your own words. "
    "Offer the choices by their labels and send the answer with answer_card. "
    "Never show {owner} the card_id, flag numbers or memory ids."
)
_GOVERNED_NEEDS_OWNER = (
    "This card replaces a rule or decision. That needs {owner}'s own words, and this bot cannot "
    "save them. Ask a bot that can, or choose another answer."
)


def for_bot() -> str:
    """What every card tells the bot that reads it."""
    return _FOR_BOT.format(owner=owner_name())


def governed_needs_owner() -> str:
    return _GOVERNED_NEEDS_OWNER.format(owner=owner_name())


def _own_words() -> str:
    """ "Sam's own words" for the configured owner."""
    return f"{owner_name()}'s own words"


def _new_wording() -> str:
    """ "Sam's new wording", written to start a sentence."""
    return f"{owner_name_start()}'s new wording"
ALREADY_SAVED = "That wording is already saved. Nothing would change."
_UUID = re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.IGNORECASE)
_ID_PREFIX = re.compile(r"\b[0-9a-f]{8}\b", re.IGNORECASE)
_PRIORITY = {"conflict": 0, "stale_series": 1, "stale_dated": 1, "unverified_rule": 2}

_DIFFERS_WORDS = {
    "money": "an amount",
    "phone": "a phone number",
    "email": "an email address",
    "id": "an id number",
    "percent": "a percent",
    "reversal": "whether something is allowed",
    "date": "a date",
}
_SOURCE_WORDS = {
    "bot_inferred": "a bot's note",
    "imported": "imported",
}


def _source_words(provenance: str | None) -> str:
    if provenance == "owner_words":
        return _own_words()
    return _SOURCE_WORDS.get(provenance or "", "a bot's note")
_COUNT_WORDS = {2: "Two", 3: "Three", 4: "Four", 5: "Five", 6: "Six", 7: "Seven", 8: "Eight", 9: "Nine"}
_SEVERITY_ORDER = {"high": 0, "medium": 1, "low": 2, "info": 3}
_NOTHING_CHANGES = "Nothing changes. Recallkeeper stops asking about these notes."


# ------------------------------------------------------------------ helpers


def card_id_for(card_type: str, memory_ids: list[str]) -> str:
    raw = card_type + "|" + ",".join(sorted(memory_ids))
    return "c" + hashlib.sha256(raw.encode()).hexdigest()[:12]


def _display_bot(slug: str | None) -> str:
    if slug and slug in REGISTRY:
        return REGISTRY[slug][0]
    return "A bot"


def _when(created_at: str | None) -> str:
    """The day a memory was written, in the server's local time zone (dates.when_words), so
    one memory has one day in cards, ask and brief. A plain date is shown as written."""
    return when_words(created_at)


def _count_word(n: int) -> str:
    return _COUNT_WORDS.get(n, str(n))


def _join(words: list[str]) -> str:
    if len(words) <= 1:
        return "".join(words)
    return ", ".join(words[:-1]) + " and " + words[-1]


def _effective_kind(row: Any) -> str:
    return "note" if row["note"] else row["kind"]


def _entity_name(store: MemoryStore, entity_id: str | None) -> str | None:
    if not entity_id:
        return None
    row = store._conn.execute("SELECT name FROM entities WHERE id = ?", (entity_id,)).fetchone()
    return row["name"] if row else None


# ------------------------------------------------------------------ building cards


def _pending_flags(
    store: MemoryStore,
    viewer: str | None,
    client_id: str,
    include_info: bool,
    memory_id: str | None = None,
) -> list[dict[str, Any]]:
    """Pending flags of a card type that the viewer may see and whose memories are all live.
    With memory_id, only flags that name that memory (ask uses this for one memory)."""
    conn = store._conn
    sql = "SELECT * FROM pending_review WHERE status = 'pending' AND flag_type IN ({})".format(
        ",".join("?" * len(CARD_TYPES))
    )
    params: list[Any] = list(CARD_TYPES)
    if not include_info:
        sql += " AND severity != 'info'"
    if memory_id is not None:
        # A cheap first cut in SQL: the id appears somewhere in the flag. The exact test on the
        # parsed ids follows below.
        sql += " AND (memory_ids LIKE ? OR detail LIKE ?)"
        params += [f"%{memory_id}%", f"%{memory_id}%"]
    parsed = []
    for r in conn.execute(sql + " ORDER BY id", params).fetchall():
        ids = json.loads(r["memory_ids"])
        detail = json.loads(r["detail"])
        named_ids = flag_memory_ids(ids, detail)
        if memory_id is not None and memory_id not in named_ids:
            continue
        parsed.append((r, named_ids, detail))
    # Every named memory in one pass (audit._named_memories reads them one at a time).
    rows = _memory_rows(store, {mid for _r, named_ids, _d in parsed for mid in named_ids})
    out = []
    for r, named_ids, detail in parsed:
        named = {mid: rows.get(mid) for mid in named_ids}
        if not _flag_visible(store, named, viewer, client_id):
            continue
        # A memory replaced or forgotten after the audit ran: the next audit makes this flag
        # obsolete. It is no question for the owner now. (Same test as audit._names_only_live.)
        if not all(
            m is not None and m["forgotten_at"] is None and m["superseded_by"] is None
            and m["hidden_by"] is None
            for m in named.values()
        ):
            continue
        out.append({"row": r, "ids": named_ids, "detail": detail, "named": named})
    return out


def _memory_rows(store: MemoryStore, ids: set[str]) -> dict[str, Any]:
    wanted = sorted(ids)
    found: dict[str, Any] = {}
    for start in range(0, len(wanted), 500):
        chunk = wanted[start : start + 500]
        marks = ",".join("?" * len(chunk))
        for row in store._conn.execute(f"SELECT * FROM memories WHERE id IN ({marks})", chunk):
            if isinstance(row["content"], str) and is_encrypted(row["content"]):
                d = dict(row)
                d["content"] = decrypt_content(d["content"], memory_id=str(d["id"]))
                found[str(d["id"])] = d
            else:
                found[row["id"]] = row
    return found


def _edge(f: dict[str, Any]) -> frozenset[str]:
    return frozenset(f["ids"])


def _clique_groups(conflicts: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Split conflict flags into cliques (see the module docstring)."""
    edges: dict[frozenset[str], list[dict[str, Any]]] = {}
    for f in conflicts:
        if len(_edge(f)) == 2:
            edges.setdefault(_edge(f), []).append(f)
    groups: list[list[dict[str, Any]]] = []
    # The neighbours over the edges that are left. Updated as edges are taken, which gives the
    # same result as rebuilding it every round (a node with no edge left drops out).
    adj: dict[str, set[str]] = {}
    for e in edges:
        a, b = sorted(e)
        adj.setdefault(a, set()).add(b)
        adj.setdefault(b, set()).add(a)

    def by_degree(node: str) -> tuple[int, str]:
        return (-len(adj[node]), node)

    # The seed is the node with the most edges left (ties: the smallest id). A heap of
    # (-degree, node) finds it without scanning every node each round. A degree only goes
    # down, so an entry whose degree is no longer current is skipped; the node was pushed
    # again with its new degree when it changed.
    heap = [by_degree(n) for n in adj]
    heapq.heapify(heap)
    while edges:
        while True:
            neg, seed = heapq.heappop(heap)
            if seed in adj and -neg == len(adj[seed]):
                break
        members = [seed]
        for cand in sorted(adj[seed], key=by_degree):
            if all(cand in adj[m] for m in members):
                members.append(cand)
        group: list[dict[str, Any]] = []
        touched: set[str] = set()
        for i, a in enumerate(members):
            for b in members[i + 1:]:
                group.extend(edges.pop(frozenset((a, b))))
                adj[a].discard(b)
                adj[b].discard(a)
                touched.update((a, b))
        for m in touched:
            if adj[m]:
                heapq.heappush(heap, by_degree(m))
            else:
                del adj[m]
        groups.append(group)
    return groups


def _group(flags: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Conflict flags become clique groups. Every other flag is a group of one."""
    conflicts = [f for f in flags if f["row"]["flag_type"] == "conflict"]
    groups = _clique_groups(conflicts)
    groups.extend([f] for f in flags if f["row"]["flag_type"] != "conflict")
    return groups


def _topic(store: MemoryStore, group: list[dict[str, Any]], rows: list[Any]) -> str:
    for f in group:
        name = _entity_name(store, f["row"]["entity_id"])
        if name:
            return name
    for f in group:
        subject = f["detail"].get("subject")
        if isinstance(subject, str) and subject.strip():
            return subject.strip()
    for r in reversed(rows):
        if r["subject"] and r["subject"].strip():
            return r["subject"].strip()
    return "this topic"


def _likely(rows: list[Any]) -> dict[str, Any] | None:
    if len(rows) < 2:
        return None
    newest = len(rows)
    if rows[-1]["provenance"] != "owner_words":
        owned = [i + 1 for i, r in enumerate(rows) if r["provenance"] == "owner_words"]
        if owned:
            n = owned[-1]
            return {
                "number": n,
                "reason": (
                    f"Answer {n} is in {_own_words()}. "
                    f"The newer answers are not in {_own_words()}."
                ),
            }
    return {"number": newest, "reason": f"Answer {newest} is the newest."}


def _choice(key: str, label: str, result: str) -> dict[str, str]:
    return {"key": key, "label": label, "result": result}


def _conflict_text(group: list[dict[str, Any]], topic: str, n: int) -> tuple[str, str, list[dict[str, str]]]:
    kinds: list[str] = []
    for f in group:
        for k in f["detail"].get("differs_on") or []:
            if k not in kinds:
                kinds.append(k)
    what = _join([_DIFFERS_WORDS.get(k, "a detail") for k in kinds]) or "a detail"
    headline = f"{_count_word(n)} notes about {topic} do not agree on {what}."
    question = "Which answer is right?"
    choices = [
        _choice(
            f"pick_{i}",
            f"Answer {i} is right",
            f"Answer {i} stays current. The other notes are replaced and kept in history.",
        )
        for i in range(1, n + 1)
    ]
    choices.append(_choice("keep_all", "They are all right", _NOTHING_CHANGES))
    choices.append(
        _choice(
            "replace",
            "None of them is right",
            f"{_new_wording()} becomes the current note. The other notes are replaced and kept in history.",
        )
    )
    return headline, question, choices


def _series_text(flag: dict[str, Any], topic: str, n: int) -> tuple[str, str, list[dict[str, str]]]:
    bot = _display_bot(flag["detail"].get("source_bot"))
    headline = f"{bot} saved {_count_word(n).lower()} entries about {topic}. Only the newest is probably current."
    question = "Is only the newest entry still current?"
    choices = [
        _choice(
            "keep_newest",
            "Only the newest is current",
            "The newest entry stays current. The older entries are replaced and kept in history.",
        ),
        _choice("keep_all", "They are all still current", _NOTHING_CHANGES),
    ]
    return headline, question, choices


def _dated_text(flag: dict[str, Any], topic: str, kind: str) -> tuple[str, str, list[dict[str, str]]]:
    cue = flag["detail"].get("cue")
    day = _when(flag["detail"].get("date"))
    article = "An" if kind[:1] in "aeiou" else "A"
    if cue and day:
        headline = f"{article} {kind} about {topic} says {cue} {day}. That date has passed."
    else:
        headline = f"{article} {kind} about {topic} names a date that has passed."
    question = f"Is this {kind} still true?"
    choices = [
        _choice("still_true", "It is still true", f"Nothing changes. Recallkeeper stops asking about this {kind}."),
        _choice("outdated", "It is out of date", f"Recallkeeper forgets the {kind}. It stays in history."),
        _choice(
            "replace",
            "Here is what is true now",
            f"{_new_wording()} becomes the current {kind}. The old {kind} is replaced and kept in history.",
        ),
    ]
    return headline, question, choices


def _rule_text(row: Any, topic: str) -> tuple[str, str, list[dict[str, str]]]:
    kind = _effective_kind(row)
    who = _display_bot(row["source_bot"])
    headline = f"{who} saved a {kind} about {topic}. It is not in {_own_words()}."
    question = f"Is this {kind} right, in {_own_words()}?"
    choices = [
        _choice(
            "keep_as_is",
            "Keep it as it is",
            f"Nothing changes. It stays a {kind} that is not in {_own_words()}. "
            f"Recallkeeper stops asking about this {kind}.",
        ),
        _choice(
            "replace",
            "Say it in my own words",
            f"{owner_name_start()}'s wording becomes the current {kind}. The old {kind} is replaced and kept in history.",
        ),
        _choice("forget", "Forget it", f"Recallkeeper forgets the {kind}. It stays in history."),
    ]
    return headline, question, choices


def _build(store: MemoryStore, group: list[dict[str, Any]]) -> dict[str, Any]:
    card_type = group[0]["row"]["flag_type"]
    ids: list[str] = []
    named: dict[str, Any] = {}
    for f in group:
        for mid in f["ids"]:
            if mid not in ids:
                ids.append(mid)
        named.update(f["named"])
    rows = sorted((named[mid] for mid in ids), key=lambda r: (r["created_at"], r["id"]))
    topic = _topic(store, group, rows)
    if card_type == "conflict":
        headline, question, choices = _conflict_text(group, topic, len(rows))
    elif card_type == "stale_series":
        headline, question, choices = _series_text(group[0], topic, len(rows))
    elif card_type == "stale_dated":
        headline, question, choices = _dated_text(group[0], topic, _effective_kind(rows[-1]))
    else:
        headline, question, choices = _rule_text(rows[-1], topic)
    answers = [
        {
            "number": i,
            "said_by": _display_bot(r["source_bot"]),
            "when": _when(r["created_at"]),
            "source": _source_words(r["provenance"]),
            "text": snippet(r["content"], 200),
        }
        for i, r in enumerate(rows, start=1)
    ]
    card = {
        "card_id": card_id_for(card_type, ids),
        "type": card_type,
        "topic": topic,
        "headline": headline,
        "question": question,
        "answers": answers,
        "likely": _likely(rows),
        "choices": choices,
        "needs_text": [c["key"] for c in choices if c["key"] == "replace"],
        "for_bot": for_bot(),
    }
    severity = min(_SEVERITY_ORDER.get(f["row"]["severity"], 3) for f in group)
    return {
        "card": card,
        "rows": rows,
        "flags": [f["row"] for f in group],
        "detail": group[0]["detail"],
        "order": (severity, min(f["row"]["id"] for f in group)),
    }


def _all_cards(
    store: MemoryStore, viewer: str | None, client_id: str, include_info: bool
) -> list[dict[str, Any]]:
    built = [_build(store, g) for g in _group(_pending_flags(store, viewer, client_id, include_info))]
    # One question about a memory at a time. Priority: conflict, then stale_series and
    # stale_dated, then unverified_rule. A card that shares a memory with a kept card of higher
    # priority waits (its flags stay pending and it is not counted).
    kept: list[dict[str, Any]] = []
    for level in sorted(set(_PRIORITY.values())):
        claimed = {r["id"] for b in kept for r in b["rows"]}
        kept.extend(
            b for b in built
            if _PRIORITY[b["card"]["type"]] == level and not ({r["id"] for r in b["rows"]} & claimed)
        )
    built = kept
    built.sort(key=lambda b: b["order"])
    return built


def review_cards(
    store: MemoryStore,
    limit: int = 5,
    include_info: bool = False,
    viewer: str | None = None,
    client_id: str = "fleet",
    with_last_run: bool = True,
) -> dict[str, Any]:
    """Cards for the viewer, most urgent first. pending_cards counts only cards the viewer may
    see, for every client, so it never reveals hidden memories. with_last_run=False leaves
    last_run out (None); scoping it for a client other than fleet reads every flag ever
    written, and brief does not need it."""
    limit = max(1, min(int(limit), MAX_CARDS))
    built = _all_cards(store, viewer, client_id, include_info)
    last = None
    if with_last_run:
        last = store._conn.execute("SELECT * FROM audit_runs ORDER BY id DESC LIMIT 1").fetchone()
    last_run = dict(last) if last else None
    if last_run is not None and client_id != "fleet":
        last_run = _scoped_run(last_run, _visible_flag_rows(store, viewer, client_id))
    return {
        "cards": [b["card"] for b in built[:limit]],
        "pending_cards": len(built),
        "last_run": last_run,
    }


# ------------------------------------------------------------------ answering


def _find_card(
    store: MemoryStore, card_id: str, viewer: str, client_id: str
) -> dict[str, Any]:
    # info flags count too: a card the caller listed with include_info can be answered.
    for b in _all_cards(store, viewer, client_id, include_info=True):
        if b["card"]["card_id"] == card_id:
            return b
    raise ValueError(NO_SUCH_CARD)


def _replacement_kind(rows: list[Any]) -> str:
    """The most governed kind on the card: a rule or decision in the owner's own words, else any rule
    or decision, else the newest memory's kind (newest first in each step)."""
    newest_first = list(reversed(rows))
    for r in newest_first:
        if _effective_kind(r) in GOVERNED_KINDS and r["provenance"] == "owner_words":
            return _effective_kind(r)
    for r in newest_first:
        if _effective_kind(r) in GOVERNED_KINDS:
            return _effective_kind(r)
    return _effective_kind(rows[-1])


def replace_target(rows: list[Any], conn: Any) -> dict[str, Any]:
    """What a replace answer copies from the card: the most governed kind, the subject of the
    newest memory that has one, the union of tags and entity links, and the highest
    sensitivity."""
    newest_first = list(reversed(rows))
    subject = next((r["subject"] for r in newest_first if r["subject"] and r["subject"].strip()), None)
    tags: list[str] = []
    entities: list[str] = []
    for r in newest_first:
        for t in json.loads(r["tags"]) if r["tags"] else []:
            if t not in tags:
                tags.append(t)
        for e in entities_of(conn, r["id"]):
            if e not in entities:
                entities.append(e)
    return {
        "kind": _replacement_kind(rows),
        "subject": subject,
        "tags": tags,
        "entities": entities,
        "sensitivity": max((r["sensitivity"] for r in rows), key=rank),
    }


def _close_flags(
    store: MemoryStore, flags: list[Any], status: str, by: str, note: str, client_id: str = "fleet"
) -> int:
    for f in flags:
        store._conn.execute(
            "UPDATE pending_review SET status = ?, resolved_at = ?, resolved_by = ?, "
            "resolution_note = ?, written_by = ? WHERE id = ? AND status = 'pending'",
            (status, _utc(), by, note, client_id, f["id"]),
        )
    return len(flags)


def _supersede_others(
    store: MemoryStore, rows: list[Any], keep_id: str, by: str, client_id: str
) -> int:
    count = 0
    for r in rows:
        if r["id"] == keep_id:
            continue
        current = store._conn.execute(
            "SELECT superseded_by FROM memories WHERE id = ?", (r["id"],)
        ).fetchone()
        if current is not None and current["superseded_by"] == keep_id:
            continue  # the new memory already replaced it (same text)
        store._mark_superseded(r["id"], keep_id, by, client_id)
        count += 1
    return count


def _row_state(conn: Any, memory_id: str) -> tuple[Any, ...] | None:
    row = conn.execute(
        "SELECT kind, note, provenance, sensitivity FROM memories WHERE id = ?", (memory_id,)
    ).fetchone()
    return tuple(row) if row else None


def _replace(
    store: MemoryStore,
    built: dict[str, Any],
    new_text: str,
    by: str,
    provenance: str | None,
    client_id: str,
    vector: Any,
) -> tuple[str, dict[str, Any]]:
    from recallkeeper_mcp.store import content_hash

    conn = store._conn
    rows = built["rows"]
    target = replace_target(rows, conn)
    stored_prov = provenance or default_provenance(by)
    if target["kind"] in GOVERNED_KINDS and stored_prov != "owner_words":
        raise ValueError(governed_needs_owner())
    text = new_text.strip()
    before = {
        r["id"]: _row_state(conn, r["id"])
        for r in conn.execute(
            "SELECT id FROM memories WHERE content_hash = ? AND forgotten_at IS NULL "
            "AND superseded_by IS NULL",
            (content_hash(text),),
        )
    }
    out = store._remember_detailed_in_tx(
        text,
        target["kind"],
        by,
        tags=target["tags"],
        subject=target["subject"],
        entities=target["entities"],
        provenance=provenance,
        source_ref="review card",
        sensitivity=target["sensitivity"],
        client_id=client_id,
        vector=vector,
    )
    superseded = _supersede_others(store, rows, out["id"], by, client_id)
    if out["duplicate"] and superseded == 0 and before.get(out["id"]) == _row_state(conn, out["id"]):
        raise ValueError(ALREADY_SAVED)
    extra: dict[str, Any] = {"stored_kind": out["kind"], "stored_provenance": out["provenance"]}
    warnings = _clean_warnings(out.get("warnings") or [])
    if warnings:
        extra["warnings"] = warnings
    if out["provenance"] != "owner_words":
        summary = f"It was saved as a bot's note, not as {_own_words()}."
    elif len(rows) == 1:
        summary = f"{_new_wording()} is now current. The old {_effective_kind(rows[0])} is kept in history."
    else:
        summary = f"{_new_wording()} is now current. The old notes are kept in history."
    return summary, extra


def _clean_warnings(warnings: list[str]) -> list[str]:
    """Store warnings with every memory id replaced by "another memory"."""
    out = []
    for w in warnings:
        w = _ID_PREFIX.sub("another memory", _UUID.sub("another memory", str(w)))
        if w not in out:
            out.append(w)
    return out


def _require_no_legal_hold(retired_rows: list[Any]) -> None:
    """Refuse retiring any memory currently under legal hold."""
    for r in retired_rows:
        try:
            held = bool(r["legal_hold"])
        except (KeyError, IndexError):
            held = False
        if held:
            raise ValueError("This card cannot retire a memory that is under legal hold.")


def _require_owner_for_retired(retired_rows: list[Any], client_id: str) -> None:
    """Prevent non-owner tokens from retiring owner_words rules, decisions or preferences."""
    from recallkeeper_mcp.client_policy import may_replace_owner_rules
    from recallkeeper_mcp.owner_updates import OWNER_KINDS

    def _is_owner_governed(row: Any) -> bool:
        if row["provenance"] != "owner_words":
            return False
        if _effective_kind(row) in OWNER_KINDS:
            return True
        try:
            req_kind = row["requested_kind"]
        except (KeyError, IndexError):
            req_kind = None
        if req_kind in OWNER_KINDS:
            return True
        try:
            raw_kind = row["kind"]
        except (KeyError, IndexError):
            raw_kind = None
        return raw_kind in OWNER_KINDS

    if any(_is_owner_governed(r) for r in retired_rows) and not may_replace_owner_rules(client_id):
        raise ValueError(governed_needs_owner())


def answer_card(
    store: MemoryStore,
    card_id: str,
    choice: str,
    answered_by: str,
    new_text: str | None = None,
    note: str = "",
    provenance: str | None = "owner_words",
    client_id: str = "fleet",
    vector: Any = None,
) -> dict[str, Any]:
    """Apply one answer. Must run inside the store's write transaction (the store wrapper opens
    it), so any error rolls back the memory changes and the flag changes together."""
    if store._tx_depth < 1:
        raise RuntimeError("answer_card must run inside _write_transaction")
    by = require_bot(answered_by, "answered_by")
    built = _find_card(store, card_id, by, client_id)
    card, rows = built["card"], built["rows"]
    keys = [c["key"] for c in card["choices"]]
    if choice not in keys:
        raise ValueError(f"choice must be one of: {', '.join(keys)}")
    has_text = new_text is not None and new_text.strip() != ""
    if choice in card["needs_text"] and not has_text:
        raise ValueError(f"choice {choice} needs new_text: the new wording, typed by {owner_name()}")
    if choice not in card["needs_text"] and has_text:
        raise ValueError(f"new_text is only used with: {', '.join(card['needs_text']) or 'no choice on this card'}")
    resolution_note = f"Card answer: {choice}." + (f" {note.strip()}" if note and note.strip() else "")
    status = "resolved"
    extra: dict[str, Any] = {}
    kind = _effective_kind(rows[-1])
    if choice.startswith("pick_"):
        keep = rows[int(choice[5:]) - 1]
        retired = [r for r in rows if r["id"] != keep["id"]]
        _require_no_legal_hold(retired)
        _require_owner_for_retired(retired, client_id)
        _supersede_others(store, rows, keep["id"], by, client_id)
        summary = f"Answer {choice[5:]} is now the current note. The others are kept in history."
    elif choice == "keep_newest":
        newest_id = built["detail"].get("newest_id")
        keep_id = newest_id if any(r["id"] == newest_id for r in rows) else rows[-1]["id"]
        retired = [r for r in rows if r["id"] != keep_id]
        _require_no_legal_hold(retired)
        _require_owner_for_retired(retired, client_id)
        _supersede_others(store, rows, keep_id, by, client_id)
        summary = "The newest entry is now the current one. The older entries are kept in history."
    elif choice == "keep_all":
        status = "dismissed"
        summary = "Nothing changed. Recallkeeper stops asking about these notes."
    elif choice == "still_true":
        status = "dismissed"
        summary = f"Nothing changed. Recallkeeper stops asking about this {kind}."
    elif choice == "keep_as_is":
        status = "dismissed"
        summary = f"Nothing changed. Recallkeeper stops asking about this {kind}."
    elif choice in ("outdated", "forget"):
        _require_no_legal_hold(rows)
        _require_owner_for_retired(rows, client_id)
        for r in rows:
            store.forget(r["id"], f"Answered on a review card: {choice}.", by, client_id)
        summary = f"Recallkeeper forgot the {kind}. It is still in history."
    else:  # replace
        _require_no_legal_hold(rows)
        _require_owner_for_retired(rows, client_id)
        summary, extra = _replace(store, built, new_text or "", by, provenance, client_id, vector)
    replaced = sum(
        1
        for r in rows
        if store._conn.execute(
            "SELECT 1 FROM memories WHERE id = ? AND (superseded_by IS NOT NULL OR forgotten_at IS NOT NULL)",
            (r["id"],),
        ).fetchone()
    )
    closed = _close_flags(store, built["flags"], status, by, resolution_note, client_id)
    return {
        "card_id": card_id,
        "choice": choice,
        "flags_closed": closed,
        "memories_replaced": replaced,
        "summary": summary,
        **extra,
    }
