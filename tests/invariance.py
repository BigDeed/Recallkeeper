"""The hidden-row rule as a reusable check (R3-exact).

A restricted client must get the same result as if the rows it may not see did not exist: no
counts, no order changes, no different quoted memory. `assert_invariant(full, plain, ...)`
calls every read tool path on a store with private rows (`full`) and on the same store built
without them (`plain`) and compares the outputs exactly: order, scores to 6 decimals, counts
and text.

Both stores must be built the same way, row for row, with the private rows left out of
`plain`. Wrap each build in `stable_ids(store)` so a memory gets the same id in both stores
(a hash of its text, writer and write time): then card ids and tie-breaks on id match too,
and any difference is a real leak, not a different random id.

Fields that differ between two builds for reasons other than the hidden rows (the wall clock
of an audit run, the database file size for the fleet token) are listed in VOLATILE_KEYS.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import shutil
import tempfile
import types
import uuid
from collections.abc import Iterator
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import recallkeeper_mcp.receipts as receipts_module
from recallkeeper_mcp.receipts import RECEIPT_KINDS
import recallkeeper_mcp.store as store_module
from recallkeeper_mcp.store import MemoryStore

# Keys whose values are the wall clock of the build, not data.
VOLATILE_KEYS = {"started_at", "finished_at", "ran_at", "duration_ms", "elapsed_ms"}


@contextlib.contextmanager
def stable_ids(store: MemoryStore) -> Iterator[None]:
    """Give every memory written through `store.remember_detailed` an id derived from its
    content, writer and write time, and every receipt and rejected value a key derived from
    what it is for, so two builds of the same rows share ids and keys."""
    planned: list[str] = []
    shim = types.SimpleNamespace(uuid4=lambda: planned.pop() if planned else uuid.uuid4())
    original = store.remember_detailed

    def remember_detailed(content: str, kind: str, source_bot: str, *args: Any, **kw: Any) -> Any:
        planned.clear()
        planned.append(uuid.uuid5(uuid.NAMESPACE_URL, f"{content}\x00{source_bot}\x00{kw.get('created_at')}"))
        return original(content, kind, source_bot, *args, **kw)

    # Receipt and rejection keys (R3-d1): from what the key is for, numbered per seed, so the
    # same visible change gets the same key in both builds whatever hidden changes came first.
    seen: dict[str, int] = {}

    def new_key(seed: str = "") -> str:
        seen[seed] = seen.get(seed, 0) + 1
        return hashlib.sha256(f"{seed}\x00{seen[seed]}".encode()).hexdigest()[:16]

    saved = store_module.uuid
    saved_key = receipts_module.new_key
    store_module.uuid = shim  # type: ignore[assignment]
    receipts_module.new_key = new_key  # type: ignore[assignment]
    store.remember_detailed = remember_detailed  # type: ignore[method-assign]
    try:
        yield
    finally:
        store_module.uuid = saved
        receipts_module.new_key = saved_key  # type: ignore[assignment]
        del store.remember_detailed


def _clean(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: ("<volatile>" if k in VOLATILE_KEYS else _clean(v)) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, float):
        return round(value, 6)
    return value


def _call(fn: Any, *args: Any, **kw: Any) -> Any:
    try:
        return _clean(fn(*args, **kw))
    except ValueError as exc:  # "not found" and the like are part of the result
        return {"error": str(exc)}


BUBBLE_STATUSES = frozenset({"ok", "empty", "partial", "unavailable"})


def bubble_view(
    store: MemoryStore,
    *,
    project: str,
    topic: str,
    viewer: str | None,
    client_id: str,
    budget: int = 2000,
    denied: frozenset[str] = frozenset(),
) -> dict[str, Any]:
    """One authorized bubble, cleaned like the other read paths (`VOLATILE_KEYS` only).

    `stable_ids` on the writes makes ids match across a full/plain pair.
    """
    return _call(
        store.bubble,
        project=project,
        topic=topic,
        budget=budget,
        viewer=viewer,
        client_id=client_id,
        denied=denied,
    )


def assert_bubble_shape(view: dict[str, Any]) -> None:
    """Top-level store.bubble contract. Item dicts are compared in full elsewhere."""
    assert view.get("version") == 1 and view.get("status") in BUBBLE_STATUSES, view
    assert isinstance(view.get("core"), list) and isinstance(view.get("details"), list)
    assert view.get("follow_up") is None or isinstance(view.get("follow_up"), str)
    assert view.get("mode") in {"full", "unchanged"}
    assert isinstance(view.get("cursor"), str)


def snapshot(
    store: MemoryStore,
    *,
    viewer: str | None,
    client_id: str,
    queries: list[str],
    subjects: list[str] = (),  # type: ignore[assignment]
    entities: list[str] = (),  # type: ignore[assignment]
    memory_ids: list[str] = (),  # type: ignore[assignment]
    today: date = date(2026, 11, 18),
    tools: frozenset[str] | None = None,
    projects: list[str] = (),  # type: ignore[assignment]
) -> dict[str, Any]:
    """Every read tool path for one viewer, as plain data. `tools` limits the paths (for the
    large random runs); None runs them all. `projects` adds bubble loads (opt-in, so existing
    snapshots stay off the compiler until a test asks)."""
    def want(name: str) -> bool:
        return tools is None or name in tools

    now = datetime(today.year, today.month, today.day, 12, tzinfo=timezone.utc)
    who = {"viewer": viewer, "client_id": client_id}
    out: dict[str, Any] = {}
    for q in queries:
        if want("recall"):
            out[f"recall:{q}"] = _call(store.recall, q, limit=10, **who)
            out[f"recall50:{q}"] = _call(store.recall, q, limit=50, **who)
            out[f"recall-old:{q}"] = _call(store.recall, q, limit=10, include_superseded=True, **who)
            out[f"recall-fact:{q}"] = _call(store.recall, q, limit=10, kind="fact", **who)
            # R3-b: notes folded into a summary, searched on request.
            out[f"recall-hidden:{q}"] = _call(store.recall, q, limit=10, include_hidden=True, **who)
            for s in subjects[:2]:
                out[f"recall-subj:{s}:{q}"] = _call(store.recall, q, limit=10, subject=s, **who)
            for e in entities[:2]:
                out[f"recall-ent:{e}:{q}"] = _call(store.recall, q, limit=10, entity=e, **who)
        if want("ask"):
            out[f"ask:{q}"] = _call(store.ask, q, today=today, tz=timezone.utc, **who)
        if want("brief"):
            out[f"brief-topic:{q}"] = _call(store.brief, topic=q, now=now, tz=timezone.utc, **who)
    if want("recall"):
        out["recall-empty"] = _call(store.recall, "", limit=20, **who)
    if want("brief"):
        out["brief"] = _call(store.brief, now=now, tz=timezone.utc, **who)
    if want("review_cards"):
        out["review_cards"] = _call(store.review_cards, limit=50, include_info=True, **who)
    if want("stats"):
        out["stats"] = _call(store.stats, **who)
    if want("receipts"):
        # Receipts carry keys (ref.receipt_id, ref.rejection_id), compared exactly: wrap the
        # builds and the upkeep in stable_ids.
        out["receipts"] = _call(store.receipts, limit=100, **who)
        out["receipts-1"] = _call(store.receipts, limit=1, **who)
        for kind in RECEIPT_KINDS:
            out[f"receipts:{kind}"] = _call(store.receipts, limit=100, kind=kind, **who)
    if want("timeline"):
        out["timeline"] = _call(store.timeline, limit=200, **who)
        out["timeline-old"] = _call(store.timeline, limit=200, include_superseded=True, **who)
        for s in [*subjects[:3], *entities[:3]]:
            out[f"timeline:{s}"] = _call(store.timeline, subject=s, limit=200, **who)
    if want("decisions"):
        out["decisions"] = _call(store.decisions, limit=200, **who)
    if want("entities"):
        out["entities"] = _call(store.list_entities, **who)
        for e in entities:
            out[f"about:{e}"] = _call(store.about, e, **who)
    if want("history"):
        for mid in memory_ids:
            out[f"history:{mid}"] = _call(store.history, mid, **who)
    if projects and want("bubble"):
        for project in projects:
            for q in queries:
                out[f"bubble:{project}:{q}"] = _call(
                    store.bubble, project=project, topic=q, budget=2000, **who,
                )
    return out


# ------------------------------------------------------------------ random stores

RESTRICTED_BOT = "claude-code"
_COMMON = ["the", "a", "of", "is", "and", "for", "on", "new", "bill", "school"]
_SYLLABLES = ["ka", "lo", "mi", "ren", "tu", "sha", "vor", "pel", "dun", "ex", "ib", "zor"]
_BOTS = ["juno", "quartermaster", RESTRICTED_BOT, "pike"]
RANDOM_ENTITIES = [("Kora Vell", "person", ["Kora"]), ("Dunmi Shop", "org", ["Dunmi"]),
                   ("Ibsha Lake", "thing", ["Ibsha"])]


def random_store_spec(seed: int, rows: int) -> dict[str, Any]:
    """A random but deterministic store: rows of random words (a small vocabulary, so terms
    repeat and ties happen), some private (medical, written by another bot than the restricted
    one), some medical rows of the restricted bot itself (visible to it), subjects, tags and
    entity links, some rows superseded by a later row of the same privacy, some forgotten.
    Also a few queries, including a partial word for the LIKE fallback."""
    import random

    rng = random.Random(seed)
    vocab = sorted({"".join(rng.choice(_SYLLABLES) for _ in range(rng.randint(2, 3))) for _ in range(40)})

    def word() -> str:
        return rng.choice(_COMMON) if rng.random() < 0.3 else vocab[min(int(rng.expovariate(0.15)), len(vocab) - 1)]

    specs = []
    for i in range(rows):
        bot = rng.choice(_BOTS)
        private = rng.random() < 0.3
        own_medical = not private and bot == RESTRICTED_BOT and rng.random() < 0.5
        if private and bot == RESTRICTED_BOT:
            bot = "juno"
        specs.append({
            "i": i,
            # The last word makes each text unique (an exact duplicate would merge rows).
            "text": " ".join([*(word() for _ in range(rng.randint(2, 14))), f"row{i}"]),
            "bot": bot,
            "private": private,
            "sensitivity": "medical" if private or own_medical else None,
            "subject": rng.choice(vocab[:4]) if rng.random() < 0.4 else None,
            "tags": [rng.choice(vocab[:5])] if rng.random() < 0.3 else None,
            "entities": [rng.choice(RANDOM_ENTITIES)[0]] if rng.random() < 0.3 else None,
            # Write times on the hour, with repeats, so equal times happen.
            "created_at": f"2026-{1 + i * 10 // max(rows, 1):02d}-{1 + rng.randint(0, 2) * 9:02d}T12:00:00+00:00",
            "supersedes": None,
            "forget": rng.random() < 0.08,
        })
    for s in specs:
        earlier = [t for t in specs if t["i"] < s["i"] and t["private"] == s["private"]
                   and t["bot"] == s["bot"] and t["sensitivity"] == s["sensitivity"]]
        if earlier and rng.random() < 0.15:
            s["supersedes"] = rng.choice(earlier)["i"]
    queries = [" ".join(word() for _ in range(rng.randint(1, 3))) for _ in range(3)]
    queries.append(rng.choice(vocab)[:3] + rng.choice(vocab)[:2])  # often a partial word
    return {"rows": specs, "queries": queries, "subjects": vocab[:2], "entities": [e[0] for e in RANDOM_ENTITIES]}


_TEMPLATE: dict[str, Path] = {}


def fresh_store(path: Path, embeddings: Any) -> MemoryStore:
    """A store at `path` with no memories and the RANDOM_ENTITIES, copied from one built once
    per process (opening a new file runs the migrations, which is most of the cost of a small
    test store)."""
    if "db" not in _TEMPLATE:
        tdir = Path(tempfile.mkdtemp(prefix="invariance-template-"))
        template = MemoryStore(tdir / "template.db", embeddings)
        for name, etype, aliases in RANDOM_ENTITIES:
            template.add_entity(name, etype, aliases, "")
        template.close()
        _TEMPLATE["db"] = tdir / "template.db"
    shutil.copyfile(_TEMPLATE["db"], path)
    store = MemoryStore(path, embeddings)
    store._conn.execute("PRAGMA synchronous = OFF")  # a throwaway test store
    return store


def build_spec(store: MemoryStore, spec: dict[str, Any], *, include_private: bool) -> dict[int, str]:
    """Write a random_store_spec into a store from fresh_store (private rows left out of a
    plain one), in one write unit."""
    ids: dict[int, str] = {}
    with store._write_transaction(), stable_ids(store):
        for s in spec["rows"]:
            if s["private"] and not include_private:
                continue
            sup = ids.get(s["supersedes"]) if s["supersedes"] is not None else None
            if sup is not None:
                if store._conn.execute("SELECT superseded_by FROM memories WHERE id = ?", (sup,)).fetchone()[0]:
                    sup = None
            kw = dict(tags=s["tags"], subject=s["subject"], created_at=s["created_at"],
                      entities=s["entities"], sensitivity=s["sensitivity"])
            if sup is not None:
                kw["supersedes_id"] = sup
            ids[s["i"]] = store.remember(s["text"], "fact", s["bot"], **kw)
        for s in spec["rows"]:
            if s["forget"] and s["i"] in ids:
                store.forget(ids[s["i"]], "test", "juno")
    return ids


def visible_ids(store: MemoryStore, viewer: str | None, client_id: str) -> list[str]:
    """Every memory id the viewer may see (all states), oldest first."""
    sql, params = store._visible_clause(viewer, client_id)
    return [r[0] for r in store._conn.execute(
        f"SELECT m.id FROM memories m WHERE 1 = 1{sql} ORDER BY m.rowid", params)]


def differences(a: dict[str, Any], b: dict[str, Any]) -> list[str]:
    """The snapshot keys whose values differ."""
    keys = sorted(set(a) | set(b))
    dump = lambda v: json.dumps(v, sort_keys=True, default=str)  # noqa: E731
    return [k for k in keys if dump(a.get(k)) != dump(b.get(k))]


def assert_invariant(
    full: MemoryStore, plain: MemoryStore, *, viewer: str | None, client_id: str,
    queries: list[str], **kw: Any,
) -> None:
    """The restricted viewer's snapshot is the same on both stores. The memory ids for history
    are the ones visible on the plain store (they must exist and be visible on both)."""
    if "memory_ids" not in kw:
        kw["memory_ids"] = visible_ids(plain, viewer, client_id)
    a = snapshot(full, viewer=viewer, client_id=client_id, queries=queries, **kw)
    b = snapshot(plain, viewer=viewer, client_id=client_id, queries=queries, **kw)
    diff = differences(a, b)
    assert not diff, f"{len(diff)} of {len(a)} read paths differ for {viewer}/{client_id}: {diff[:12]}"


def assert_bubble_invariant(
    full: MemoryStore, plain: MemoryStore, *, project: str, topic: str,
    viewer: str | None, client_id: str, **kw: Any,
) -> dict[str, Any]:
    """The caller's bubble is the same on a store with hidden rows and one built without them."""
    a = bubble_view(full, project=project, topic=topic, viewer=viewer, client_id=client_id, **kw)
    b = bubble_view(plain, project=project, topic=topic, viewer=viewer, client_id=client_id, **kw)
    diff = differences(a, b)
    assert not diff, f"bubble differs for {viewer}/{client_id} {project!r}/{topic!r}: {diff[:12]}"
    return a
