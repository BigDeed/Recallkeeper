from __future__ import annotations

import dataclasses
import functools
import hashlib
import json
import logging
import math
import os
import re
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from datetime import date, datetime, timedelta, timezone, tzinfo
from pathlib import Path
from typing import Any, Callable, Iterator, Sequence, TypeVar

import numpy as np

from recallkeeper_mcp.bots import author_match_slugs, require_bot, valid_ids
from recallkeeper_mcp.config import (
    RECALL_KEYWORD_MAX_DF_SHARE,
    RECALL_KEYWORD_MIN_DF,
    RecallFloor,
    parse_min_cosine,
)
from recallkeeper_mcp.embeddings import EmbeddingService, pack_vector
from recallkeeper_mcp.vector_index import VectorIndex, floor_passes, stable_top, z_stats
from recallkeeper_mcp.dates import (
    normalize_created_at,
    parse_created_at,
    parse_iso_date,
    resolve_event_date,
)
from recallkeeper_mcp.secrets_guard import check_no_secrets
from recallkeeper_mcp.sensitivity import (
    PRIVILEGED_VIEWERS,
    privileged_listing,
    classify,
    parse_sensitivity,
    rank,
    resolve_viewer,
)
from recallkeeper_mcp.entities import (
    EntityMatcher,
    add_entity as _add_entity,
    entities_of,
    entity_dict,
    link_memory,
    memory_haystack,
    require_entities,
    update_entity as _update_entity,
)
from recallkeeper_mcp.audit import differing_types
from recallkeeper_mcp.bubbles import (
    DEFAULT_BUDGET,
    PRIORITY_TAGS,
    BubbleItem,
    BubbleV1,
    clamp_budget,
    empty_bubble,
    item_from_row,
    pack_bubble,
    parse_since,
    prune_stale_next_steps,
    unchanged_bubble,
)
from recallkeeper_mcp.kinds import parse_kind
from recallkeeper_mcp import dblock, dbguard
from recallkeeper_mcp.migrations import SchemaVersionError, apply_migrations, schema_status
from recallkeeper_mcp.provenance import GOVERNED_KINDS, decide_kind
from recallkeeper_mcp.rejections import RejectedValueError
from recallkeeper_mcp.scopes import (
    ScopeError,
    WriteScope,
    call_scope,
    current_call_scope,
    parse_project,
    row_get,
    visibility_now,
)
from recallkeeper_mcp.visibility import (
    FLEET_CLIENT_ID,
    VisibilityScope,
    _projects_of,
    report_scope_for,
    scope_for,
)

log = logging.getLogger(__name__)

_WHITESPACE = re.compile(r"\s+")
# recall's LIKE fallback matches at most this many characters of the query.
TEXT_MATCH_CHARS = 200

# The bubble selector's bounded candidate pools. Every pool is fetched with
# one bounded query; a pool that comes back full marks the bubble partial.
_BUBBLE_CORE_LIMIT = 64
_BUBBLE_TAG_LIMIT = 24
_BUBBLE_POOL = 48
_BUBBLE_OVERLAP_PROJECTS_MAX = 8
_APPLIES_TO_RE = re.compile(r"^applies-to-([a-z0-9][a-z0-9-]*)$")
_SINGLETON_PROJECT_TAGS = ("goal", "next-step")

# FTS5's bm25 (sqlite ext/fts5/fts5_aux.c): k1, b, and the floor of a phrase's idf.
_BM25_K1 = 1.2
_BM25_B = 0.75
_BM25_MIN_IDF = 1e-6


def _fts_varints(blob: bytes) -> list[int]:
    """The SQLite varints packed in an FTS5 shadow-table value (docsize rows, averages)."""
    out: list[int] = []
    i, n = 0, len(blob)
    while i < n:
        value = 0
        for j in range(9):
            if i >= n:
                break
            byte = blob[i]
            i += 1
            if j == 8:
                value = (value << 8) | byte
                break
            value = (value << 7) | (byte & 0x7F)
            if not byte & 0x80:
                break
        out.append(value)
    return out


def _fts_row_tokens(size: bytes | None) -> int:
    """A row's length in tokens over all FTS columns, from its docsize value."""
    if not size:
        return 0
    blob = bytes(size)
    if max(blob) < 0x80:  # every column under 128 tokens: one byte each
        return sum(blob)
    return sum(_fts_varints(blob))


def _bm25_idf(rows: int, hits: int) -> float:
    """FTS5's idf of a phrase found in `hits` of `rows` rows."""
    idf = math.log((rows - hits + 0.5) / (hits + 0.5))
    return idf if idf > 0.0 else _BM25_MIN_IDF


# How far ahead of the server clock a sent created_at may be before it is replaced by the
# write time. A day covers a date-only value from a client east of UTC (read as UTC midnight).
FUTURE_CREATED_AT_SLACK = timedelta(days=1)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def normalize_content(content: str) -> str:
    return _WHITESPACE.sub(" ", content.strip().lower())


def content_hash(content: str) -> str:
    return hashlib.sha256(normalize_content(content).encode("utf-8")).hexdigest()


def parse_tags(tags: list[str] | None) -> list[str]:
    if not tags:
        return []
    return [t.strip() for t in tags if t and t.strip()]


def _escape_like(term: str) -> str:
    return term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _is_manual(sensitivity_source: str | None) -> bool:
    """Whether a row's class was set by hand with set_sensitivity (source "manual:<bot>")."""
    return bool(sensitivity_source) and str(sensitivity_source).startswith("manual:")


def _authority(provenance: str | None, note: int | bool, kind: str | None = None) -> int:
    """How far a row is trusted: the owner's own words first, then a real kind over a note.

    Within the owner's own words a rule or decision ranks above any other kind, so a owner_words
    decision with the same text as a owner_words fact still becomes a decision.
    """
    owned = provenance == "owner_words"
    real = not note
    governed = owned and real and kind in GOVERNED_KINDS
    return 2 * int(owned) + int(real) + int(governed)


# The same ranking in SQL (table alias m), so the duplicate check matches the strongest row.
_AUTHORITY_SQL = (
    "(2 * (m.provenance = 'owner_words') + (COALESCE(m.note, 0) = 0)"
    " + (m.provenance = 'owner_words' AND COALESCE(m.note, 0) = 0"
    " AND m.kind IN ('rule', 'decision')))"
)


def _highest(*candidates: tuple[str | None, str | None]) -> tuple[str, str | None]:
    """The highest sensitivity among (class, source) pairs. The first one wins a tie."""
    best: tuple[str, str | None] | None = None
    for cls, src in candidates:
        if cls is not None and (best is None or rank(cls) > rank(best[0])):
            best = (cls, src)
    assert best is not None
    return best


def _blank(value: str | None) -> bool:
    return not (value and value.strip())


# Query words that never make a keyword hit "real" for the recall relevance floor. Used ONLY to
# decide whether a candidate below the semantic floor is kept; never to change the FTS query or
# the keyword ranking (stopword filtering of keyword search is deferred). A word outside this
# list must also be rare enough (the df rule in MemoryStore._real_keyword_tokens) to count.
_COMMON_GRAMMAR = """
    a an the
    i me my mine myself you your yours yourself he him his she her hers its we our ours
    they them their theirs this that these those there here some any
    is are was were be been being do does did doing done have has had having
    could would should shall might must
    what which whom whose how when where why
    of in on to for with about from by as into onto than
    and or but if so
    ll re ve
"""
# Negators match every rule written as "never ..." or "do not ...", so they say nothing about
# the topic of a query.
_COMMON_NEGATORS = "not no never nothing without cannot don doesn didn won isn aren wasn"
_COMMON_VERBS = "want wants like likes tell think know need please get make use"
_COMMON_SPANISH = "el la los las de del que en es un una y por para con se lo"
# Ordinary words that occur in bot ids or aliases (for example "doctor", "ops-lead",
# "smoke"): a person searching for them means the thing, not the bot, so they stay keywords.
_BOT_WORDS_KEPT_AS_KEYWORDS = frozenset(
    """
    agent audit bot bug code doctor import imported lead manager migration ops outlook
    owner report reporter seed smoke system zero
    """.split()
)


def _bot_name_words() -> frozenset[str]:
    """Words of registered bot ids, display names and aliases: bot
    names occur in a large share of memories, so they say little about a query's topic."""
    from recallkeeper_mcp.bots import REGISTRY

    words: set[str] = set()
    for slug, (display, aliases) in REGISTRY.items():
        for name in (slug, display, *aliases):
            words.update(re.findall(r"\w+", name.lower()))
    return frozenset(words - _BOT_WORDS_KEPT_AS_KEYWORDS)


_BOT_NAME_WORDS = _bot_name_words()

RECALL_COMMON_WORDS = frozenset(
    " ".join((_COMMON_GRAMMAR, _COMMON_NEGATORS, _COMMON_VERBS, _COMMON_SPANISH)).split()
) | _BOT_NAME_WORDS

# A contraction ending after an apostrophe ("what's", "don't", "I'd") says nothing about the
# topic; it is dropped from the query before deciding real keywords. "O'Brien" is kept.
_CONTRACTION_ENDING = re.compile(r"(?<=\w)['\u2019](?:s|t|d|m|ll|re|ve)\b", re.IGNORECASE)


def _floor_words(query: str) -> list[str]:
    """The query words that may count as real keywords: lower case, no contraction endings,
    not in RECALL_COMMON_WORDS, each once. Same \\w+ tokens as the keyword search."""
    text = _CONTRACTION_ENDING.sub("", query.lower())
    return [t for t in dict.fromkeys(re.findall(r"\w+", text)) if t not in RECALL_COMMON_WORDS]

_F = TypeVar("_F", bound=Callable[..., Any])


def _locked(fn: _F) -> _F:
    """Run a store method while holding the store lock (re-entrant)."""

    @functools.wraps(fn)
    def wrapper(self: "MemoryStore", *args: Any, **kwargs: Any) -> Any:
        with self._write_lock:
            return fn(self, *args, **kwargs)

    return wrapper  # type: ignore[return-value]


class MemoryStore:
    """The memory database.

    Threads: one RLock (`_write_lock`) guards the shared connection, the transaction state and
    the vector index. Every public method that touches the connection takes it, so a reader
    never sees another thread's uncommitted rows. A server that runs tool calls in worker
    threads should still wrap each call's store work in `with store.exclusive():`. Lock order:
    the store lock first, then the embedding model's lock, never the reverse (the background
    backfill embeds without holding the store lock).
    """

    def __init__(
        self,
        db_path: Path,
        embeddings: EmbeddingService,
        busy_timeout_ms: int = 5000,
        *,
        recall_min_cosine: float | None = None,
        recall_soft_cosine: float | None = None,
        recall_min_z: float | None = None,
        recall_hub_z: float | None = None,
        recall_floor: RecallFloor | None = None,
        migrate: bool = True,
        allow_create: bool = False,
    ) -> None:
        # Before anything is created: a missing database in a used folder is an error, not
        # a new empty store (dbguard). restore and migrate pass allow_create=True.
        dbguard.check_database(db_path, allow_create=allow_create)
        if not migrate:
            # Read-only check before anything is opened or written. A file that does not
            # exist yet may still be initialized.
            status = schema_status(db_path)
            if status.exists and not status.ok:
                raise SchemaVersionError(status.describe())
        self.db_path = db_path
        self.embeddings = embeddings
        # The recall relevance floor: `recall_floor`, else config defaults overridden by the
        # RECALLKEEPER_RECALL_* environment, then by the single-value arguments.
        base = recall_floor or RecallFloor.from_env()
        self.recall_floor = dataclasses.replace(
            base,
            **{
                name: value
                for name, value in (
                    ("hard", recall_min_cosine),
                    ("soft", recall_soft_cosine),
                    ("min_z", recall_min_z),
                    ("hub_z", recall_hub_z),
                )
                if value is not None
            },
        )
        self._closed = False
        self._write_lock = threading.RLock()
        self._tx_depth = 0
        self._tx_failed = False
        # Vector index plus the index changes of the open write unit, applied after its COMMIT.
        self._index = VectorIndex()
        self._vec_queue: list[tuple[Any, ...]] = []
        self._index_tainted = False
        # Bumped at the end of every outermost write unit (commit or rollback); with
        # PRAGMA data_version it keys the recall statistics caches.
        self._write_gen = 0
        self._stat_cache: dict[Any, Any] = {}
        self._stat_cache_key: Any = None
        self._fts_cache_data: dict[Any, Any] = {}
        self._fts_cache_key: Any = None
        # Whether any row is scoped or expires (see _has_scoped_rows), keyed like the caches.
        self._scoped_key: Any = None
        self._scoped_value = False
        # Dimension of the current model's vectors, learned from the store's own embeddings.
        self._model_dim: int | None = None
        # Foreground embeddings (recall, remember, supersede) in progress or waiting; the
        # backfill gives way to them between texts.
        self._fg_embeds = 0
        self._fg_lock = threading.Lock()
        self._maint_thread: threading.Thread | None = None
        self._maint_stop = threading.Event()
        self.maintenance_join_timeout = 5.0
        # Use counts (R3-b item 2): rows that recall, ask and brief returned, counted in memory
        # and written by flush_use_counts (a background thread, and close()). Never written in
        # the read path. They do not change ranking; the summary job reads them.
        self._use_lock = threading.Lock()
        self._use_counts: dict[str, int] = {}
        self._use_last: dict[str, str] = {}
        self._use_thread: threading.Thread | None = None
        self._use_stop = threading.Event()
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock_fd: int | None = dblock.acquire_shared(db_path)
        try:
            self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
            self._conn.row_factory = sqlite3.Row
            self._conn.execute(f"PRAGMA busy_timeout={int(busy_timeout_ms)}")
            self._enable_wal(busy_timeout_ms)
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._init_schema()
        except BaseException:
            self.close()
            raise
        dbguard.write_marker(db_path, schema_status(db_path).db_version)

    def _enable_wal(self, timeout_ms: int) -> None:
        """Switch to WAL. SQLite does not apply the busy timeout to this switch on a
        fresh file, so retry while another process is doing the same."""
        deadline = time.monotonic() + max(timeout_ms, 1000) / 1000
        while True:
            try:
                self._conn.execute("PRAGMA journal_mode=WAL")
                return
            except sqlite3.OperationalError as exc:
                if "locked" not in str(exc) or time.monotonic() >= deadline:
                    raise
                time.sleep(0.05)

    def close(self) -> None:
        """Stop the embedding maintenance and use count threads, write the pending use counts,
        then roll back anything open, close the connection and drop the file lock. Idempotent."""
        self.stop_embedding_maintenance()
        self._use_stop.set()
        if not self._closed:
            self.flush_use_counts()
        with self._write_lock:
            if self._closed:
                return
            self._closed = True
            self._index.invalidate()
            self._vec_queue = []
            try:
                conn = getattr(self, "_conn", None)
                if conn is not None:
                    try:
                        if conn.in_transaction:
                            conn.rollback()
                    finally:
                        conn.close()
            finally:
                if self._lock_fd is not None:
                    fd, self._lock_fd = self._lock_fd, None
                    dblock.release(fd)

    # At most this many different rows wait for a flush; more are dropped (counted in the log),
    # so a database that keeps failing cannot grow the counter forever.
    USE_COUNT_MAX_IDS = 100_000
    USE_FLUSH_SECONDS = 60.0

    def note_use(self, ids: Sequence[str], *, now: str | None = None) -> None:
        """Count rows a read tool returned to its caller. Memory only, never the database."""
        if not ids:
            return
        stamp = now or utc_now_iso()
        with self._use_lock:
            for mid in ids:
                if not mid:
                    continue
                if mid not in self._use_counts and len(self._use_counts) >= self.USE_COUNT_MAX_IDS:
                    continue
                self._use_counts[mid] = self._use_counts.get(mid, 0) + 1
                self._use_last[mid] = stamp

    def flush_use_counts(self) -> int:
        """Write the counted uses in one short transaction (memory_use: last_recalled_at,
        recall_count). Returns the rows written. Never raises: on failure the counts are put
        back for the next flush and the error is logged."""
        with self._use_lock:
            counts, last = self._use_counts, self._use_last
            self._use_counts, self._use_last = {}, {}
        if not counts:
            return 0
        try:
            with self._write_lock:
                if self._closed:
                    raise RuntimeError("store is closed")
                with self._write_transaction(touches_memories=False):
                    self._conn.executemany(
                        "INSERT INTO memory_use (memory_id, last_recalled_at, recall_count) "
                        "VALUES (?, ?, ?) ON CONFLICT(memory_id) DO UPDATE SET "
                        "recall_count = recall_count + excluded.recall_count, "
                        "last_recalled_at = MAX(last_recalled_at, excluded.last_recalled_at)",
                        [(mid, last[mid], n) for mid, n in counts.items()],
                    )
            return len(counts)
        except Exception as exc:  # noqa: BLE001 - a failed flush must never break the service
            log.warning("Use count flush failed (%s); kept %d rows for the next try", type(exc).__name__, len(counts))
            with self._use_lock:
                for mid, n in counts.items():
                    if mid in self._use_counts or len(self._use_counts) < self.USE_COUNT_MAX_IDS:
                        self._use_counts[mid] = self._use_counts.get(mid, 0) + n
                        prev = self._use_last.get(mid)
                        self._use_last[mid] = max(prev, last[mid]) if prev else last[mid]
            return 0

    def start_use_flush(self, interval: float | None = None) -> bool:
        """Start the background use count flush (a daemon thread, every `interval` seconds,
        default USE_FLUSH_SECONDS). False if it is already running. close() stops it and
        flushes once more."""
        with self._write_lock:
            if self._closed:
                raise RuntimeError("The store is closed")
            if self._use_thread is not None and self._use_thread.is_alive():
                return False
            stop = threading.Event()
            self._use_stop = stop
            wait = float(interval if interval is not None else self.USE_FLUSH_SECONDS)

            def loop() -> None:
                while not stop.wait(wait):
                    if self._closed:
                        break
                    self.flush_use_counts()

            thread = threading.Thread(target=loop, name="recallkeeper-use-flush", daemon=True)
            self._use_thread = thread
            thread.start()
        return True

    def checkpoint(self, mode: str = "TRUNCATE") -> tuple[int, int, int]:
        """Run a WAL checkpoint. Returns (busy, log, checkpointed). Never raises."""
        mode = mode.upper()
        if mode not in ("PASSIVE", "FULL", "RESTART", "TRUNCATE"):
            mode = "TRUNCATE"
        try:
            with self._write_lock:
                row = self._conn.execute(f"PRAGMA wal_checkpoint({mode})").fetchone()
            return (int(row[0]), int(row[1]), int(row[2]))
        except Exception:
            log.exception("WAL checkpoint (%s) failed", mode)
            return (1, -1, -1)

    @contextmanager
    def exclusive(self) -> Iterator[MemoryStore]:
        """Hold the store lock for one unit of work (for example one tool call).

        The lock is re-entrant, so store methods called inside work as usual. Never wait for
        the embedding model's lock and then enter this (lock order: store lock first).
        """
        with self._write_lock:
            yield self

    @contextmanager
    def _write_transaction(self, *, touches_memories: bool = True) -> Iterator[None]:
        """One write unit. Same-thread re-entry joins the outer unit.

        `touches_memories=False` is for a unit that writes only tables no read cache depends on
        (feedback, memory_use): it keeps the recall statistics caches (`_write_gen` is not
        bumped). Anything that writes memories, memory_entities or entities must leave it True.

        Only the outermost level runs BEGIN IMMEDIATE, COMMIT and ROLLBACK. An
        exception at any level propagates, and the outermost level rolls back
        everything. The connection is never left inside a transaction. Vector index
        changes queued during the unit are applied after the COMMIT and dropped on
        a rollback.
        """
        with self._write_lock:
            if self._tx_depth > 0:
                self._tx_depth += 1
                try:
                    yield
                except BaseException:
                    self._tx_failed = True  # the outer level must not commit this unit
                    raise
                finally:
                    self._tx_depth -= 1
                return
            if self._conn.in_transaction:
                log.warning("Connection was left mid-transaction; rolling back before write")
                self._conn.rollback()
            self._tx_depth = 1
            self._tx_failed = False
            self._vec_queue = []
            self._index_tainted = False
            committed = False
            try:
                self._conn.execute("BEGIN IMMEDIATE")
                yield
                if self._tx_failed:
                    raise RuntimeError(
                        "An inner write failed and its error was caught; "
                        "the whole write unit was rolled back"
                    )
                self._conn.commit()
                committed = True
            except BaseException:
                if self._conn.in_transaction:
                    self._conn.rollback()
                raise
            finally:
                queue, self._vec_queue = self._vec_queue, []
                tainted, self._index_tainted = self._index_tainted, False
                self._tx_depth = 0
                self._tx_failed = False
                if touches_memories or not committed:
                    self._write_gen += 1
                if committed:
                    self._apply_vector_queue(queue)
                elif tainted:
                    # The index read this unit's uncommitted rows: re-read the id list (cheap).
                    self._index.mark_stale()

    def _apply_vector_queue(self, queue: list[tuple[Any, ...]]) -> None:
        """Apply a committed unit's vector changes to the index. Never raises."""
        try:
            for op in queue:
                if op[0] == "add":
                    self._index.add(op[1], op[2], rowid=op[3])
                else:
                    self._index.remove(op[1])
        except Exception:
            log.exception("Vector index update failed; the index will reload")
            self._index.invalidate()

    def _store_vector(self, memory_id: str, vector: Any, *, only_if_present: bool = False) -> bool:
        """The one place that writes memory_embeddings. Runs inside `_write_transaction`.

        Writes the vector and queues it for the index (applied after COMMIT). With
        `only_if_present`, the insert is `INSERT OR IGNORE` and only happens while the
        memory still exists and is not forgotten (used by the backfill). True when stored.
        """
        if self._tx_depth == 0:
            raise RuntimeError("_store_vector must run inside _write_transaction")
        arr = np.asarray(vector, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            raise ValueError("Empty embedding vector")
        expected = self._model_dim
        if expected is None and self._index.loaded and len(self._index):
            expected = self._index.dim
        if expected is not None and arr.size != expected:
            raise ValueError(
                f"Embedding vector has {arr.size} dimensions; the model's vectors have {expected}"
            )
        blob = pack_vector(arr)
        if only_if_present:
            cur = self._conn.execute(
                "INSERT OR IGNORE INTO memory_embeddings (memory_id, vector) "
                "SELECT ?, ? WHERE EXISTS "
                "(SELECT 1 FROM memories WHERE id = ? AND forgotten_at IS NULL)",
                (memory_id, blob, memory_id),
            )
        else:
            cur = self._conn.execute(
                "INSERT INTO memory_embeddings (memory_id, vector) VALUES (?, ?)",
                (memory_id, blob),
            )
        if cur.rowcount != 1:
            return False
        self._vec_queue.append(("add", memory_id, arr, cur.lastrowid))
        return True

    def _vector_index(self) -> VectorIndex:
        """The index, brought up to date with the database. Caller holds the store lock."""
        if self._index.refresh(self._conn) and self._tx_depth > 0:
            self._index_tainted = True
        return self._index

    @property
    def recall_min_cosine(self) -> float:
        """The hard cosine floor of recall (see `recall_floor`)."""
        return self.recall_floor.hard

    def _note_model_dim(self, vector: Any) -> None:
        """Remember the current model's vector dimension (from a vector it just produced)."""
        if vector is None:
            return
        dim = int(np.asarray(vector).reshape(-1).shape[0])
        if dim and dim != self._model_dim:
            with self._write_lock:
                self._model_dim = dim
                self._index.prefer_dim(dim)

    def _embed_foreground(self, text: str) -> Any:
        """Embed one text for a tool call (a query or a new memory), or None when embeddings
        are off. Callers run it before opening a write transaction, so BEGIN IMMEDIATE never
        waits on the model. The backfill gives way to it between its texts."""
        if not self.embeddings.enabled:
            return None
        with self._fg_lock:
            self._fg_embeds += 1
        try:
            vec = self.embeddings.embed_one(text)
        finally:
            with self._fg_lock:
                self._fg_embeds -= 1
        self._note_model_dim(vec)
        return vec

    def _stats_cache(self) -> dict[Any, Any]:
        """A cache for per-query statistics that is emptied whenever the data may have changed
        (a commit on another connection, or any write unit on this one). Caller holds the lock.
        Inside a transaction (a write unit, or a read snapshot such as bubble's) the cache is
        ephemeral: a fresh dict each call, so statistics read under an old snapshot can never
        be stored under a newer data version."""
        if self._conn.in_transaction:
            return {}
        version = int(self._conn.execute("PRAGMA data_version").fetchone()[0])
        key = (version, self._write_gen, self._tx_depth > 0)
        if key != self._stat_cache_key or self._tx_depth > 0:
            self._stat_cache = {}
            self._stat_cache_key = key
        return self._stat_cache

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS memories (
                id TEXT PRIMARY KEY,
                content TEXT NOT NULL,
                kind TEXT NOT NULL CHECK (kind IN ('fact','decision','preference','rule','event')),
                source_bot TEXT NOT NULL,
                subject TEXT,
                tags TEXT NOT NULL DEFAULT '[]',
                content_hash TEXT NOT NULL,
                created_at TEXT NOT NULL,
                superseded_by TEXT REFERENCES memories(id),
                forgotten_at TEXT,
                forget_reason TEXT,
                forget_source_bot TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_memories_kind ON memories(kind);
            CREATE INDEX IF NOT EXISTS idx_memories_hash ON memories(content_hash);
            CREATE INDEX IF NOT EXISTS idx_memories_created ON memories(created_at);
            CREATE INDEX IF NOT EXISTS idx_memories_superseded ON memories(superseded_by);
            CREATE INDEX IF NOT EXISTS idx_memories_forgotten ON memories(forgotten_at);

            CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
                content,
                subject,
                tags,
                content='memories',
                content_rowid='rowid',
                tokenize='porter unicode61'
            );

            CREATE TABLE IF NOT EXISTS memory_embeddings (
                memory_id TEXT PRIMARY KEY REFERENCES memories(id) ON DELETE CASCADE,
                vector BLOB NOT NULL
            );
            """
        )
        if self._conn.in_transaction:
            self._conn.commit()
        self._ensure_fts_triggers()
        apply_migrations(self._conn, self.db_path)

    _FTS_TRIGGERS = (
        """CREATE TRIGGER IF NOT EXISTS memories_fts_insert AFTER INSERT ON memories BEGIN
            INSERT INTO memories_fts(rowid, content, subject, tags)
            VALUES (new.rowid, new.content, COALESCE(new.subject,''), new.tags);
        END""",
        """CREATE TRIGGER IF NOT EXISTS memories_fts_delete AFTER DELETE ON memories BEGIN
            INSERT INTO memories_fts(memories_fts, rowid, content, subject, tags)
            VALUES ('delete', old.rowid, old.content, COALESCE(old.subject,''), old.tags);
        END""",
        """CREATE TRIGGER IF NOT EXISTS memories_fts_update AFTER UPDATE ON memories BEGIN
            INSERT INTO memories_fts(memories_fts, rowid, content, subject, tags)
            VALUES ('delete', old.rowid, old.content, COALESCE(old.subject,''), old.tags);
            INSERT INTO memories_fts(rowid, content, subject, tags)
            VALUES (new.rowid, new.content, COALESCE(new.subject,''), new.tags);
        END""",
    )

    def _ensure_fts_triggers(self) -> None:
        def missing() -> bool:
            existing = {
                row[0]
                for row in self._conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='trigger' AND name LIKE 'memories_fts_%'"
                )
            }
            return "memories_fts_insert" not in existing

        if not missing():
            return
        with self._write_transaction():
            # Re-check under the write lock: another process may have created them.
            if missing():
                for ddl in self._FTS_TRIGGERS:
                    self._conn.execute(ddl)
                self._rebuild_fts()

    def _rebuild_fts(self) -> None:
        count = self._conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
        if count:
            self._conn.execute("INSERT INTO memories_fts(memories_fts) VALUES('rebuild')")

    def _row_to_dict(self, row: sqlite3.Row) -> dict[str, Any]:
        tags = json.loads(row["tags"]) if row["tags"] else []
        superseded = row["superseded_by"] is not None
        return {
            "id": row["id"],
            "content": row["content"],
            "kind": "note" if row["note"] else row["kind"],
            "source_bot": row["source_bot"],
            "subject": row["subject"],
            "tags": tags,
            "provenance": row["provenance"],
            "source_ref": row["source_ref"],
            "entities": entities_of(self._conn, row["id"]),
            "created_at": row["created_at"],
            "event_date": row["event_date"],
            "event_date_source": row["event_date_source"],
            "sensitivity": row["sensitivity"],
            "superseded": superseded,
            **self._scope_item(row),
        }

    @staticmethod
    def _write_scope_out(row: Any) -> dict[str, Any]:
        """The scope keys of a write's response (remember, supersede): always the same two."""
        return {
            "scope": row_get(row, "scope") or "shared",
            "expires_at": row_get(row, "expires_at"),
        }

    @staticmethod
    def _scope_item(row: Any) -> dict[str, Any]:
        """The scope keys of a returned item: scope always, the rest only when set."""
        item: dict[str, Any] = {"scope": row_get(row, "scope") or "shared"}
        key = row_get(row, "scope_key")
        if key is not None and item["scope"] == "project":
            item["project"] = key
        expires = row_get(row, "expires_at")
        if expires is not None:
            item["expires_at"] = expires
        return item

    def _write_extras(
        self,
        content: str,
        subject: str | None,
        tags: list[str],
        bot: str,
        created_at: str,
        event_date: str | None = None,
    ) -> dict[str, Any]:
        """Extra column values computed on every write. Extended by later steps."""
        day, source = resolve_event_date(content, created_at, event_date)
        return {"event_date": day, "event_date_source": source}

    def remember(self, *args: Any, **kwargs: Any) -> str:
        return self.remember_detailed(*args, **kwargs)["id"]

    def remember_detailed(
        self,
        content: str,
        kind: str,
        source_bot: str,
        tags: list[str] | None = None,
        subject: str | None = None,
        supersedes_id: str | None = None,
        created_at: str | None = None,
        entities: list[str] | None = None,
        provenance: str | None = None,
        source_ref: str | None = None,
        enforce: bool = True,
        event_date: str | None = None,
        sensitivity: str | None = None,
        client_id: str = "fleet",
        *,
        vector: Any = None,
        written_by: str | None = None,
        entity_link_source: str = "manual",
        write_scope: WriteScope | None = None,
    ) -> dict[str, Any]:
        """Store a memory and report what was actually stored.

        `enforce=False` is for trusted admin imports only: it skips the rule that only
        the owner's own words can be a rule or decision. `client_id` is the calling token's
        client: duplicate and supersede checks only match rows that client may see.
        `vector` is a precomputed embedding of `content` (for example from a near-duplicate
        check) that is stored instead of embedding the text again. Otherwise the text is
        embedded here, BEFORE the write transaction starts, so BEGIN IMMEDIATE never waits on
        the model (the vector is only stored when the write creates a new row). `written_by`
        is stamped on a new row (default: `client_id`, the calling token's client).
        `entity_link_source` is the link source of `entities` (the summary job passes "system",
        so its own links never count as a bot's links made on purpose). `write_scope` is where
        the row goes (default shared, see scopes.py).
        """
        if vector is None:
            vector = self._embed_foreground(content)
        with self._narrowed_to(write_scope):
            near_duplicate = self._near_duplicate_hint(content, vector, source_bot, client_id)
        with self._write_transaction():
            out = self._remember_detailed_in_tx(
                content,
                kind,
                source_bot,
                tags=tags,
                subject=subject,
                supersedes_id=supersedes_id,
                created_at=created_at,
                entities=entities,
                provenance=provenance,
                source_ref=source_ref,
                enforce=enforce,
                event_date=event_date,
                sensitivity=sensitivity,
                client_id=client_id,
                vector=vector,
                written_by=written_by,
                entity_link_source=entity_link_source,
                near_duplicate=near_duplicate,
                write_scope=write_scope,
            )
        return self._after_owner_write(out, source_bot, client_id)

    def _after_owner_write(
        self, out: dict[str, Any], source_bot: str, client_id: str
    ) -> dict[str, Any]:
        """The owner's own new rule, decision or preference retires the older one it changes
        (owner_updates.py), in a transaction of its own after the write committed. The response
        names each replaced memory the caller may see in a warning (the same shape as the
        supersede warning), so the bot knows nothing is left to ask the owner."""
        from recallkeeper_mcp.owner_updates import OWNER_KINDS, apply_for_new_row

        if out.get("duplicate") or out.get("provenance") != "owner_words":
            return out
        if out.get("kind") not in OWNER_KINDS or out.get("sensitivity") != "normal":
            return out
        if out.get("scope", "shared") != "shared":
            return out
        replaced = apply_for_new_row(self, out["id"])
        for old_id in replaced:
            row = self._conn.execute("SELECT * FROM memories WHERE id = ?", (old_id,)).fetchone()
            if row is not None and self._can_view(row, source_bot, client_id):
                out["warnings"].append(
                    f"replaces {old_id}: the owner's newer words changed it, so it was superseded "
                    "on its own (kept in history; receipts lists it and undo reverses it)"
                )
        return out

    def _near_duplicate_hint(
        self, content: str, vector: Any, source_bot: str, client_id: str
    ) -> tuple[str, float] | None:
        """The closest near-duplicate the writer may see, if the text rewords an existing row.

        `remember` deduped only on an exact content hash, while `ingest` also caught rewording
        of the same fact through embedding similarity. Two agents could therefore store the
        same fact twice, and `ask` would then have to pick between two "newest" values.

        This is a hint only: the write still goes through, and the caller gets a warning naming
        the row. Merging automatically would be wrong, because a reworded write is often a
        deliberate correction or a genuinely different statement that happens to read the same
        way, and silently superseding it would lose history (`supersede` keeps it).
        """
        if vector is None or not self.embeddings.enabled:
            return None
        from recallkeeper_mcp.ingest import find_near_duplicate

        try:
            hit = find_near_duplicate(
                self, content, source_bot, client_id, qvec=vector
            )
        except Exception:  # noqa: BLE001 - a hint must never fail a write
            log.debug("near-duplicate check skipped", exc_info=True)
            return None
        return hit

    def _remember_detailed_in_tx(
        self,
        content: str,
        kind: str,
        source_bot: str,
        tags: list[str] | None = None,
        subject: str | None = None,
        supersedes_id: str | None = None,
        created_at: str | None = None,
        entities: list[str] | None = None,
        provenance: str | None = None,
        source_ref: str | None = None,
        enforce: bool = True,
        event_date: str | None = None,
        sensitivity: str | None = None,
        *,
        client_id: str,
        skip_secret_check: bool = False,
        inherit_entities_from: str | None = None,
        vector: Any = None,
        written_by: str | None = None,
        entity_link_source: str = "manual",
        near_duplicate: tuple[str, float] | None = None,
        write_scope: WriteScope | None = None,
    ) -> dict[str, Any]:
        if kind != "note":
            parse_kind(kind)
        bot = require_bot(source_bot)
        where = write_scope or WriteScope()
        self._check_write_scope(where, client_id)
        if event_date:
            event_date = parse_iso_date(event_date)
        # created_at is stored in UTC. The event date fallback still reads the caller's own
        # day from the value as sent, so a late evening write stays on its local day.
        future_note: str | None = None
        if created_at is None or created_at == "":
            ts = utc_now_iso()
            event_basis = ts
        else:
            event_basis = parse_created_at(created_at).isoformat()
            ts = normalize_created_at(created_at)
            now_ts = utc_now_iso()
            if datetime.fromisoformat(ts) > datetime.fromisoformat(now_ts) + FUTURE_CREATED_AT_SLACK:
                # A write time in the future would make this row "newer" than every real
                # change written after it (owner_updates.py, supersede order, ask's "latest").
                # Provenance downgrades rather than rejects, and so does this: the row is kept,
                # stamped with the time it was actually written.
                future_note = (
                    f"created_at {ts} is in the future, so the row was stored with the time it "
                    f"was written ({now_ts}) instead"
                )
                ts = now_ts
                event_basis = now_ts
        explicit = require_entities(self._conn, entities) if entities else []
        decision = decide_kind(kind, provenance, source_ref, bot, enforce)
        tag_list = parse_tags(tags)
        ref = source_ref.strip() if source_ref and source_ref.strip() else None
        if not skip_secret_check:
            check_no_secrets(content, subject, " ".join(tag_list))
            check_no_secrets(ref, cards=False)
        asked_sens = parse_sensitivity(sensitivity) if sensitivity else None
        ch = content_hash(content)
        if decision.provenance == "owner_words":
            from recallkeeper_mcp.client_policy import owner_level

            owner_words = owner_level(client_id)
        else:
            owner_words = False
        self._refuse_rejected(
            content, ch, subject, owner_words, bot=bot, client_id=client_id, entities=explicit, tags=tag_list
        )
        # A row the writer may not see never counts as a duplicate: reporting its id would
        # reveal that it exists, so the writer gets a row of its own instead. Among the
        # visible rows with this text, the strongest one (then the oldest) is compared.
        # A duplicate is only one in the same scope: an agent's private note does not make the
        # same text shared, and a shared row does not stand in for a session note.
        with self._narrowed_to(where):
            visible_sql, visible_params = self._visible_clause(bot, client_id)
        same_sql, same_params = self._same_scope_sql(where, bot)
        existing = self._conn.execute(
            f"""
            SELECT m.* FROM memories m
            WHERE m.content_hash = ? AND m.forgotten_at IS NULL AND m.superseded_by IS NULL
              AND m.hidden_by IS NULL
            {visible_sql}{same_sql}
            ORDER BY {_AUTHORITY_SQL} DESC, m.created_at, m.id
            LIMIT 1
            """,
            (ch, *visible_params, *same_params),
        ).fetchone()
        new_auth = _authority(decision.provenance, decision.note, decision.stored_kind)
        replaces: sqlite3.Row | None = None
        if existing:
            old_kind = "note" if existing["note"] else existing["kind"]
            old_auth = _authority(existing["provenance"], existing["note"], existing["kind"])
            lateral = (
                new_auth == old_auth
                and decision.effective_kind != old_kind
                and supersedes_id == existing["id"]
            )
            if not (new_auth > old_auth or lateral):
                return self._update_duplicate_in_tx(
                    existing,
                    bot=bot,
                    subject=subject,
                    tag_list=tag_list,
                    ref=ref,
                    explicit=explicit,
                    asked_sens=asked_sens,
                    event_date=event_date,
                    may_fill=new_auth >= old_auth,
                    supersedes_id=supersedes_id,
                    inherit_entities_from=inherit_entities_from,
                    client_id=client_id,
                )
            # The request carries more authority (or is an explicit kind change of this very
            # row): it becomes a new row that supersedes the existing one. The new row keeps
            # the existing subject when it brings none, and the existing tags. It keeps the
            # existing source_ref too, unless that would make a weaker row's reference the
            # evidence for the owner's own words.
            replaces = existing
            if _blank(subject) and not _blank(existing["subject"]):
                subject = existing["subject"]
            old_tags = json.loads(existing["tags"]) if existing["tags"] else []
            tag_list = list(dict.fromkeys([*old_tags, *tag_list]))
            if ref is None and existing["source_ref"] and (
                decision.provenance != "owner_words" or existing["provenance"] == "owner_words"
            ):
                ref = existing["source_ref"]
                decision = decide_kind(kind, provenance, ref, bot, enforce)

        # source_ref goes into the classifier haystack too (a path like medical/jonah.md).
        auto_sens = classify(content, subject, [*tag_list, ref] if ref else tag_list)
        sens, sens_source = _highest((auto_sens, "auto"), (asked_sens, "explicit"))
        manual_kept = False
        if replaces is not None:
            old_class = (replaces["sensitivity"], replaces["sensitivity_source"])
            if _is_manual(replaces["sensitivity_source"]):
                # A class set by hand overrides the classifier's verdict on the shared text
                # only. Metadata the new row adds is still classified, and an explicit
                # request still raises the class.
                meta_sens = classify("", *self._added_metadata(replaces, subject, tag_list, ref))
                sens, sens_source = _highest(old_class, (meta_sens, "auto"), (asked_sens, "explicit"))
                manual_kept = rank(auto_sens) > rank(sens)
            else:
                sens, sens_source = _highest((sens, sens_source), old_class)
        from_replaced = replaces is not None and (sens, sens_source) == (
            replaces["sensitivity"], replaces["sensitivity_source"]
        )

        warnings = list(decision.warnings)
        if future_note:
            warnings.append(future_note)
        if asked_sens and rank(asked_sens) < rank(sens):
            reason = f"the row it replaces is {sens}" if from_replaced else f"the text reads as {sens}"
            warnings.append(
                f"sensitivity {asked_sens} ignored: {reason}. "
                f"Only {privileged_listing('or', include_server=False)} can lower it with set_sensitivity."
            )
        if manual_kept:
            warnings.append(
                f"sensitivity kept at {sens}: it was set by hand ({sens_source}); "
                "pass sensitivity to raise it"
            )
        if sens != "normal":
            warnings.append(
                f"stored as sensitivity {sens}: only {privileged_listing(None)} and the "
                "writing bot can read it."
            )

        memory_id = str(uuid.uuid4())
        row_values: dict[str, Any] = {
            "id": memory_id,
            "content": content,
            "kind": decision.stored_kind,
            "source_bot": bot,
            "source_bot_raw": source_bot,
            "subject": subject,
            "tags": json.dumps(tag_list),
            "content_hash": ch,
            "created_at": ts,
            "provenance": decision.provenance,
            "source_ref": ref,
            "note": decision.note,
            "requested_kind": decision.requested_kind,
            "sensitivity": sens,
            "sensitivity_source": sens_source,
            # The token client that wrote the row (R3-b). Never shown to bots, only in history
            # for an owner-level viewer.
            "written_by": written_by or client_id,
            "scope": where.scope,
            "scope_key": where.key,
            "expires_at": where.expires_at,
        }
        row_values.update(
            self._write_extras(content, subject, tag_list, bot, event_basis, event_date)
        )
        if (
            replaces is not None
            and not event_date
            and replaces["event_date"]
            and replaces["event_date_source"] not in (None, "text")
        ):
            # An explicit date, a date from the first write's time or a year inferred from
            # it stays with the memory. A date read from the text comes out the same anyway.
            row_values["event_date"] = replaces["event_date"]
            row_values["event_date_source"] = replaces["event_date_source"]
        names = ", ".join(row_values)
        marks = ", ".join("?" for _ in row_values)
        self._conn.execute(
            f"INSERT INTO memories ({names}) VALUES ({marks})", tuple(row_values.values())
        )
        # Never embed here: this runs inside BEGIN IMMEDIATE. A row stored without a vector
        # (embeddings were off when the caller looked) is filled in by backfill_embeddings.
        if vector is not None:
            self._store_vector(memory_id, vector)
        link_memory(self._conn, memory_id, explicit, entity_link_source)
        auto = EntityMatcher(self._conn).match(memory_haystack(content, subject, tag_list))
        link_memory(self._conn, memory_id, auto, "auto")
        if supersedes_id:
            self._mark_superseded(supersedes_id, memory_id, bot, client_id)
        if inherit_entities_from:
            link_memory(
                self._conn, memory_id, entities_of(self._conn, inherit_entities_from), "inherited"
            )
        if replaces is not None:
            link_memory(self._conn, memory_id, entities_of(self._conn, replaces["id"]), "inherited")
            if replaces["id"] != supersedes_id:
                self._mark_superseded(replaces["id"], memory_id, bot, client_id)
            warnings.append(
                f"supersedes {replaces['id']} ({'note' if replaces['note'] else replaces['kind']}, "
                f"{replaces['provenance']}), which has the same text"
            )
        if near_duplicate is not None:
            dup_id, cosine = near_duplicate
            warnings.append(
                f"near-duplicate of {dup_id} (cosine {cosine:.3f}): this text rewords an existing "
                "memory. If it replaces that one, call supersede instead of remember."
            )
        if replaces is None and not supersedes_id and where.scope == "project" and where.key:
            lowered_tags = {t.strip().lower() for t in tag_list}
            subj_norm = "" if _blank(subject) else subject.strip().lower()
            subj_filter = ""
            subj_params: tuple[Any, ...] = ()
            if subj_norm and subj_norm != where.key:
                subj_filter = " AND (COALESCE(TRIM(m.subject), '') = '' OR LOWER(TRIM(m.subject)) IN (?, ?))"
                subj_params = (subj_norm, where.key)
            for stag in _SINGLETON_PROJECT_TAGS:
                if stag not in lowered_tags:
                    continue
                if stag == "goal" and sens == "normal" and where.expires_at is None:
                    prior = self._conn.execute(
                        f"""
                        SELECT m.id, m.kind, m.note, m.provenance FROM memories m
                        WHERE m.id != ? AND m.forgotten_at IS NULL AND m.superseded_by IS NULL
                          AND m.hidden_by IS NULL AND m.scope = 'project' AND m.scope_key = ?
                          AND m.sensitivity = 'normal' AND m.expires_at IS NULL{subj_filter}
                          AND EXISTS (SELECT 1 FROM json_each(m.tags) je
                                      WHERE LOWER(CAST(je.value AS TEXT)) = 'goal')
                        ORDER BY m.created_at DESC, m.rowid DESC
                        LIMIT 1
                        """,
                        (memory_id, where.key, *subj_params),
                    ).fetchone()
                    if prior is not None:
                        from recallkeeper_mcp.client_policy import may_replace_owner_rules
                        from recallkeeper_mcp.receipts import write_receipt

                        prior_governed = prior["provenance"] == "owner_words" or (
                            not prior["note"] and prior["kind"] in ("rule", "decision", "preference")
                        )
                        can_replace_governed = (not prior_governed) or (
                            decision.provenance == "owner_words" and may_replace_owner_rules(client_id)
                        )
                        blocked = (
                            self._conn.execute(
                                "SELECT 1 FROM summary_state WHERE scope = ? AND disabled = 1",
                                (f"goal_keep:{prior['id']}",),
                            ).fetchone()
                            is not None
                        )
                        if can_replace_governed and not blocked:
                            self._mark_superseded(prior["id"], memory_id, bot, client_id)
                            write_receipt(
                                self,
                                "goal_superseded",
                                f"A newer project goal in {where.key} replaced the previous active goal. "
                                "The older goal is kept in history.",
                                memory_ids=[prior["id"], memory_id],
                                ref={"old_id": prior["id"], "new_id": memory_id, "project": where.key},
                                now=ts,
                            )
                            warnings.append(
                                f"superseded prior active goal {prior['id']} in project {where.key!r} "
                                "(undoable via receipts)"
                            )
                        else:
                            warnings.append(
                                f"project {where.key!r} already has an active goal ({prior['id']}); "
                                "call supersede if this replaces it"
                            )
                    continue
                prior = self._conn.execute(
                    f"""
                    SELECT m.id FROM memories m
                    WHERE m.id != ? AND m.forgotten_at IS NULL AND m.superseded_by IS NULL
                      AND m.hidden_by IS NULL AND m.scope = 'project' AND m.scope_key = ?
                    {visible_sql}{subj_filter}
                      AND EXISTS (SELECT 1 FROM json_each(m.tags) je
                                  WHERE LOWER(CAST(je.value AS TEXT)) = ?)
                    ORDER BY m.created_at DESC, m.rowid DESC
                    LIMIT 1
                    """,
                    (memory_id, where.key, *visible_params, *subj_params, stag),
                ).fetchone()
                if prior is not None:
                    warnings.append(
                        f"project {where.key!r} already has an active {stag} ({prior['id']}); "
                        "call supersede if this replaces it"
                    )
        return {
            **self._write_scope_out(row_values),
            "id": memory_id,
            "duplicate": False,
            "kind": decision.effective_kind,
            "provenance": decision.provenance,
            "downgraded_from": decision.requested_kind if decision.downgraded else None,
            "warnings": warnings,
            "entities": entities_of(self._conn, memory_id),
            "sensitivity": sens,
            "event_date": row_values["event_date"],
            "event_date_source": row_values["event_date_source"],
        }

    def _refuse_rejected(
        self,
        content: str,
        ch: str,
        subject: str | None,
        owner_words: bool,
        *,
        bot: str | None,
        client_id: str,
        entities: list[str] | None = None,
        tags: list[str] | None = None,
    ) -> None:
        """Refuse a write that repeats a value the owner said is wrong (rejections.py). Only
        rejections of rows the writer (`bot` through `client_id`) may see count."""
        from recallkeeper_mcp.rejections import REJECTED_SENTENCE, matching_rejection

        if matching_rejection(
            self, ch, content, subject, owner_words=owner_words, bot=bot, client_id=client_id,
            entities=entities, tags=tags,
        ) is not None:
            raise RejectedValueError(REJECTED_SENTENCE)

    @staticmethod
    def _added_metadata(
        row: sqlite3.Row, subject: str | None, tags: list[str], ref: str | None
    ) -> tuple[str | None, list[str]]:
        """(subject, tags plus source_ref) that a write adds to what `row` already has."""
        old_tags = json.loads(row["tags"]) if row["tags"] else []
        added_subject = subject if subject and subject != row["subject"] else None
        hay = [t for t in tags if t not in old_tags]
        if ref and ref != row["source_ref"]:
            hay.append(ref)
        return added_subject, hay

    def _update_duplicate_in_tx(
        self,
        existing: sqlite3.Row,
        *,
        bot: str,
        subject: str | None,
        tag_list: list[str],
        ref: str | None,
        explicit: list[str],
        asked_sens: str | None,
        event_date: str | None,
        may_fill: bool,
        supersedes_id: str | None,
        inherit_entities_from: str | None,
        client_id: str,
    ) -> dict[str, Any]:
        """Merge a write into a visible row with the same text and report the stored row.

        Called only when the request does not outrank the existing row, which keeps its kind
        and provenance. Its class can only go up: from an explicit request, or from the
        classifier on the merged text and metadata (on the added metadata alone when the
        class was set by hand). Tags are added. An empty subject or source_ref is filled and
        an explicit event_date is set only when the write has at least the row's authority
        (`may_fill`). A token other than fleet changes nothing on a row written by a bot it
        may not write as.
        """
        mid = existing["id"]
        stored_kind = "note" if existing["note"] else existing["kind"]
        stored_sens = existing["sensitivity"]
        stored_event = (existing["event_date"], existing["event_date_source"])
        changed: list[str] = []
        warnings: list[str] = []
        frozen = False
        if client_id != "fleet":
            from recallkeeper_mcp.client_policy import get_policy

            frozen = existing["source_bot"] not in get_policy(client_id).allowed_bots
        if frozen:
            owner = existing["source_bot"]
            warnings.append(
                f"not modified: the stored row was written by {owner}, "
                f"and this token may not write as {owner}"
            )
        else:
            updates: dict[str, Any] = {}
            not_applied: list[str] = []
            stored_subject = existing["subject"]
            new_subject = None if _blank(subject) else subject.strip()
            if new_subject and _blank(stored_subject):
                if may_fill:
                    updates["subject"] = stored_subject = new_subject
                    changed.append("subject")
                else:
                    not_applied.append("subject")
            elif new_subject and new_subject.lower() != stored_subject.strip().lower():
                warnings.append(
                    f"subject {new_subject!r} not applied: the stored row keeps subject "
                    f"{stored_subject!r}"
                )
            stored_ref = existing["source_ref"]
            if ref and not stored_ref:
                if may_fill:
                    updates["source_ref"] = stored_ref = ref
                    changed.append("source_ref")
                else:
                    not_applied.append("source_ref")
            stored_tags = json.loads(existing["tags"]) if existing["tags"] else []
            added_tags = [t for t in dict.fromkeys(tag_list) if t not in stored_tags]
            if added_tags:
                stored_tags = [*stored_tags, *added_tags]
                updates["tags"] = json.dumps(stored_tags)
                changed.append("tags " + " ".join(f"+{t}" for t in added_tags))
            if event_date:
                if existing["event_date_source"] == "explicit":
                    if existing["event_date"] != event_date:
                        warnings.append(
                            f"event_date {event_date} not applied: the stored row has explicit "
                            f"event_date {existing['event_date']}"
                        )
                elif not may_fill:
                    not_applied.append("event_date")
                else:
                    updates["event_date"] = event_date
                    updates["event_date_source"] = "explicit"
                    stored_event = (event_date, "explicit")
                    changed.append("event_date")
            # The class: the merged text and metadata are classified together. A class set by
            # hand overrides the classifier's verdict on what the row already held, so only
            # the metadata this write adds is classified then.
            merged_hay = [*stored_tags, stored_ref] if stored_ref else stored_tags
            full_sens = classify(existing["content"], stored_subject, merged_hay)
            manual = _is_manual(existing["sensitivity_source"])
            if manual:
                added_hay = [*added_tags, updates["source_ref"]] if "source_ref" in updates else added_tags
                auto_sens = classify("", updates.get("subject"), added_hay)
            else:
                auto_sens = full_sens
            new_sens, new_source = _highest(
                (stored_sens, existing["sensitivity_source"]),
                (auto_sens, "auto"),
                (asked_sens, "explicit"),
            )
            if rank(new_sens) > rank(stored_sens):
                updates["sensitivity"] = new_sens
                updates["sensitivity_source"] = new_source
                changed.insert(0, f"sensitivity {stored_sens} to {new_sens}")
                stored_sens = new_sens
            if manual and rank(full_sens) > rank(stored_sens):
                warnings.append(
                    f"sensitivity kept at {stored_sens}: it was set by hand "
                    f"({existing['sensitivity_source']}); pass sensitivity to raise it"
                )
            if asked_sens and rank(asked_sens) < rank(stored_sens):
                warnings.append(
                    f"sensitivity {asked_sens} ignored: the stored row is {stored_sens}. "
                    f"Only {privileged_listing('or', include_server=False)} can lower it with set_sensitivity."
                )
            if updates:
                sets = ", ".join(f"{name} = ?" for name in updates)
                self._conn.execute(
                    f"UPDATE memories SET {sets} WHERE id = ?", (*updates.values(), mid)
                )
            before = set(entities_of(self._conn, mid))
            link_memory(self._conn, mid, explicit, "manual")
            if inherit_entities_from and inherit_entities_from != mid:
                link_memory(
                    self._conn, mid, entities_of(self._conn, inherit_entities_from), "inherited"
                )
            if "subject" in updates or "tags" in updates:
                hay = memory_haystack(existing["content"], stored_subject, stored_tags)
                link_memory(self._conn, mid, EntityMatcher(self._conn).match(hay), "auto")
            new_links = [e for e in entities_of(self._conn, mid) if e not in before]
            if new_links:
                changed.append("entities " + " ".join(f"+{e}" for e in new_links))
            if not_applied:
                warnings.append(
                    f"{', '.join(not_applied)} not applied: the stored row ({stored_kind}, "
                    f"{existing['provenance']}) outranks this write"
                )
        if supersedes_id and supersedes_id != mid:
            self._mark_superseded(supersedes_id, mid, bot, client_id)
            changed.append(f"supersedes {supersedes_id}")
        warnings.insert(
            0,
            f"already stored as {mid} ({stored_kind}, {existing['provenance']}); "
            f"changed: {', '.join(changed) if changed else 'nothing'}",
        )
        return {
            "id": mid,
            "duplicate": True,
            "kind": stored_kind,
            "provenance": existing["provenance"],
            "downgraded_from": existing["requested_kind"] if existing["note"] else None,
            "warnings": warnings,
            "entities": entities_of(self._conn, mid),
            "sensitivity": stored_sens,
            "event_date": stored_event[0],
            "event_date_source": stored_event[1],
            **self._write_scope_out(existing),
        }

    def _mark_superseded(self, old_id: str, new_id: str, acting_bot: str, client_id: str) -> None:
        """A row the acting bot may not see fails exactly like a missing row."""
        row = self._conn.execute("SELECT * FROM memories WHERE id = ?", (old_id,)).fetchone()
        if not row or row["forgotten_at"] or not self._can_view(row, acting_bot, client_id):
            raise ValueError(f"Memory not found: {old_id}")
        if row["superseded_by"]:
            raise ValueError(f"Memory already superseded: {old_id}")
        self._conn.execute(
            "UPDATE memories SET superseded_by = ? WHERE id = ? AND superseded_by IS NULL",
            (new_id, old_id),
        )
        updated = self._conn.execute(
            "SELECT superseded_by FROM memories WHERE id = ?", (old_id,)
        ).fetchone()
        if updated is None or updated[0] != new_id:
            raise ValueError(f"Failed to supersede memory: {old_id}")
        self._unfold_if_summary(row, "retired")

    def _unfold_if_summary(self, row: sqlite3.Row, reason: str) -> None:
        """A summary note that is forgotten, replaced or made private gives its originals back
        at once (summaries.unfold, with a receipt). Inside the write transaction. The nightly
        rebuild re-points the originals before it replaces the old summary, so this finds
        nothing to do there."""
        from recallkeeper_mcp.summaries import is_summary, unfold

        if is_summary(dict(row)):
            unfold(self, row["id"], reason=reason, now=utc_now_iso())

    def supersede(self, *args: Any, **kwargs: Any) -> str:
        return self.supersede_detailed(*args, **kwargs)["id"]

    @_locked
    def supersede_detailed(
        self,
        old_id: str,
        new_content: str,
        source_bot: str,
        kind: str | None = None,
        tags: list[str] | None = None,
        subject: str | None = None,
        provenance: str | None = None,
        source_ref: str | None = None,
        client_id: str = "fleet",
    ) -> dict[str, Any]:
        old = self._conn.execute("SELECT * FROM memories WHERE id = ?", (old_id,)).fetchone()
        require_bot(source_bot)  # validates the id; the slug is not needed here
        if not old or old["forgotten_at"] or not self._can_view(old, source_bot, client_id):
            raise ValueError(f"Memory not found: {old_id}")
        old_kind = "note" if old["note"] else old["kind"]
        use_kind = kind or old_kind
        use_subject = subject if subject is not None else old["subject"]
        use_tags = tags if tags is not None else json.loads(old["tags"])
        check_no_secrets(new_content, use_subject, " ".join(parse_tags(use_tags)))
        check_no_secrets(source_ref, cards=False)
        vector = self._embed_foreground(new_content)  # before BEGIN IMMEDIATE
        with self._write_transaction():
            out = self._remember_detailed_in_tx(
                new_content,
                use_kind,
                source_bot,
                tags=use_tags,
                subject=use_subject,
                provenance=provenance,
                source_ref=source_ref,
                sensitivity=old["sensitivity"],
                supersedes_id=old_id,
                client_id=client_id,
                skip_secret_check=True,
                # Linked inside the write, so a merge reports the inherited links it adds.
                inherit_entities_from=old_id,
                vector=vector,
                # The new version stays where the old one was (and expires when it would have).
                write_scope=WriteScope.from_row(old),
            )
        return self._after_owner_write(out, source_bot, client_id)

    @_locked
    def forget(
        self,
        memory_id: str,
        reason: str,
        source_bot: str,
        client_id: str = "fleet",
        *,
        rejected: bool = False,
    ) -> dict[str, bool]:
        """Retire a memory with a reason (kept in forget_reason). With `rejected`, the owner said
        the value is wrong: an owner-level token (client_policy.owner_level) also writes a
        rejected_values tombstone, so the value cannot be stored again (see rejections.py). Any
        other token still forgets, and `rejected` comes back False (a downgrade, not an error).
        Returns {"rejected": bool}."""
        from recallkeeper_mcp.client_policy import owner_level

        check_no_secrets(reason)
        bot = require_bot(source_bot)
        may_reject = rejected and owner_level(client_id)
        with self._write_transaction():
            row = self._conn.execute(
                "SELECT id, sensitivity, source_bot, content, subject, content_hash, forgotten_at, tags "
                "FROM memories WHERE id = ?",
                (memory_id,),
            ).fetchone()
            if not row or not self._can_view(row, source_bot, client_id):
                raise ValueError(f"Memory not found: {memory_id}")
            now = utc_now_iso()
            if may_reject:
                from recallkeeper_mcp.rejections import reject

                reject(self, row, reason=reason, by=bot, client_id=client_id, now=now)
            self._conn.execute(
                """
                UPDATE memories
                SET forgotten_at = ?, forget_reason = ?, forget_source_bot = ?, forget_source_bot_raw = ?,
                    forget_written_by = ?
                WHERE id = ?
                """,
                (now, reason, bot, source_bot, client_id, memory_id),
            )
            self._unfold_if_summary(row, "retired")
        return {"rejected": may_reject}

    def hard_purge(self, memory_id: str) -> bool:
        """Delete a memory for good. See hard_purge_detailed for what else is cleaned up."""
        return bool(self.hard_purge_detailed(memory_id)["purged"])

    @_locked
    def hard_purge_detailed(self, memory_id: str) -> dict[str, Any]:
        """Delete a memory for good and tidy everything that pointed at it.

        Rows that this memory superseded are re-pointed to its successor. When it had no
        successor (it was the chain head), they become current again and their ids are
        returned in "revived". Review flags that name it are deleted (a flag summary quotes
        memory text). Its ingest_log rows stay with memory_id NULL, so a re-sent item still
        answers already_ingested and does not bring the content back. The cleanup also runs
        when the row is already gone. The delete runs with secure_delete on, then the FTS
        index is optimized, the file is vacuumed and the WAL is checkpointed, so the text does not stay in free pages.
        """
        from recallkeeper_mcp.audit import flag_memory_ids

        with self._write_lock:
            prior_secure = self._conn.execute("PRAGMA secure_delete").fetchone()[0]
            self._conn.execute("PRAGMA secure_delete = ON")
            try:
                with self._write_transaction():
                    row = self._conn.execute(
                        "SELECT superseded_by FROM memories WHERE id = ?", (memory_id,)
                    ).fetchone()
                    successor = row["superseded_by"] if row else None
                    if successor == memory_id:
                        successor = None
                    preds = [
                        r["id"]
                        for r in self._conn.execute(
                            "SELECT id FROM memories WHERE superseded_by = ? AND id != ?",
                            (memory_id, memory_id),
                        ).fetchall()
                    ]
                    if preds:
                        self._conn.execute(
                            "UPDATE memories SET superseded_by = ? WHERE superseded_by = ? AND id != ?",
                            (successor, memory_id, memory_id),
                        )
                    # A self-reference would block the delete.
                    self._conn.execute(
                        "UPDATE memories SET superseded_by = NULL WHERE id = ? AND superseded_by = id",
                        (memory_id,),
                    )
                    for flag in self._conn.execute(
                        "SELECT id, memory_ids, detail FROM pending_review"
                    ).fetchall():
                        named = flag_memory_ids(
                            json.loads(flag["memory_ids"]), json.loads(flag["detail"])
                        )
                        if memory_id in named:
                            self._conn.execute(
                                "DELETE FROM pending_review WHERE id = ?", (flag["id"],)
                            )
                    self._conn.execute(
                        "UPDATE ingest_log SET memory_id = NULL WHERE memory_id = ?", (memory_id,)
                    )
                    # A purged summary: the notes it folded come back (R3-b).
                    self._conn.execute(
                        "UPDATE memories SET hidden_by = NULL WHERE hidden_by = ?", (memory_id,)
                    )
                    self._conn.execute("DELETE FROM memory_use WHERE memory_id = ?", (memory_id,))
                    # The vector goes with the row (also by ON DELETE CASCADE); the index drops
                    # it after the COMMIT.
                    self._conn.execute(
                        "DELETE FROM memory_embeddings WHERE memory_id = ?", (memory_id,)
                    )
                    self._vec_queue.append(("remove", memory_id))
                    cur = self._conn.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
                    purged = cur.rowcount > 0
                if purged:
                    try:
                        with self._write_transaction():
                            self._conn.execute(
                                "INSERT INTO memories_fts(memories_fts) VALUES('optimize')"
                            )
                    except sqlite3.Error:
                        log.exception("FTS optimize after purge failed")
            finally:
                self._conn.execute(f"PRAGMA secure_delete = {int(prior_secure)}")
        if purged:
            # secure_delete only clears what is freed from now on. Older copies of the text can
            # sit in free space left by earlier updates, so rebuild the file (best effort).
            try:
                with self._write_lock:
                    self._conn.execute("VACUUM")
            except sqlite3.Error:
                log.exception("VACUUM after purge failed")
            self.checkpoint("TRUNCATE")
        return {
            "purged": purged,
            "revived": preds if (purged and successor is None) else [],
            "relinked": preds if (purged and successor is not None) else [],
        }

    def _visible_clause(self, viewer: str | None, client_id: str) -> tuple[str, list[Any]]:
        """SQL fragment (leading AND, table alias m) hiding rows the viewer may not see.

        The rule itself lives in visibility.scope_for (and scopes.ScopeRule for the memory's
        scope); this only renders it.
        """
        return self._render(scope_for(viewer, client_id))

    def _visible_clause_fleet(self, viewer: str | None) -> tuple[str, list[Any]]:
        """SQL fragment for the fleet token (kept for callers that hold no client id)."""
        return self._render(scope_for(viewer, FLEET_CLIENT_ID))

    def _render(self, scope: VisibilityScope, alias: str = "m") -> tuple[str, list[Any]]:
        """The sensitivity rule, then the scope gate (access plus narrowing). The gate is left
        out while no row is scoped or expires, so an install that uses no scopes runs the same
        SQL as before they existed."""
        sql, params = scope.sql_fragment(alias)
        if scope.rule is None or not self._has_scoped_rows():
            return sql, params
        gate, gate_params = scope.rule.sql_fragment(alias, visibility_now())
        return sql + gate, [*params, *gate_params]

    def _can_view(self, row: sqlite3.Row, viewer: str | None, client_id: str) -> bool:
        """Whether the viewer may see this memory row (same rule as _visible_clause, without
        the narrowing to the call's project and session: see scopes.py)."""
        scope = scope_for(viewer, client_id)
        if not scope.allows(row["sensitivity"], row["source_bot"]):
            return False
        if scope.rule is None:
            return True
        full = self._with_scope_columns(row)
        return full is not None and scope.rule.allows(full, visibility_now())

    def _with_scope_columns(self, row: Any) -> Any:
        """The row with its scope columns, read from the table when the caller selected fewer
        (None when the row is gone)."""
        if "scope" in row.keys() and "expires_at" in row.keys():
            return row
        extra = self._conn.execute(
            "SELECT scope, scope_key, expires_at FROM memories WHERE id = ?", (row["id"],)
        ).fetchone()
        if extra is None:
            return None
        return {**dict(row), **{k: extra[k] for k in ("scope", "scope_key", "expires_at")}}

    def _has_scoped_rows(self) -> bool:
        """Whether any row is private, project, session or expires. Cached until the data may
        have changed (another connection's commit or a write unit on this one)."""
        if self._tx_depth == 0:
            version = int(self._conn.execute("PRAGMA data_version").fetchone()[0])
            key = (version, self._write_gen)
            if key == self._scoped_key:
                return self._scoped_value
        row = self._conn.execute(
            "SELECT EXISTS(SELECT 1 FROM memories WHERE scope IN ('private', 'project', 'session'))"
            " OR EXISTS(SELECT 1 FROM memories WHERE expires_at IS NOT NULL)"
        ).fetchone()
        value = bool(row[0])
        if self._tx_depth == 0:
            self._scoped_key, self._scoped_value = key, value
        return value

    @contextmanager
    def _narrowed_to(self, where: WriteScope | None) -> Iterator[None]:
        """Read in the project or session a write goes to, so its duplicate checks see the
        rows of that scope even when the caller set no call scope."""
        if where is None or where.scope not in ("project", "session"):
            yield
            return
        now = current_call_scope()
        project = where.key if where.scope == "project" else now.project
        session = where.key if where.scope == "session" else now.session
        with call_scope(project, session):
            yield

    def _same_scope_sql(self, where: WriteScope, bot: str) -> tuple[str, list[Any]]:
        """Duplicate rows must share the write's scope (and its author, for private and
        session rows, which are one agent's own)."""
        sql = " AND m.scope = ? AND m.scope_key IS ?"
        params: list[Any] = [where.scope, where.key]
        if where.scope in ("private", "session"):
            slugs = author_match_slugs(bot)
            sql += f" AND m.source_bot IN ({','.join('?' * len(slugs))})"
            params.extend(slugs)
        return sql, params

    def _check_write_scope(self, where: WriteScope, client_id: str) -> None:
        """A project write needs a token allowed that project (the tool checks this first)."""
        if where.scope != "project":
            return
        from recallkeeper_mcp.visibility import _projects_of

        allowed = _projects_of(client_id)
        if allowed is not None and where.key not in allowed:
            raise ScopeError(f"This token may not write to project {where.key!r}.")

    @_locked
    def count_expired_due(self, now: str | None = None) -> int:
        """Count memories whose expiry has passed without modifying the database."""
        stamp = now or utc_now_iso()
        row = self._conn.execute(
            "SELECT COUNT(*) FROM memories "
            "WHERE forgotten_at IS NULL AND expires_at IS NOT NULL AND expires_at <= ?",
            (stamp,),
        ).fetchone()
        return int(row[0] or 0) if row is not None else 0

    def expire_due(self, now: str | None = None) -> int:
        """Forget every memory whose expiry has passed (reason "expired"). Reads already hide
        them; this retires them for good, so they stop counting anywhere. Returns how many."""
        stamp = now or utc_now_iso()
        with self._write_transaction():
            cur = self._conn.execute(
                "UPDATE memories SET forgotten_at = ?, forget_reason = 'expired', "
                "forget_source_bot = 'system' "
                "WHERE forgotten_at IS NULL AND expires_at IS NOT NULL AND expires_at <= ?",
                (stamp, stamp),
            )
            return int(cur.rowcount or 0)

    @_locked
    def set_sensitivity(
        self,
        memory_id: str,
        sensitivity: str,
        as_bot: str | None,
        reason: str = "",
        client_id: str = "fleet",
    ) -> dict[str, Any]:
        """Correct a memory's sensitivity. Only a privileged viewer may.

        A row the caller may not see fails exactly like a missing row. A client other than
        fleet may only move a row between classes its policy can read (normal plus
        sensitivity_read), so it cannot declassify what it is not cleared for.
        """
        viewer = resolve_viewer(as_bot)
        if viewer.bot not in PRIVILEGED_VIEWERS:
            raise ValueError(
                f"set_sensitivity is limited to {privileged_listing()}. "
                "Pass as_bot with one of those ids."
            )
        new = parse_sensitivity(sensitivity)
        with self._write_transaction():
            row = self._conn.execute(
                "SELECT id, sensitivity, source_bot, hidden_by, tags FROM memories "
                "WHERE id = ? AND forgotten_at IS NULL",
                (memory_id,),
            ).fetchone()
            if not row or not self._can_view(row, viewer.bot, client_id):
                raise ValueError(f"Memory not found: {memory_id}")
            if client_id != "fleet":
                from recallkeeper_mcp.client_policy import get_policy

                allowed = {"normal", *get_policy(client_id).sensitivity_read}
                if row["sensitivity"] not in allowed or new not in allowed:
                    raise ValueError(
                        f"Token client {client_id!r} may only change sensitivity between classes "
                        f"it can read ({', '.join(sorted(allowed))})."
                    )
            self._conn.execute(
                "UPDATE memories SET sensitivity = ?, sensitivity_source = ? WHERE id = ?",
                (new, f"manual:{viewer.bot}", memory_id),
            )
            if new != "normal":
                # A summary must never keep showing the text of a row that is private now
                # (R3-d1): take apart the summary that folded it, or the summary itself.
                from recallkeeper_mcp.summaries import unfold

                if row["hidden_by"]:
                    unfold(self, row["hidden_by"], reason="private", now=utc_now_iso())
                self._unfold_if_summary(row, "private")
        return {"id": memory_id, "sensitivity": new, "previous": row["sensitivity"], "by": viewer.bot}

    @_locked
    def timeline(
        self,
        subject: str | None = None,
        from_date: str | None = None,
        to_date: str | None = None,
        viewer: str | None = None,
        limit: int = 100,
        include_superseded: bool = False,
        client_id: str = "fleet",
    ) -> dict[str, Any]:
        from recallkeeper_mcp.timeline import build_timeline

        return build_timeline(
            self, subject, from_date, to_date, viewer, limit, include_superseded, client_id
        )

    @_locked
    def ingest(
        self,
        items: list[dict[str, Any]],
        default_bot: str | None = None,
        dry_run: bool = False,
        client_id: str = "fleet",
    ) -> dict[str, Any]:
        from recallkeeper_mcp.ingest import ingest_items

        return ingest_items(
            self, items, default_bot=default_bot, dry_run=dry_run, client_id=client_id
        )

    @_locked
    def run_audit(
        self, trigger: str = "manual", viewer: str | None = None, client_id: str = "fleet"
    ) -> dict[str, Any]:
        from recallkeeper_mcp.audit import run_audit

        return run_audit(self, trigger=trigger, viewer=viewer, client_id=client_id)

    @_locked
    def review_queue(self, **kwargs: Any) -> dict[str, Any]:
        from recallkeeper_mcp.audit import review_queue

        return review_queue(self, **kwargs)

    @_locked
    def resolve_review(
        self,
        review_id: int,
        resolution: str,
        note: str,
        resolved_by: str,
        client_id: str = "fleet",
    ) -> dict[str, Any]:
        from recallkeeper_mcp.audit import resolve_review

        check_no_secrets(note)
        with self._write_transaction():
            return resolve_review(self, review_id, resolution, note, resolved_by, client_id)

    FEEDBACK_NOTE_CHARS = 300

    @_locked
    def feedback(
        self,
        rating: str,
        about: str,
        confidence: str | None = None,
        memory_id: str | None = None,
        note: str | None = None,
        viewer: str | None = None,
        client_id: str = "fleet",
        *,
        now: str | None = None,
    ) -> dict[str, Any]:
        """Record whether an answer worked (R3-b item 5). rating is right, wrong or unclear;
        about is ask, recall, brief or other; confidence is the level the answer had. The memory
        id is kept only when the caller may see that memory (otherwise it is left out, with no
        error, so the call never tells whether a hidden id exists). The note is at most
        FEEDBACK_NOTE_CHARS characters and passes the secrets guard. Nothing about other
        callers' feedback is returned."""
        from recallkeeper_mcp.ask import CONFIDENCE_LEVELS, UNAVAILABLE

        rating = (rating or "").strip().lower()
        about = (about or "").strip().lower()
        if rating not in ("right", "wrong", "unclear"):
            raise ValueError("rating must be right, wrong or unclear")
        if about not in ("ask", "recall", "brief", "other"):
            raise ValueError("about must be ask, recall, brief or other")
        if confidence is not None and confidence.strip():
            confidence = confidence.strip().lower()
            if confidence not in (*CONFIDENCE_LEVELS, UNAVAILABLE):
                raise ValueError(
                    "confidence must be one of: " + ", ".join((*CONFIDENCE_LEVELS, UNAVAILABLE))
                )
        else:
            confidence = None
        text = (note or "").strip() or None
        if text is not None:
            if len(text) > self.FEEDBACK_NOTE_CHARS:
                raise ValueError(f"note must be at most {self.FEEDBACK_NOTE_CHARS} characters")
            check_no_secrets(text)
        kept_id = None
        if memory_id:
            row = self._conn.execute(
                "SELECT id, sensitivity, source_bot FROM memories WHERE id = ?", (str(memory_id),)
            ).fetchone()
            if row is not None and self._can_view(row, viewer, client_id):
                kept_id = row["id"]
        with self._write_transaction(touches_memories=False):
            self._conn.execute(
                "INSERT INTO feedback (created_at, rating, about, confidence, memory_id, note, written_by) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (now or utc_now_iso(), rating, about, confidence, kept_id, text, client_id),
            )
        return {"ok": True}

    @_locked
    def receipts(
        self,
        limit: int = 20,
        kind: str | None = None,
        viewer: str | None = None,
        client_id: str = "fleet",
    ) -> dict[str, Any]:
        """Receipts of automatic changes the viewer may see (see receipts.py)."""
        from recallkeeper_mcp.receipts import list_receipts

        return list_receipts(self, limit=limit, kind=kind, viewer=viewer, client_id=client_id)

    @_locked
    def undo(
        self,
        receipt_id: str,
        client_id: str = "fleet",
        *,
        viewer: str | None = None,
        now: str | None = None,
    ) -> dict[str, Any]:
        """Reverse one automatic change, named by its key (ref.receipt_id), in one write
        transaction (owner-level tokens only, and only a receipt the viewer may list)."""
        from recallkeeper_mcp.receipts import undo

        with self._write_transaction():
            return undo(self, receipt_id, by=client_id, client_id=client_id, viewer=viewer, now=now)

    @_locked
    def review_cards(self, **kwargs: Any) -> dict[str, Any]:
        from recallkeeper_mcp.cards import review_cards

        return review_cards(self, **kwargs)

    @_locked
    def answer_card(
        self,
        card_id: str,
        choice: str,
        answered_by: str,
        new_text: str | None = None,
        note: str = "",
        provenance: str | None = "owner_words",
        client_id: str = "fleet",
    ) -> dict[str, Any]:
        """Apply one answer to a review card in one write transaction (see cards.answer_card)."""
        from recallkeeper_mcp.cards import answer_card

        check_no_secrets(note)
        vector = None
        if new_text is not None and new_text.strip():
            check_no_secrets(new_text)
            if choice == "replace":
                vector = self._embed_foreground(new_text.strip())  # before BEGIN IMMEDIATE
        with self._write_transaction():
            return answer_card(
                self, card_id, choice, answered_by, new_text=new_text, note=note,
                provenance=provenance, client_id=client_id, vector=vector,
            )

    def ask(
        self,
        question: str,
        entity: str | None = None,
        limit: int = 5,
        viewer: str | None = None,
        client_id: str = "fleet",
        *,
        today: date | None = None,
        tz: tzinfo | None = None,
        denied: frozenset[str] = frozenset(),
    ) -> dict[str, Any]:
        """One answer with a confidence level (see ask.py). recall is the only candidate
        source, with the caller's visibility. One clock: `today` defaults to the date in `tz`
        (the server's local time zone when None), and stored write times are read in the same
        zone. `denied` is the token's denied tools: ask refuses when recall is denied and
        leaves out the dispute when review_cards is denied."""
        from recallkeeper_mcp.ask import (
            ASK_MAX_LIMIT,
            CANDIDATE_FACTOR,
            DATE_POOL,
            build_ask,
        )
        from recallkeeper_mcp.cues import date_range, generic_rest

        if "recall" in denied:
            raise ValueError(f"Token client {client_id!r} may not call tool 'recall'.")
        question = "" if question is None else str(question)
        if not question.strip():
            raise ValueError("question must not be empty")
        limit = max(1, min(int(limit), ASK_MAX_LIMIT))
        if today is None:
            today = datetime.now(tz).date() if tz is not None else date.today()
        span = date_range(question, today)
        if span is not None:
            # The date filter runs after recall, so ask for a large pool, and leave the date
            # words out of the search.
            text, pool = span.without_phrase(question), DATE_POOL
        else:
            text, pool = question, limit * CANDIDATE_FACTOR
        try:
            if span is not None and (not re.search(r"\w", text) or generic_rest(text)):
                # Only a date phrase, or a date phrase with words that ask for nothing in
                # particular ("What's coming up next month?", cues.generic_rest): there is
                # nothing to search for, so read that range directly.
                candidates = self.rows_in_range(
                    span.start, span.end, entity=entity, viewer=viewer, client_id=client_id,
                    limit=DATE_POOL, tz=tz,
                )
            else:
                # recall embeds the text before it takes the store lock.
                candidates = self.recall(
                    text, limit=pool, entity=entity, viewer=viewer, client_id=client_id
                )
                if span is not None and entity is None:
                    candidates = self._with_entity_range(question, candidates, span, viewer, client_id, tz)
            from recallkeeper_mcp.ask import CONFIDENCE_LEVELS
            from recallkeeper_mcp.summaries import is_summary

            def _eval_candidates(cands: list[dict[str, Any]]) -> dict[str, Any]:
                # Summary hooks (R3-b). A summary holds the OLD values of a series. When a current
                # note that shares one of its entities (or its subject for subject-keyed project
                # summaries) is also a candidate, the summary is left out, so it can neither
                # outrank nor lower the confidence of the newest value. Otherwise it may answer,
                # but it never joins a series.
                plain_ents = {
                    e for c in cands if not is_summary(c) for e in (c.get("entities") or [])
                }
                plain_subjs = {
                    (c.get("subject") or "").strip().lower()
                    for c in cands
                    if not is_summary(c)
                } - {""}
                filtered = [
                    {**c, "entities": []} if is_summary(c) else c
                    for c in cands
                    if not (
                        is_summary(c)
                        and (
                            (set(c.get("entities") or []) & plain_ents)
                            or (
                                not (c.get("entities") or [])
                                and (c.get("subject") or "").strip().lower() in plain_subjs
                            )
                        )
                    )
                ]
                with self._write_lock:
                    built = build_ask(
                        self,
                        question,
                        filtered,
                        entity=entity,
                        viewer=viewer,
                        client_id=client_id,
                        span=span,
                        tz=tz,
                        with_dispute="review_cards" not in denied,
                        today=today,
                    )
                    return self._summary_answer(built, filtered)

            out = _eval_candidates(candidates)
            if (
                out["confidence"] in ("don't know", "not sure")
                and not out.get("disputed")
                and bool(re.search(r"\w", text))
            ):
                merged = self._ask_pass2_candidates(
                    text,
                    candidates,
                    entity=entity,
                    limit=limit,
                    pool=pool,
                    span=span,
                    viewer=viewer,
                    client_id=client_id,
                )
                if len(merged) > len(candidates):
                    if span is not None and entity is None:
                        merged = self._with_entity_range(question, merged, span, viewer, client_id, tz)
                    out2 = _eval_candidates(merged)
                    if CONFIDENCE_LEVELS.index(out2["confidence"]) > CONFIDENCE_LEVELS.index(
                        out["confidence"]
                    ):
                        return out2
            return out
        except ValueError:
            raise  # a bad argument (for example an unknown as_bot) is the caller's error
        except Exception as exc:  # noqa: BLE001 - any read failure is "unavailable"
            return self._unavailable("ask", exc)

    def _ask_pass2_candidates(
        self,
        text: str,
        candidates: list[dict[str, Any]],
        *,
        entity: str | None,
        limit: int,
        pool: int,
        span: Any,
        viewer: str | None,
        client_id: str,
    ) -> list[dict[str, Any]]:
        """Deterministic second-pass candidate expansion (R3-e) when Pass 1 is unsure.

        Expands only through visible entities and Pass 1 subjects, then rescores every newly
        added row strictly against the original question text and embedding so expanded queries
        never inflate confidence.
        """
        from recallkeeper_mcp.ask import _content_words, common_entities
        from recallkeeper_mcp.cues import entity_cues
        from recallkeeper_mcp.entities import resolve_entity
        from recallkeeper_mcp.vector_index import normalized

        with self._write_lock:
            common = common_entities(self, viewer, client_id)
            cued: list[str] = []
            if entity is None:
                cued = [
                    e for e in entity_cues(text, EntityMatcher(self._conn))
                    if e not in common and self._can_view_entity(e, viewer, client_id)
                ][:2]
            else:
                erow = resolve_entity(self._conn, entity)
                if erow is not None and self._can_view_entity(erow["id"], viewer, client_id):
                    cued = [erow["id"]]
            entity_aliases: dict[str, list[str]] = {}
            text_low = text.lower()
            for eid in cued:
                erow = self._conn.execute(
                    "SELECT name, aliases FROM entities WHERE id = ?", (eid,)
                ).fetchone()
                if erow is None:
                    continue
                raw_aliases: list[str] = [str(erow["name"] or "")]
                try:
                    raw_aliases.extend(str(a) for a in json.loads(erow["aliases"] or "[]"))
                except ValueError:
                    pass
                tokens: list[str] = []
                for phrase in raw_aliases:
                    for tok in re.findall(r"[A-Za-z0-9]+", phrase):
                        low = tok.lower()
                        if len(low) >= 3 and low not in text_low and low not in tokens:
                            tokens.append(low)
                        if len(tokens) >= 4:
                            break
                    if len(tokens) >= 4:
                        break
                if tokens:
                    entity_aliases[eid] = tokens

        extra: list[dict[str, Any]] = []
        for eid in cued:
            if entity is None:
                extra.extend(
                    self.recall(text, limit=pool, entity=eid, viewer=viewer, client_id=client_id)
                )
            alias_tokens = entity_aliases.get(eid)
            if alias_tokens:
                extra.extend(
                    self.recall(
                        f"{text} {' '.join(alias_tokens)}",
                        limit=pool,
                        viewer=viewer,
                        client_id=client_id,
                    )
                )
        if span is None:
            subjs: list[str] = []
            for item in candidates[:3]:
                s = str(item.get("subject") or "").strip()
                if s and len(s) <= 80 and s.lower() not in {x.lower() for x in subjs}:
                    subjs.append(s)
                if len(subjs) >= 2:
                    break
            subj_limit = max(limit * 2, 10)
            for subj in subjs:
                extra.extend(
                    self.recall(text, limit=subj_limit, subject=subj, viewer=viewer, client_id=client_id)
                )
                extra.extend(
                    self.recall("", limit=subj_limit, subject=subj, viewer=viewer, client_id=client_id)
                )

        seen = {c["id"] for c in candidates}
        new_rows: list[dict[str, Any]] = []
        for row in extra:
            if row["id"] not in seen:
                seen.add(row["id"])
                new_rows.append(row)
        if not new_rows:
            return candidates

        qvec = normalized(self._embed_foreground(text)) if self.embeddings.enabled and text.strip() else None
        orig_words = set(_content_words(text))
        merged = list(candidates)
        with self._write_lock:
            vecs = self._note_vectors([r["id"] for r in new_rows]) if qvec is not None else {}
            for row in new_rows:
                vec = vecs.get(row["id"])
                true_cos = round(float(np.dot(vec, qvec)), 4) if (qvec is not None and vec is not None) else None
                row_words = set(_content_words(f"{row.get('content') or ''} {row.get('subject') or ''}"))
                has_orig_word = bool(orig_words & row_words)
                has_sem = true_cos is not None and true_cos >= self.recall_floor.soft
                matched_by = (
                    "both" if (has_orig_word and has_sem)
                    else "semantic" if has_sem
                    else "keyword" if has_orig_word
                    else "text"
                )
                merged.append({**row, "cosine": true_cos, "matched_by": matched_by})
        return merged

    def _note_vectors(self, memory_ids: Sequence[str]) -> dict[str, np.ndarray]:
        """R3-d2: the stored, L2-normalized vectors of the given memories, read from the vector
        index (no new embedding, no model call). ask passes only its candidates, which recall
        already limited to what the caller may see, so a hidden row is never read. Ids without
        a usable vector are left out. Caller holds the store lock."""
        index = self._vector_index()
        out: dict[str, np.ndarray] = {}
        for mid in dict.fromkeys(memory_ids):
            pos = index.position(mid)
            if pos is not None:
                out[mid] = index._mat[pos]
        return out

    def _summary_answer(self, out: dict[str, Any], candidates: list[dict[str, Any]]) -> dict[str, Any]:
        """When ask quotes a summary note (R3-b): from_summary true, originals (how many notes it
        folded), confidence at most "fairly sure", and why says the original notes are kept."""
        from recallkeeper_mcp.summaries import is_summary

        current = out.get("current") or {}
        top = next((c for c in candidates if c.get("id") == current.get("id")), None)
        if top is None or not is_summary(top):
            return out
        out["from_summary"] = True
        out["originals"] = int(
            self._conn.execute(
                "SELECT COUNT(*) FROM memories WHERE hidden_by = ?", (current["id"],)
            ).fetchone()[0]
        )
        if out.get("confidence") == "sure":
            out["confidence"] = "fairly sure"
        out["why"] = (
            f"{out.get('why') or ''} This answer is a summary of older notes; the original notes "
            "are kept and recall with include_hidden finds them."
        ).strip()
        return out

    @_locked
    def _with_entity_range(
        self,
        question: str,
        candidates: list[dict[str, Any]],
        span: Any,
        viewer: str | None,
        client_id: str,
        tz: tzinfo | None,
    ) -> list[dict[str, Any]]:
        """R3-c J: a question with a date phrase that names exactly one entity that is not
        common (ask.common_entities, counted over the caller's rows) also reads that entity's
        rows in the range (rows_in_range, same visibility). recall's items come first and win
        when a row is in both; the other rows follow, matched "recent" (no cosine), so ask is
        never more than "not sure" about them. A row recall dropped by its floor can then still
        be found by its day and its entity ("What did Amos say yesterday about the car?")."""
        from recallkeeper_mcp.ask import DATE_POOL, common_entities
        from recallkeeper_mcp.cues import entity_cues

        common = common_entities(self, viewer, client_id)
        cued = [e for e in entity_cues(question, EntityMatcher(self._conn)) if e not in common]
        if len(cued) != 1:
            return candidates
        extra = self.rows_in_range(
            span.start, span.end, entity=cued[0], viewer=viewer, client_id=client_id,
            limit=DATE_POOL, tz=tz,
        )
        seen = {c["id"] for c in candidates}
        return list(candidates) + [r for r in extra if r["id"] not in seen]

    @_locked
    def rows_in_range(
        self,
        start: date,
        end: date,
        entity: str | None = None,
        viewer: str | None = None,
        client_id: str = "fleet",
        limit: int = 100,
        tz: tzinfo | None = None,
    ) -> list[dict[str, Any]]:
        """Current memories the viewer may see whose day falls in [start, end], newest first, at
        most `limit`, as recall items (matched_by "recent"). The day is ask.row_day: a date from
        the text or the writer as written, else the local day of the write time. Same
        visibility (`_visible_clause`), state (`_active_filter`) and entity filter as recall.

        SQL narrows on event_date one day wider on each side (event_date of an undated memory
        is its UTC write day, at most a day away from its local day), and Python then applies
        the exact local day."""
        from datetime import timedelta

        from recallkeeper_mcp.ask import row_day

        visible_sql, visible_params = self._visible_clause(viewer, client_id)
        extra_sql, extra_params = self._apply_filters(None, None, None, entity)
        cursor = self._conn.execute(
            f"""
            SELECT m.* FROM memories m
            WHERE {self._active_filter(False)}{visible_sql}{extra_sql}
              AND m.event_date BETWEEN ? AND ?
            ORDER BY m.created_at DESC, m.id DESC
            """,
            (
                *visible_params,
                *extra_params,
                (start - timedelta(days=1)).isoformat(),
                (end + timedelta(days=1)).isoformat(),
            ),
        )
        out: list[dict[str, Any]] = []
        for r in cursor:  # read lazily: a wide range stops after `limit` rows
            day = row_day(dict(r), tz)
            if day is not None and start <= day <= end:
                out.append(self._recall_item(r, None, None, "recent"))
                if len(out) >= limit:
                    break
        return out

    def brief(
        self,
        viewer: str | None = None,
        client_id: str = "fleet",
        topic: str | None = None,
        *,
        now: datetime | None = None,
        tz: tzinfo | None = None,
        denied: frozenset[str] = frozenset(),
    ) -> dict[str, Any]:
        """A catch-up for the start of a chat (see ask.py). SQL only unless a topic is given;
        then recall adds the best hits for the topic. Parts whose tool is in `denied` are
        null (see ask.build_brief)."""
        from recallkeeper_mcp.ask import BRIEF_TOPIC_HITS, build_brief, unavailable_brief

        try:
            hits = None
            if topic is not None and topic.strip() and "recall" not in denied:
                hits = self.recall(topic, limit=BRIEF_TOPIC_HITS, viewer=viewer, client_id=client_id)
                # Use counts: brief returns these hits. Its rules never fold and its recent rows
                # are younger than any fold, so they are not counted.
                self.note_use([h["id"] for h in hits])
            with self._write_lock:
                return build_brief(
                    self,
                    viewer=viewer,
                    client_id=client_id,
                    topic=topic,
                    topic_hits=hits,
                    now=now or datetime.now(timezone.utc),
                    denied=denied,
                    tz=tz,
                )
        except ValueError:
            raise  # a bad argument (for example an unknown as_bot) is the caller's error
        except Exception as exc:  # noqa: BLE001 - any read failure is "unavailable"
            self._unavailable("brief", exc)
            return unavailable_brief(topic)

    def bubble(
        self,
        *,
        project: str,
        topic: str,
        budget: int = DEFAULT_BUDGET,
        viewer: str | None,
        client_id: str,
        denied: frozenset[str] = frozenset(),
        since: str | None = None,
    ) -> BubbleV1:
        """A managed, budgeted bundle of project memory for resuming work.

        The core is the caller's current owner rules and decisions for the
        project (project rows, incoming foreign project owner rules tagged
        applies-to-<project> when permitted, plus shared owner rules and
        decisions that apply everywhere), selected independently of recency.
        The details are normal project rows: rows tagged goal, blocker,
        failed-attempt, rejected-path or next-step first, permitted foreign
        project rows tagged applies-to-<project>, priority-tagged rows from
        permitted projects linked by an applies-to-<other> tag on this
        project, then the rows the topic ranks highest with the same keyword
        and semantic machinery as recall, with a LIKE fallback when neither
        matches. Only normal-sensitivity project rows and normal shared owner
        rules and decisions are ever candidates; private and session rows and
        shared notes are not, for any viewer. Eligibility (state, visibility,
        scope, expiry) is decided in SQL before any ranking or counting, so a
        row the caller may not use cannot change the order, the statistics or
        the coverage of the answer. The result is read-only and deterministic
        for a fixed database. Passing a prior 16-hex cursor in `since` returns
        an empty `mode="unchanged"` payload when nothing rendered (including
        unresolved conflict flags and follow_up) changed. A caller denied
        brief gets unavailable; one denied decisions gets no core and one
        denied recall gets no details. Items are never cut in half: what does
        not fit makes the status partial and the follow-up name a focused
        lookup.
        """
        validated = parse_project(project)
        if validated is None:
            raise ScopeError("bubble needs a project.")
        topic = "" if topic is None else str(topic)
        size = clamp_budget(budget)
        if "brief" in denied or {"recall", "decisions"} <= set(denied):
            return empty_bubble("unavailable")
        # Embedded before taking the store lock, as recall does.
        qvec = self._embed_foreground(topic) if topic.strip() and "recall" not in denied else None
        try:
            with self._write_lock:
                # One read snapshot for the whole compilation, so a row
                # changed by another connection mid-bubble is seen whole
                # or not at all. A caller already in a transaction gives
                # the snapshot; nothing here writes either way.
                snapshot = self._tx_depth == 0 and not self._conn.in_transaction
                if snapshot:
                    self._conn.execute("BEGIN")
                try:
                    with call_scope(validated, None):
                        return self._bubble_locked(
                            validated, topic.strip(), size, qvec, viewer, client_id, denied, since
                        )
                finally:
                    if snapshot:
                        self._conn.rollback()
        except ValueError:
            raise  # a bad argument or a project the token may not use
        except Exception as exc:  # noqa: BLE001 - any read failure is "unavailable"
            self._unavailable("bubble", exc)
            return empty_bubble("unavailable")

    def _bubble_locked(
        self,
        project: str,
        topic: str,
        budget: int,
        qvec: Any,
        viewer: str | None,
        client_id: str,
        denied: frozenset[str],
        since: str | None = None,
    ) -> BubbleV1:
        projects = _projects_of(client_id)
        if projects is not None and project not in projects:
            allowed = ", ".join(sorted(projects)) or "none"
            raise ValueError(
                f"Token client {client_id!r} may not use project {project!r}; "
                f"allowed projects: {allowed}."
            )
        can_read_any_project = projects is None
        other_allowed = None if projects is None else sorted(projects - {project})
        foreign_permitted = can_read_any_project or bool(other_allowed)
        visible_sql, visible_params = self._visible_clause(viewer, client_id)
        active = self._active_filter(False)
        # Bubble's expiry clock is exact, to the second: a row is never
        # delivered after its expires_at. The per-query statistics caches
        # are ephemeral inside the read snapshot, so this ever-changing
        # parameter cannot grow or poison them.
        now = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
        # The candidate gate, in SQL: fresh visibility and state (from the
        # two calls above), normal sensitivity, current expiry, and only a
        # project row of this project or a shared owner rule or decision.
        eligible_sql = (
            " AND m.sensitivity = 'normal'"
            " AND ((m.scope = 'shared' AND m.provenance = 'owner_words'"
            " AND m.kind IN ('rule', 'decision') AND COALESCE(m.note, 0) = 0)"
            " OR (m.scope = 'project' AND m.scope_key = ?))"
            " AND (m.expires_at IS NULL OR m.expires_at > ?)"
        )
        base_where = f"{active}{visible_sql}{eligible_sql}"
        base_params: list[Any] = [*visible_params, project, now]
        incoming_where = ""
        incoming_params: list[Any] = []
        if foreign_permitted:
            # Foreign-project overlap applies the sensitivity/author gate from
            # scope_for directly, because _visible_clause narrows to the single
            # call project. Project allow-lists, normal sensitivity, project-only
            # scope and second-precision expiry are enforced explicitly below.
            sens_sql, sens_params = scope_for(viewer, client_id).sql_fragment("m")
            if can_read_any_project:
                foreign_scope_sql = " AND m.scope = 'project' AND m.scope_key != ?"
                foreign_scope_params: list[Any] = [project]
            else:
                marks = ",".join("?" for _ in (other_allowed or ()))
                foreign_scope_sql = f" AND m.scope = 'project' AND m.scope_key IN ({marks})"
                foreign_scope_params = list(other_allowed or ())
            incoming_where = (
                f"{active}{sens_sql} AND m.sensitivity = 'normal'"
                " AND (m.expires_at IS NULL OR m.expires_at > ?)"
                f"{foreign_scope_sql}"
                " AND EXISTS (SELECT 1 FROM json_each(m.tags) je"
                " WHERE LOWER(CAST(je.value AS TEXT)) = ?)"
            )
            incoming_params = [*sens_params, now, *foreign_scope_params, f"applies-to-{project}"]
        governed = "m.provenance = 'owner_words' AND m.kind IN ('rule', 'decision') AND COALESCE(m.note, 0) = 0"
        order = (
            " ORDER BY CASE WHEN m.kind = 'rule' THEN 0 ELSE 1 END,"
            " m.created_at ASC, m.rowid ASC LIMIT ?"
        )
        incomplete = False

        # Core: project rows, then incoming foreign owner constraints tagged
        # applies-to-<project>, then shared owner constraints that apply to
        # this project. All three pools are independent of recency and
        # deduplicated against each other in order.
        core: list[tuple[str, BubbleItem, str | None]] = []
        limited_by_denial = False
        if "decisions" in denied:
            limited_by_denial = True
        else:
            project_rows = self._conn.execute(
                f"SELECT m.* FROM memories m WHERE {base_where} AND {governed}"
                " AND m.scope = 'project'" + order,
                (*base_params, _BUBBLE_CORE_LIMIT + 1),
            ).fetchall()
            in_core_rows: list[Any] = []
            if foreign_permitted:
                in_core_rows = self._conn.execute(
                    f"SELECT m.* FROM memories m WHERE {incoming_where} AND {governed}" + order,
                    (*incoming_params, _BUBBLE_CORE_LIMIT + 1),
                ).fetchall()
            # The one authoritative shared relevance expression, applied
            # before the pool cut so an irrelevant shared row can neither
            # mark the bubble partial nor crowd a relevant one out: a
            # general unscoped rule, an exact project or topic subject,
            # or an exact global/project tag (via json_each).
            relevance = (
                " AND ((m.kind = 'rule' AND COALESCE(TRIM(m.subject), '') = '')"
                " OR LOWER(TRIM(m.subject)) = ? OR LOWER(TRIM(m.subject)) = ?"
                " OR EXISTS (SELECT 1 FROM json_each(m.tags) je"
                " WHERE LOWER(CAST(je.value AS TEXT)) IN (?, 'global')))"
            )
            relevance_params: list[Any] = [project, " ".join(topic.lower().split()), project]
            shared_rows = self._conn.execute(
                f"SELECT m.* FROM memories m WHERE {base_where} AND {governed}"
                " AND m.scope = 'shared'" + relevance + order,
                (*base_params, *relevance_params, _BUBBLE_CORE_LIMIT + 1),
            ).fetchall()
            incomplete = (
                len(project_rows) > _BUBBLE_CORE_LIMIT
                or len(in_core_rows) > _BUBBLE_CORE_LIMIT
                or len(shared_rows) > _BUBBLE_CORE_LIMIT
            )
            seen_core_ids: set[str] = set()
            seen: set[str] = set()
            for row in (
                *project_rows[:_BUBBLE_CORE_LIMIT],
                *in_core_rows[:_BUBBLE_CORE_LIMIT],
                *shared_rows[:_BUBBLE_CORE_LIMIT],
            ):
                mid = row["id"]
                norm = normalize_content(row["content"])
                if mid in seen_core_ids or norm in seen:
                    continue
                seen_core_ids.add(mid)
                seen.add(norm)
                core.append((mid, item_from_row(row), row["subject"]))

        seen_ids = {mid for mid, _item, _s in core}
        seen_content = {normalize_content(item["text"]) for _mid, item, _s in core}
        details: list[tuple[str, BubbleItem, str | None]] = []
        sentinel: tuple[str, BubbleItem, str | None] | None = None
        if "recall" in denied:
            limited_by_denial = True
        else:
            project_where = f"{base_where} AND m.scope = 'project'"
            if "decisions" in denied:
                project_where += f" AND NOT ({governed})"
            tag_rows, tag_full = self._bubble_tagged(project_where, base_params)
            ranked: list[tuple[str, BubbleItem, str | None]] = []
            if topic:
                # The one ranking path: recall's own, with the detail
                # eligibility predicate applied with visibility before
                # any ranking or statistic. Denied decisions are kept
                # out of the predicate, so they cannot move the ranking.
                detail_sql = (
                    " AND m.scope = 'project' AND m.scope_key = ? AND m.sensitivity = 'normal'"
                    " AND (m.expires_at IS NULL OR m.expires_at > ?)"
                )
                detail_params: list[Any] = [project, now]
                if "decisions" in denied:
                    detail_sql += (
                        " AND NOT (m.provenance = 'owner_words'"
                        " AND m.kind IN ('rule', 'decision') AND COALESCE(m.note, 0) = 0)"
                    )
                # One sentinel row past the pool: a full pool alone does
                # not prove truncation, the sentinel does.
                hits = self._recall_locked(
                    topic, _BUBBLE_POOL + 1, None, None, None, False, None, viewer,
                    client_id, qvec, self.recall_floor, False,
                    eligibility_sql=detail_sql, eligibility_params=detail_params,
                )
                # The sentinel is truncated from the packable details,
                # but kept for the conflict check below: it is evidence
                # that was omitted, so a row it disagrees with is still
                # unresolved.
                incomplete = incomplete or len(hits) > _BUBBLE_POOL
                ranked = [(h["id"], item_from_row(h), h.get("subject")) for h in hits[:_BUBBLE_POOL]]
                if len(hits) > _BUBBLE_POOL:
                    extra = hits[_BUBBLE_POOL]
                    sentinel = (extra["id"], item_from_row(extra), extra.get("subject"))

            incoming_detail_rows: list[tuple[str, BubbleItem, str | None]] = []
            outgoing_tag_rows: list[tuple[str, BubbleItem, str | None]] = []
            if foreign_permitted:
                in_detail_where = incoming_where + (f" AND NOT ({governed})" if "decisions" in denied else "")
                incoming_detail_rows, in_detail_full = self._bubble_tagged(
                    in_detail_where, incoming_params, require_priority_tag=False
                )
                incomplete = incomplete or in_detail_full
                linked_targets: set[str] = set()
                for _mid, item, _s in (*core, *tag_rows, *ranked):
                    for raw_tag in item["tags"]:
                        match = _APPLIES_TO_RE.match(raw_tag.strip().lower())
                        if not match:
                            continue
                        target = parse_project(match.group(1))
                        if target is None or target == project:
                            continue
                        if projects is not None and target not in projects:
                            continue
                        linked_targets.add(target)
                for target in sorted(linked_targets)[:_BUBBLE_OVERLAP_PROJECTS_MAX]:
                    with call_scope(target, None):
                        target_vis_sql, target_vis_params = self._visible_clause(viewer, client_id)
                    target_where = (
                        f"{active}{target_vis_sql} AND m.sensitivity = 'normal'"
                        " AND m.scope = 'project' AND m.scope_key = ?"
                        " AND (m.expires_at IS NULL OR m.expires_at > ?)"
                    )
                    if "decisions" in denied:
                        target_where += f" AND NOT ({governed})"
                    target_params: list[Any] = [*target_vis_params, target, now]
                    ext_rows, ext_full = self._bubble_tagged(target_where, target_params)
                    outgoing_tag_rows.extend(ext_rows)
                    incomplete = incomplete or ext_full

            # Bridge legacy normal shared rows that explicitly name this project
            # via exact subject or exact tag, ranked behind native project rows.
            legacy_where = (
                f"{active}{visible_sql} AND m.sensitivity = 'normal'"
                " AND m.scope = 'shared'"
                " AND (m.expires_at IS NULL OR m.expires_at > ?)"
                f" AND NOT ({governed})"
                " AND (LOWER(TRIM(m.subject)) = ?"
                " OR EXISTS (SELECT 1 FROM json_each(m.tags) je"
                " WHERE LOWER(CAST(je.value AS TEXT)) = ?))"
            )
            legacy_params: list[Any] = [*visible_params, now, project, project]
            legacy_tag_rows, legacy_tag_full = self._bubble_tagged(legacy_where, legacy_params)
            legacy_plain_rows, legacy_plain_full = self._bubble_tagged(
                legacy_where, legacy_params, require_priority_tag=False
            )
            incomplete = incomplete or legacy_tag_full or legacy_plain_full

            for mid, item, subject in (
                *tag_rows,
                *legacy_tag_rows,
                *incoming_detail_rows,
                *outgoing_tag_rows,
                *ranked,
                *legacy_plain_rows,
            ):
                if mid in seen_ids or normalize_content(item["text"]) in seen_content:
                    continue
                seen_ids.add(mid)
                seen_content.add(normalize_content(item["text"]))
                details.append((mid, item, subject))
            incomplete = incomplete or tag_full

        candidates = [*core, *details]
        conflict_candidates = candidates
        if sentinel is not None and sentinel[0] not in seen_ids:
            conflict_candidates = [*candidates, sentinel]
        unresolved, has_review_card = self._bubble_unresolved(conflict_candidates, denied)
        details = prune_stale_next_steps(details, unresolved)
        packed = pack_bubble(
            [(mid, item) for mid, item, _s in core],
            [(mid, item) for mid, item, _s in details],
            budget,
            incomplete=incomplete,
            has_candidates=bool(candidates),
            unresolved_ids=unresolved,
            project=project,
            topic=topic,
            denied=denied,
            limited_by_denial=limited_by_denial,
            client_id=client_id,
            has_review_card=has_review_card,
        )
        want = parse_since(since)
        if want is not None and packed["cursor"] and want == packed["cursor"]:
            return unchanged_bubble(packed)
        return packed

    def _bubble_tagged(
        self, where: str, params: list[Any], *, require_priority_tag: bool = True
    ) -> tuple[list[tuple[str, BubbleItem, str | None]], bool]:
        """Project rows ordered by resumption tag urgency, then recency."""
        likes = " OR ".join("m.tags LIKE ? ESCAPE '\\'" for _tag in PRIORITY_TAGS)
        tag_params = [f'%"{_escape_like(tag)}"%' for tag in PRIORITY_TAGS]
        order = "CASE " + " ".join(
            f"WHEN m.tags LIKE ? ESCAPE '\\' THEN {i}" for i, _tag in enumerate(PRIORITY_TAGS)
        ) + f" ELSE {len(PRIORITY_TAGS)} END"
        filter_sql = f" AND ({likes})" if require_priority_tag else ""
        query_params = (*params, *tag_params, *tag_params, _BUBBLE_TAG_LIMIT + 1) if require_priority_tag else (
            *params, *tag_params, _BUBBLE_TAG_LIMIT + 1
        )
        rows = self._conn.execute(
            f"SELECT m.* FROM memories m WHERE {where}{filter_sql}"
            f" ORDER BY {order}, m.created_at DESC, m.rowid ASC LIMIT ?",
            query_params,
        ).fetchall()
        return [(r["id"], item_from_row(r), r["subject"]) for r in rows[:_BUBBLE_TAG_LIMIT]], len(rows) > _BUBBLE_TAG_LIMIT

    def _bubble_unresolved(
        self, candidates: list[tuple[str, BubbleItem, str | None]], denied: frozenset[str]
    ) -> tuple[set[str], bool]:
        """The candidate rows that eligible evidence leaves unresolved, plus
        whether a pending conflict review card touches those candidates.

        Computed over every candidate, not only the rows that fit, so a
        row stays marked when the row it disagrees with was left out.
        Two sources, both restricted to the candidate set: a pending
        conflict flag whose named rows are all candidates (a flag that
        names a row outside the gate changes nothing; skipped entirely
        when review_cards is denied), and two candidate rows on one
        subject whose values differ in the audit's sense
        (`differing_types`). Pending flags are built from shared rows
        only, so the second source is what catches a disagreement
        between project rows.
        """
        unresolved: set[str] = set()
        has_review_card = False
        candidate_ids = {mid for mid, _item, _s in candidates}
        if len(candidates) >= 2 and "review_cards" not in denied:
            clauses = " OR ".join("memory_ids LIKE ?" for _mid in candidates)
            rows = self._conn.execute(
                "SELECT memory_ids, detail FROM pending_review"
                f" WHERE status = 'pending' AND flag_type = 'conflict' AND ({clauses})",
                tuple(f"%{mid}%" for mid in sorted(candidate_ids)),
            ).fetchall()
            for row in rows:
                try:
                    named = list(json.loads(row["memory_ids"]))
                    detail = json.loads(row["detail"] or "{}")
                except ValueError:
                    continue
                extra = detail.get("newest_id") if isinstance(detail, dict) else None
                if isinstance(extra, str):
                    named.append(extra)
                named_set = {mid for mid in named if isinstance(mid, str)}
                if len(named_set) >= 2 and named_set <= candidate_ids:
                    unresolved |= named_set
                    has_review_card = True
        by_subject: dict[str, list[tuple[str, BubbleItem]]] = {}
        for mid, item, subject in candidates:
            if subject:
                by_subject.setdefault(str(subject).strip().lower(), []).append((mid, item))
        for group in by_subject.values():
            for i, (mid_a, item_a) in enumerate(group):
                for mid_b, item_b in group[i + 1:]:
                    if differing_types(item_a["text"], item_b["text"]):
                        unresolved.update((mid_a, mid_b))
        return unresolved, has_review_card

    def _unavailable(self, tool: str, exc: Exception) -> dict[str, Any]:
        """Log a failed ask or brief read and return ask's "unavailable" result.

        The log names the error type and the innermost frame (file, line, function), so a bug
        can be found. The error message is logged only for sqlite3.OperationalError (for
        example "database is locked"), cut before " with text" and at 120 characters: other
        messages, and the rest of that one, could quote a row. Only Exception reaches here:
        KeyboardInterrupt, SystemExit and asyncio.CancelledError are never caught."""
        import traceback

        from recallkeeper_mcp.ask import unavailable_ask

        frames = traceback.extract_tb(exc.__traceback__)
        where = (
            f"{os.path.basename(frames[-1].filename)}:{frames[-1].lineno}:{frames[-1].name}"
            if frames else "unknown"
        )
        detail = ""
        if isinstance(exc, sqlite3.OperationalError):
            detail = ": " + str(exc).split(" with text", 1)[0][:120]
        log.error(
            "%s: memory could not be read (%s at %s%s); answered unavailable",
            tool, type(exc).__name__, where, detail,
        )
        return unavailable_ask()

    @_locked
    def entities_of(self, memory_id: str) -> list[str]:
        return entities_of(self._conn, memory_id)

    @_locked
    def about(
        self,
        entity: str,
        viewer: str | None = None,
        limit: int = 20,
        client_id: str = "fleet",
    ) -> dict[str, Any]:
        from recallkeeper_mcp.about import build_about

        return build_about(self, entity, viewer, limit, client_id)

    def _report_clause(self, viewer: str | None, client_id: str) -> tuple[str, list[Any]]:
        """Visibility for entity and stats reports (table alias m).

        The fleet token keeps its full counts (this also serves /health). Any other client
        only counts rows it may see.
        """
        return self._render(report_scope_for(viewer, client_id))

    def _visible_ids(self, ids: set[str], viewer: str | None, client_id: str) -> set[str]:
        """The subset of memory ids the viewer may see."""
        wanted = sorted(ids)
        visible_sql, visible_params = self._visible_clause(viewer, client_id)
        found: set[str] = set()
        for start in range(0, len(wanted), 500):
            chunk = wanted[start : start + 500]
            marks = ",".join("?" * len(chunk))
            found.update(
                r[0]
                for r in self._conn.execute(
                    f"SELECT m.id FROM memories m WHERE m.id IN ({marks}){visible_sql}",
                    (*chunk, *visible_params),
                )
            )
        return found

    def _filter_link_report(
        self, out: dict[str, Any], viewer: str | None, client_id: str
    ) -> dict[str, Any]:
        """Drop memory ids the caller may not see from an update_entity report."""
        if client_id == "fleet":
            return out
        named = {x["memory_id"] for x in [*out["links_added"], *out["links_removed"]]}
        ok = self._visible_ids(named | set(out["affected_memory_ids"]), viewer, client_id)
        added = [x for x in out["links_added"] if x["memory_id"] in ok]
        removed = [x for x in out["links_removed"] if x["memory_id"] in ok]
        out["links_added"] = added
        out["links_removed"] = removed
        out["links_added_count"] = len(added)
        out["links_removed_count"] = len(removed)
        out["affected_memory_ids"] = [m for m in out["affected_memory_ids"] if m in ok]
        return out

    @_locked
    def add_entity(
        self,
        name: str,
        etype: str = "thing",
        aliases: list[str] | None = None,
        description: str = "",
        viewer: str | None = None,
        client_id: str = "fleet",
    ) -> dict[str, Any]:
        alias_list = [a.strip() for a in (aliases or []) if a and a.strip()]
        check_no_secrets(name, description, *alias_list)
        with self._write_transaction():
            # A restricted client may only relink rows it can read. Relinking hidden medical or
            # id rows would let it change what a privileged viewer sees through about and
            # entity-filtered recall.
            visible_sql, visible_params = self._link_scope(viewer, client_id)
            out = _add_entity(
                self._conn, name, etype, aliases, description, commit=False,
                visible_sql=visible_sql, visible_params=visible_params,
            )
            if client_id != "fleet":
                # Links are made on every matching row; the count only names what the caller sees.
                visible_sql, visible_params = self._visible_clause(viewer, client_id)
                out["linked"] = self._conn.execute(
                    "SELECT COUNT(*) FROM memory_entities me JOIN memories m ON m.id = me.memory_id "
                    "WHERE me.entity_id = ? AND m.forgotten_at IS NULL AND m.superseded_by IS NULL "
                    "AND m.hidden_by IS NULL" + visible_sql,
                    (out["id"], *visible_params),
                ).fetchone()[0]
            return out

    @_locked
    def update_entity(
        self,
        entity: str,
        *,
        name: str | None = None,
        description: str | None = None,
        add_aliases: list[str] | None = None,
        remove_aliases: list[str] | None = None,
        dry_run: bool = False,
        viewer: str | None = None,
        client_id: str = "fleet",
    ) -> dict[str, Any]:
        check_no_secrets(
            name,
            description,
            *(add_aliases or []),
            *(remove_aliases or []),
        )
        if dry_run:
            visible_sql, visible_params = self._link_scope(viewer, client_id)
            out = _update_entity(
                self._conn,
                entity,
                name=name,
                description=description,
                add_aliases=add_aliases,
                remove_aliases=remove_aliases,
                dry_run=True,
                commit=False,
                visible_sql=visible_sql,
                visible_params=visible_params,
            )
            return self._filter_link_report(out, viewer, client_id)
        with self._write_transaction():
            visible_sql, visible_params = self._link_scope(viewer, client_id)
            out = _update_entity(
                self._conn,
                entity,
                name=name,
                description=description,
                add_aliases=add_aliases,
                remove_aliases=remove_aliases,
                dry_run=False,
                commit=False,
                visible_sql=visible_sql,
                visible_params=visible_params,
            )
            return self._filter_link_report(out, viewer, client_id)

    def _link_scope(self, viewer: str | None, client_id: str) -> tuple[str, list[Any]]:
        """The rows an entity relink may touch for this client.

        Fleet keeps relinking everything. Any other client only relinks rows it may read, so
        it cannot add or remove entity links on hidden medical or id rows.
        """
        if client_id == "fleet":
            return "", []
        return self._visible_clause(viewer, client_id)

    def _visible_entities(
        self, viewer: str | None, client_id: str, exclude: str | None = None
    ) -> set[str]:
        """Entity ids with at least one memory the viewer may read.

        Entity metadata (name, aliases, description, and whether it exists at all) follows the
        same rule as the memories behind it. An entity whose every memory is hidden must not be
        named, described or counted, or a restricted client could read medical and id facts out
        of an entity description while every memory behind it stays invisible.
        `exclude` is an entity id to leave out of the query (the one being resolved).
        """
        visible_sql, visible_params = self._visible_clause(viewer, client_id)
        sql = (
            "SELECT DISTINCT me.entity_id FROM memory_entities me "
            "JOIN memories m ON m.id = me.memory_id "
            "WHERE m.forgotten_at IS NULL AND m.superseded_by IS NULL AND m.hidden_by IS NULL"
            + visible_sql
        )
        params: list[Any] = list(visible_params)
        if exclude is not None:
            sql += " AND me.entity_id != ?"
            params.append(exclude)
        return {r[0] for r in self._conn.execute(sql, params).fetchall()}

    def _can_view_entity(
        self, entity_id: str, viewer: str | None, client_id: str
    ) -> bool:
        """Whether the viewer may read this entity's metadata.

        A fleet caller sees every entity: the owner knows their own people and things exist
        even when a memory about them is restricted. Only a restricted *client* has entity
        metadata filtered, because the token is the security boundary while `as_bot` is an
        honour system.
        """
        if client_id == "fleet":
            return True
        return entity_id in self._visible_entities(viewer, client_id)

    def unknown_entity_message(
        self, ref: str, viewer: str | None, client_id: str
    ) -> str:
        """The error for an unknown *or unreadable* entity.

        A restricted client is only shown entities it may read, so the message cannot be used
        to enumerate hidden people and things. Fleet sees the full list.
        """
        if client_id == "fleet":
            valid = ", ".join(r[0] for r in self._conn.execute("SELECT id FROM entities ORDER BY id"))
        else:
            valid = ", ".join(sorted(self._visible_entities(viewer, client_id)))
        return f"Unknown entity {ref!r}. Valid entities: {valid}"

    @_locked
    def list_entities(
        self, viewer: str | None = None, client_id: str = "fleet"
    ) -> list[dict[str, Any]]:
        visible_sql, visible_params = self._report_clause(viewer, client_id)
        allowed = None if client_id == "fleet" else self._visible_entities(viewer, client_id)
        out = []
        for row in self._conn.execute("SELECT * FROM entities ORDER BY type, id").fetchall():
            if allowed is not None and row["id"] not in allowed:
                continue
            d = entity_dict(row)
            d["memories"] = self._conn.execute(
                "SELECT COUNT(*) FROM memory_entities me JOIN memories m ON m.id = me.memory_id "
                "WHERE me.entity_id = ? AND m.forgotten_at IS NULL AND m.superseded_by IS NULL "
                "AND m.hidden_by IS NULL" + visible_sql,
                (row["id"], *visible_params),
            ).fetchone()[0]
            out.append(d)
        return out

    def _active_filter(self, include_superseded: bool, include_hidden: bool = False) -> str:
        """The state clause of every read path (alias m): not forgotten, not superseded unless
        `include_superseded`, and not folded into a summary (hidden_by, R3-b) unless
        `include_hidden`. hidden_by has an index (idx_memories_hidden), and the same clause
        builds the vector index's candidate positions (`_population_positions`)."""
        parts = ["m.forgotten_at IS NULL"]
        if not include_superseded:
            parts.append("m.superseded_by IS NULL")
        if not include_hidden:
            parts.append("m.hidden_by IS NULL")
        return " AND ".join(parts)

    def _apply_filters(
        self,
        kind: str | None,
        tags: list[str] | None,
        subject: str | None,
        entity: str | None = None,
    ) -> tuple[str, list[Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if entity:
            slug = require_entities(self._conn, [entity])[0]
            clauses.append("m.id IN (SELECT memory_id FROM memory_entities WHERE entity_id = ?)")
            params.append(slug)
        if kind == "note":
            clauses.append("m.note = 1")
        elif kind:
            clauses.append("m.kind = ? AND m.note = 0")
            params.append(parse_kind(kind))
        if subject:
            clauses.append("LOWER(m.subject) = LOWER(?)")
            params.append(subject)
        if tags:
            for tag in parse_tags(tags):
                escaped = _escape_like(tag)
                clauses.append("m.tags LIKE ? ESCAPE '\\'")
                params.append(f'%"{escaped}"%')
        if not clauses:
            return "", params
        return " AND " + " AND ".join(clauses), params

    def recall(
        self,
        query: str,
        limit: int = 10,
        kind: str | None = None,
        tags: list[str] | None = None,
        subject: str | None = None,
        include_superseded: bool = False,
        entity: str | None = None,
        viewer: str | None = None,
        client_id: str = "fleet",
        *,
        min_cosine: float | None = None,
        floor: RecallFloor | None = None,
        include_hidden: bool = False,
    ) -> list[dict[str, Any]]:
        """Hybrid keyword and semantic search.

        Keyword hits come from FTS (query and ranking unchanged) and semantic candidates from
        the vector index; both are limited to rows the viewer may see and that pass the
        filters, then fused by reciprocal rank.

        With embeddings on, a candidate is kept only when it clears the semantic floor or is a
        real keyword hit. The floor (`floor`, default `self.recall_floor`; `min_cosine`
        replaces its hard value) is `vector_index.floor_passes`: cosine >= hard with
        z >= hub_z, or cosine >= soft with z >= min_z, where z compares the row with this
        query's cosines over every row the caller may see. A real keyword hit matched a query
        word that is not in RECALL_COMMON_WORDS and occurs in at most max(3, 15%) of the
        caller's active rows. When nothing is kept, a LIKE substring match on the whole query
        is tried (for partial words such as "Comc"); it is also tried, and listed first, when
        the keyword search found nothing. An off-topic query returns [].

        Each item carries `score` (the fused score, null for "text" and "recent"), `cosine`
        (null when embeddings are off or the row has no vector) and `matched_by` ("keyword",
        "semantic", "both", "text" for the LIKE match, "recent" for an empty query).

        `subject` matches without regard to case, but SQLite's LOWER folds ASCII letters only,
        so "Élan" and "élan" are different subjects.

        Notes folded into a summary (hidden_by, R3-b) are left out unless `include_hidden`.
        """
        limit = max(1, min(limit, 100))
        use = floor or self.recall_floor
        if min_cosine is not None:
            use = dataclasses.replace(use, hard=parse_min_cosine(min_cosine))
        # Embedded before taking the store lock when the caller does not hold it already.
        qvec = self._embed_foreground(query) if query.strip() else None
        with self._write_lock:
            return self._recall_locked(
                query, limit, kind, tags, subject, include_superseded, entity, viewer,
                client_id, qvec, use, include_hidden,
            )

    def _recall_locked(
        self,
        query: str,
        limit: int,
        kind: str | None,
        tags: list[str] | None,
        subject: str | None,
        include_superseded: bool,
        entity: str | None,
        viewer: str | None,
        client_id: str,
        qvec: Any,
        floor: RecallFloor,
        include_hidden: bool = False,
        *,
        eligibility_sql: str = "",
        eligibility_params: Sequence[Any] = (),
    ) -> list[dict[str, Any]]:
        pool = max(50, 3 * limit)
        visible_sql, visible_params = self._visible_clause(viewer, client_id)
        active = (
            self._active_filter(include_superseded, include_hidden) + visible_sql + eligibility_sql
        )
        active_params = [*visible_params, *eligibility_params]
        extra_sql, extra_params = self._apply_filters(kind, tags, subject, entity)
        vis_params = [*active_params, *extra_params]

        if not query.strip():
            rows = self._conn.execute(
                f"""
                SELECT m.* FROM memories m
                WHERE {active}{extra_sql}
                ORDER BY m.created_at DESC, m.rowid ASC
                LIMIT ?
                """,
                (*vis_params, limit),
            ).fetchall()
            return [self._recall_item(r, None, None, "recent") for r in rows]

        fts_ranks: dict[str, float] = {}
        phrases = self._fts_phrases(query)
        if phrases and (visible_sql or eligibility_sql):
            # Recall's BM25 population includes visible history. A bubble
            # instead ranks over just its eligible, current project rows.
            ranked = self._keyword_ranked(
                phrases, f"{active}{extra_sql}", vis_params,
                f" AND ({active})" if eligibility_sql else visible_sql, active_params, pool,
            )
        elif phrases:
            ranked = [
                r[0]
                for r in self._conn.execute(
                    f"""
                    SELECT m.id, bm25(memories_fts) AS rank
                    FROM memories_fts
                    JOIN memories m ON m.rowid = memories_fts.rowid
                    WHERE memories_fts MATCH ? AND {active}{extra_sql}
                    ORDER BY rank
                    LIMIT ?
                    """,
                    (self._fts_query(query), *vis_params, pool),
                )
            ]
        else:
            ranked = []
        for i, mid in enumerate(ranked):
            fts_ranks[mid] = 1.0 / (60 + i + 1)

        # Semantic candidates. The index scores every row; SQL (visibility, state, filters)
        # decides which rows count. `semantic` is False when embeddings are off for this query
        # (then there is no floor and every cosine is null, as before).
        index: VectorIndex | None = None
        if qvec is not None:
            index = self._vector_index()
            if not index.comparable(qvec):
                index = None
        semantic = index is not None
        scores: np.ndarray | None = None
        stats: tuple[float, float] | None = None
        sem_ranks: dict[str, float] = {}
        cos_of: dict[str, float] = {}
        if index is not None:
            scores = index.scores(qvec)
            population = self._population_positions(index, active, active_params)
            stats = z_stats(scores[population], floor.min_rows)
            if extra_sql:
                hits = self._filtered_candidates(
                    index, scores, f"{active}{extra_sql}", vis_params, pool
                )
            else:
                hits = self._top_positions(index, scores, population, pool)
            for i, (mid, cos) in enumerate(hits):
                sem_ranks[mid] = 1.0 / (60 + i + 1)
                cos_of[mid] = cos

        merged: dict[str, float] = {}
        for mid, score in fts_ranks.items():
            merged[mid] = merged.get(mid, 0.0) + score
        for mid, score in sem_ranks.items():
            merged[mid] = merged.get(mid, 0.0) + score

        def text_matches() -> list[dict[str, Any]]:
            return self._text_matches(query, f"{active}{extra_sql}", vis_params, limit, index, scores)

        if not merged:
            if semantic and not self._text_fallback_allowed(query):
                return []
            return text_matches()

        matched: dict[str, str] = {}
        if not semantic:
            matched = {mid: "keyword" for mid in merged}
        else:
            assert index is not None and scores is not None
            for mid in merged:
                if mid not in cos_of:
                    pos = index.position(mid)
                    if pos is not None:
                        cos_of[mid] = float(scores[pos])
            real_keyword = self._real_keyword_ids(query, list(fts_ranks), active, active_params)
            scored = [mid for mid in merged if mid in cos_of]
            cos_arr = np.array([cos_of[mid] for mid in scored], dtype=np.float64)
            z_arr = None if stats is None else (cos_arr - stats[0]) / stats[1]
            passes = dict(zip(scored, floor_passes(cos_arr, z_arr, floor).tolist()))
            for mid in merged:
                by_sem = passes.get(mid, False)
                by_kw = mid in real_keyword
                if by_sem and by_kw:
                    matched[mid] = "both"
                elif by_kw:
                    matched[mid] = "keyword"
                elif by_sem:
                    matched[mid] = "semantic"
                # else: not relevant enough
            if not matched:
                # The floor left nothing: a partial word ("Comc") may still be in the text.
                return text_matches() if self._text_fallback_allowed(query) else []

        # No keyword hit at all, but semantic results: the query may still be a partial word
        # ("Harborl"). Literal substring matches come first, then the semantic results.
        text_first: list[dict[str, Any]] = []
        if semantic and not fts_ranks and self._text_fallback_allowed(query):
            text_first = text_matches()

        candidate_ids = list(matched)
        by_id = {r["id"]: r for r in self._fetch_by_ids(candidate_ids)}
        ranked_ids = sorted(
            (mid for mid in candidate_ids if mid in by_id),
            key=lambda mid: (
                merged[mid],
                by_id[mid]["superseded_by"] is None,
                by_id[mid]["created_at"],
            ),
            reverse=True,
        )
        results: list[dict[str, Any]] = list(text_first)
        seen_content: set[str] = {normalize_content(r["content"]) for r in text_first}
        for mid in ranked_ids:
            if len(results) >= limit:
                break
            row = by_id[mid]
            norm = normalize_content(row["content"])
            if norm in seen_content:
                continue
            seen_content.add(norm)
            results.append(self._recall_item(row, merged[mid], cos_of.get(mid), matched[mid]))
            if len(results) >= limit:
                break
        return results[:limit]

    @staticmethod
    def _text_fallback_allowed(query: str) -> bool:
        """With embeddings on, the LIKE fallback runs only for a query that could be a partial
        word: at least 4 characters (any length for non-ASCII text such as Japanese) and one
        word of 3 or more characters that is not a common word. "the" never matches every row."""
        text = query.strip()
        if len(text) < 4 and text.isascii():
            return False
        return any(len(t) >= 3 or not t.isascii() for t in _floor_words(text))

    def _text_matches(
        self,
        query: str,
        where_sql: str,
        params: Sequence[Any],
        limit: int,
        index: VectorIndex | None,
        scores: np.ndarray | None,
    ) -> list[dict[str, Any]]:
        """Rows whose content contains the whole query (LIKE, ASCII case-insensitive)."""
        # SQLite refuses very long LIKE patterns ("pattern too complex"); the first
        # TEXT_MATCH_CHARS characters are plenty for a partial-word match.
        like = f"%{_escape_like(query.strip()[:TEXT_MATCH_CHARS])}%"
        rows = self._conn.execute(
            f"""
            SELECT m.* FROM memories m
            WHERE {where_sql} AND m.content LIKE ? ESCAPE '\\'
            ORDER BY m.created_at DESC, m.rowid ASC
            LIMIT ?
            """,
            (*params, like, limit),
        ).fetchall()
        out = []
        for r in rows:
            pos = index.position(r["id"]) if index is not None else None
            cos = float(scores[pos]) if pos is not None and scores is not None else None
            out.append(self._recall_item(r, None, cos, "text"))
        return out

    def _recall_item(
        self, row: sqlite3.Row, score: float | None, cosine: float | None, matched_by: str
    ) -> dict[str, Any]:
        item = self._row_to_dict(row)
        item["score"] = None if score is None else round(float(score), 6)
        item["cosine"] = None if cosine is None else round(float(cosine), 4)
        item["matched_by"] = matched_by
        return item

    def _real_keyword_tokens(self, query: str, active: str, params: Sequence[Any]) -> list[str]:
        """Query words that make a keyword hit "real" for the floor: not a common word, and in
        at most max(RECALL_KEYWORD_MIN_DF, 15%) of the caller's active rows. The document
        frequency is counted with the FTS index itself (same tokenizer and stemming as the
        keyword search) over the rows the caller may see, and cached until the data changes."""
        tokens = _floor_words(query) + self._entity_named_bot_words(query)
        if not tokens:
            return []
        cache = self._stats_cache()
        scope = (active, tuple(params))
        total = cache.get(("rows", scope))
        if total is None:
            total = int(
                self._conn.execute(
                    f"SELECT COUNT(*) FROM memories m WHERE {active}", tuple(params)
                ).fetchone()[0]
            )
            cache[("rows", scope)] = total
        max_df = max(float(RECALL_KEYWORD_MIN_DF), RECALL_KEYWORD_MAX_DF_SHARE * total)
        out = []
        for token in tokens:
            df = cache.get(("df", scope, token))
            if df is None:
                df = int(
                    self._conn.execute(
                        "SELECT COUNT(*) FROM (SELECT 1 FROM memories_fts "
                        "JOIN memories m ON m.rowid = memories_fts.rowid "
                        f"WHERE memories_fts MATCH ? AND {active} LIMIT ?)",
                        (f'"{token}"', *params, int(max_df) + 1),
                    ).fetchone()[0]
                )
                cache[("df", scope, token)] = df
            if df <= max_df:
                out.append(token)
        return out

    def _entity_named_bot_words(self, query: str) -> list[str]:
        """R3-c K: query words that are bot names (so RECALL_COMMON_WORDS drops them) but also
        a whole word of the name or an alias of a PERSON entity other than the owner, and not
        a word of the owner's own names: a person named like a bot ("Amos" the uncle and
        "amos" the bot). Things and orgs do not count (seed entities carry words such as
        "recallkeeper"), and a family name shared with the owner does not. They may count as real
        keywords; the document-frequency rule of _real_keyword_tokens still applies, over the
        caller's rows, so a name on most rows is still common. The entity table is not
        visibility-scoped, but it only decides which query words are tried."""
        from recallkeeper_mcp.site_profile import OWNER_ENTITY

        bot_words = _BOT_NAME_WORDS
        text = _CONTRACTION_ENDING.sub("", query.lower())
        words = [t for t in dict.fromkeys(re.findall(r"\w+", text)) if t in bot_words]
        if not words:
            return []
        names: set[str] = set()
        owner: set[str] = set()
        for r in self._conn.execute("SELECT id, type, name, aliases FROM entities WHERE type = 'person'"):
            found = {w for n in [r["name"], *json.loads(r["aliases"] or "[]")]
                     for w in re.findall(r"\w+", n.lower())}
            (owner if r["id"] == OWNER_ENTITY else names).update(found)
        return [t for t in words if t in names - owner]

    def _real_keyword_ids(
        self, query: str, ids: list[str], active: str, params: Sequence[Any]
    ) -> set[str]:
        """The ids (among `ids`) that match at least one real keyword of the query."""
        if not ids:
            return set()
        tokens = self._real_keyword_tokens(query, active, params)
        if not tokens:
            return set()
        match = " OR ".join(f'"{t}"' for t in tokens)
        found: set[str] = set()
        for start in range(0, len(ids), 500):
            chunk = ids[start : start + 500]
            marks = ",".join("?" * len(chunk))
            found.update(
                r[0]
                for r in self._conn.execute(
                    "SELECT m.id FROM memories_fts JOIN memories m ON m.rowid = memories_fts.rowid "
                    f"WHERE memories_fts MATCH ? AND m.id IN ({marks})",
                    (match, *chunk),
                )
            )
        return found

    def _population_positions(
        self, index: VectorIndex, active: str, params: Sequence[Any]
    ) -> np.ndarray:
        """Index positions of the rows that satisfy `active` (state and visibility), cached
        until the data or the index changes. Its cosines give the z statistics."""
        cache = self._stats_cache()
        key = ("population", index.generation, active, tuple(params))
        hit = cache.get(key)
        if hit is not None:
            return hit
        positions = []
        for (mid,) in self._conn.execute(f"SELECT m.id FROM memories m WHERE {active}", tuple(params)):
            pos = index.position(mid)
            if pos is not None:
                positions.append(pos)
        arr = np.array(sorted(positions), dtype=np.int64)
        cache[key] = arr
        return arr

    @staticmethod
    def _top_positions(
        index: VectorIndex, scores: np.ndarray, positions: np.ndarray, k: int
    ) -> list[tuple[str, float]]:
        """The k best (id, cosine) among the given index positions, best first; equal cosines
        keep position order (see vector_index.stable_top)."""
        if k <= 0 or positions.size == 0:
            return []
        sub = scores[positions]
        order = stable_top(sub, k)
        return [(index.id_at(int(positions[i])), float(sub[i])) for i in order]

    # A filter (kind, tags, subject, entity) matching at most this many rows is scored
    # directly; a wider one walks the index ranking instead.
    _FILTER_SCORE_CAP = 5000

    def _filtered_candidates(
        self,
        index: VectorIndex,
        scores: np.ndarray,
        where_sql: str,
        params: Sequence[Any],
        k: int,
    ) -> list[tuple[str, float]]:
        """The k best (id, cosine) among rows that satisfy `where_sql` (alias m)."""
        rows = self._conn.execute(
            f"SELECT m.id FROM memories m WHERE {where_sql} LIMIT ?",
            (*params, self._FILTER_SCORE_CAP + 1),
        ).fetchall()
        if len(rows) <= self._FILTER_SCORE_CAP:
            positions = [index.position(r[0]) for r in rows]
            arr = np.array(sorted(p for p in positions if p is not None), dtype=np.int64)
            return self._top_positions(index, scores, arr, k)
        return self._walk_candidates(index, scores, where_sql, params, k)

    def _ids_matching(self, ids: list[str], where_sql: str, params: Sequence[Any]) -> set[str]:
        """The subset of `ids` whose memory row satisfies `where_sql` (table alias m)."""
        cond = re.sub(r"^\s*AND\s+", "", where_sql or "", flags=re.IGNORECASE).strip()
        tail = f" AND ({cond})" if cond else ""
        found: set[str] = set()
        for start in range(0, len(ids), 500):
            chunk = ids[start : start + 500]
            marks = ",".join("?" * len(chunk))
            found.update(
                r[0]
                for r in self._conn.execute(
                    f"SELECT m.id FROM memories m WHERE m.id IN ({marks}){tail}",
                    (*chunk, *params),
                )
            )
        return found

    def _walk_candidates(
        self,
        index: VectorIndex,
        scores: np.ndarray,
        where_sql: str,
        params: Sequence[Any],
        k: int,
    ) -> list[tuple[str, float]]:
        """Up to k (id, cosine) best first among rows that satisfy `where_sql`, walking the
        index ranking in growing chunks and letting SQL decide each chunk (for wide filters)."""
        if k <= 0 or scores.size == 0:
            return []
        order = np.argsort(-scores, kind="stable")
        out: list[tuple[str, float]] = []
        start, step = 0, max(2 * k, 64)
        while start < len(order) and len(out) < k:
            part = [int(i) for i in order[start : start + step]]
            part_ids = [index.id_at(i) for i in part]
            ok = self._ids_matching(part_ids, where_sql, params)
            for i, mid in zip(part, part_ids):
                if mid in ok:
                    out.append((mid, float(scores[i])))
                    if len(out) >= k:
                        break
            start += step
            step *= 4
        return out

    def vector_neighbors(
        self,
        qvec: Any,
        where_sql: str = "",
        params: Sequence[Any] = (),
        k: int = 10,
        *,
        viewer: str | None,
        client_id: str,
        min_cosine: float | None = None,
        include_superseded: bool = False,
    ) -> list[tuple[str, float]]:
        """Up to k (memory_id, cosine) pairs, best first, among the rows the viewer may see.

        Only active rows count (not forgotten, and not superseded unless
        `include_superseded`), with the visibility of `viewer` under `client_id`; both are
        required so no caller can forget them. `where_sql` adds an SQL condition on alias m
        (a leading AND is allowed) with `params`. With `min_cosine`, rows below it are left
        out. [] when `qvec` is None or cannot be compared with the stored vectors.
        """
        if qvec is None:
            return []
        with self._write_lock:
            index = self._vector_index()
            if not index.comparable(qvec):
                return []
            scores = index.scores(qvec)
            if scores is None:
                return []
            visible_sql, visible_params = self._visible_clause(viewer, client_id)
            active = self._active_filter(include_superseded) + visible_sql
            cond = re.sub(r"^\s*AND\s+", "", where_sql or "", flags=re.IGNORECASE).strip()
            if cond:
                hits = self._filtered_candidates(
                    index, scores, f"{active} AND ({cond})", [*visible_params, *params], k
                )
            else:
                population = self._population_positions(index, active, visible_params)
                hits = self._top_positions(index, scores, population, k)
            if min_cosine is not None:
                hits = [(mid, cos) for mid, cos in hits if cos >= min_cosine]
            return hits

    def _fetch_by_ids(self, ids: list[str]) -> list[sqlite3.Row]:
        out: list[sqlite3.Row] = []
        for start in range(0, len(ids), 500):
            chunk = ids[start : start + 500]
            placeholders = ",".join("?" * len(chunk))
            out.extend(
                self._conn.execute(
                    f"SELECT * FROM memories m WHERE m.id IN ({placeholders})",
                    chunk,
                ).fetchall()
            )
        return out

    @staticmethod
    def _fts_phrases(query: str) -> list[str]:
        """The query's words, in order and with repeats: each is one FTS phrase."""
        return re.findall(r"\w+", query.lower())

    @staticmethod
    def _fts_query(query: str) -> str | None:
        tokens = MemoryStore._fts_phrases(query)
        if not tokens:
            return None
        return " OR ".join(f'"{t}"' for t in tokens)

    def _fts_cache(self) -> dict[Any, Any]:
        """A cache for values that depend only on the memories table and its FTS index (row
        sizes, term counts, row masks). Every change to a memories row rewrites its FTS entry
        (the triggers fire on any UPDATE), and every write to the FTS index rewrites the index's
        structure record, so the cache is emptied when that record or the averages record
        changes. Writes elsewhere (vectors, review flags, the audit) keep it. Inside a write unit
        nothing is kept (the FTS index flushes at commit). Caller holds the lock and passes the
        returned dict to the helpers for one query."""
        if self._tx_depth > 0 or self._conn.in_transaction:
            return {}
        key = tuple(
            bytes(r[0] or b"")
            for r in self._conn.execute("SELECT block FROM memories_fts_data WHERE id IN (1, 10) ORDER BY id")
        )
        if key != self._fts_cache_key:
            self._fts_cache_data = {}
            self._fts_cache_key = key
        return self._fts_cache_data

    def _fts_index_totals(self, cache: dict[Any, Any]) -> tuple[int, float] | None:
        """(rows, average row length in tokens) of the whole FTS index, as FTS5's bm25 reads
        them (the averages record), or None when the record cannot be read. Used only to
        recover term counts from bm25 (see _phrase_tf)."""
        if "fts-index" not in cache:
            totals = None
            row = self._conn.execute("SELECT block FROM memories_fts_data WHERE id = 1").fetchone()
            if row is not None and row[0]:
                values = _fts_varints(bytes(row[0]))
                if len(values) >= 2 and values[0] > 0:
                    totals = (values[0], sum(values[1:]) / values[0])
            cache["fts-index"] = totals
        return cache["fts-index"]

    def _fts_sizes(self, cache: dict[Any, Any]) -> tuple[np.ndarray, np.ndarray]:
        """(sizes, present): each row's length in tokens over all FTS columns, and whether it
        has an FTS row, both indexed by rowid."""
        hit = cache.get("fts-sizes")
        if hit is None:
            top = int(self._conn.execute(
                "SELECT MAX(COALESCE((SELECT MAX(rowid) FROM memories), 0), "
                "COALESCE((SELECT MAX(id) FROM memories_fts_docsize), 0))"
            ).fetchone()[0])
            sizes = np.zeros(top + 1, dtype=np.float64)
            present = np.zeros(top + 1, dtype=bool)
            ids_text, hex_text, n_rows = self._conn.execute(
                "SELECT group_concat(id), group_concat(hex(sz), ''), COUNT(*) FROM "
                "(SELECT id, sz FROM memories_fts_docsize ORDER BY id)"
            ).fetchone()
            if n_rows:
                rowids = np.array(ids_text.split(","), dtype=np.int64)
                present[rowids] = True
                data = np.frombuffer(bytes.fromhex(hex_text or ""), dtype=np.uint8)
                if data.size == 3 * n_rows and (data.size == 0 or int(data.max()) < 0x80):
                    # Three columns, each under 128 tokens: one varint byte per column.
                    sizes[rowids] = data.reshape(-1, 3).astype(np.int64).sum(axis=1)
                else:
                    for rowid, size in self._conn.execute("SELECT id, sz FROM memories_fts_docsize"):
                        sizes[int(rowid)] = _fts_row_tokens(size)
            hit = cache["fts-sizes"] = (sizes, present)
        return hit

    def _rowid_mask(
        self, cache: dict[Any, Any], where_sql: str, params: Sequence[Any], length: int
    ) -> np.ndarray:
        """A mask over rowids 0 to length - 1 that is False exactly for the rows that
        fail `where_sql` (alias m); rowids with no row stay True, so combine it with `present`.
        SQL lists the failing rows, usually few (hidden, forgotten or replaced)."""
        key = ("rowid-mask", where_sql, tuple(params), length)
        mask = cache.get(key)
        if mask is None:
            mask = np.ones(length, dtype=bool)
            failing = [
                r[0]
                for r in self._conn.execute(
                    f"SELECT m.rowid FROM memories m WHERE (CASE WHEN {where_sql} THEN 0 ELSE 1 END) = 1",
                    tuple(params),
                )
            ]
            failing = [r for r in failing if r < length]
            if failing:
                mask[np.array(failing, dtype=np.int64)] = False
            cache[key] = mask
        return mask

    def _phrase_counts(self, phrase: str, rowids: list[int]) -> dict[int, int]:
        """How often the phrase occurs in each given row (all columns), counted from FTS5's
        highlight markers. The slow, exact fallback of _phrase_tf."""
        out: dict[int, int] = {}
        mark = "\x01"
        for start in range(0, len(rowids), 500):
            chunk = rowids[start : start + 500]
            marks = ",".join("?" * len(chunk))
            for r in self._conn.execute(
                "SELECT memories_fts.rowid, highlight(memories_fts, 0, char(1), char(2)), "
                "highlight(memories_fts, 1, char(1), char(2)), "
                "highlight(memories_fts, 2, char(1), char(2)), m.content, m.subject, m.tags "
                "FROM memories_fts JOIN memories m ON m.rowid = memories_fts.rowid "
                f"WHERE memories_fts MATCH ? AND memories_fts.rowid IN ({marks})",
                (f'"{phrase}"', *chunk),
            ):
                marked = sum((v or "").count(mark) for v in r[1:4])
                plain = sum((v or "").count(mark) for v in r[4:7])
                out[int(r[0])] = marked - plain
        return out

    # At most this many phrases keep their term counts cached.
    _PHRASE_CACHE_MAX = 256

    def _phrase_tf(self, cache: dict[Any, Any], phrase: str) -> tuple[np.ndarray, np.ndarray]:
        """(rowids, counts): every row of the whole index that holds the phrase, in rowid
        order, with how often it holds it. The count is recovered from SQLite's own bm25 for the
        one phrase (the formula solved for the count, with the whole-index statistics it used);
        when a count does not come out whole, the phrase is counted again with highlight().
        Either way the count is a property of the row alone."""
        store = cache.setdefault("phrase-tf", {})
        hit = store.get(phrase)
        if hit is not None:
            return hit
        ids_text, ranks_text, n = self._conn.execute(
            "SELECT group_concat(r), group_concat(s), COUNT(*) FROM (SELECT rowid AS r, "
            "bm25(memories_fts) AS s FROM memories_fts WHERE memories_fts MATCH ? ORDER BY rowid)",
            (f'"{phrase}"',),
        ).fetchone()
        if not n:
            hit = (np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float64))
        else:
            rowids = np.array(ids_text.split(","), dtype=np.int64)
            ranks = np.array(ranks_text.split(","), dtype=np.float64)
            counts = None
            totals = self._fts_index_totals(cache)
            sizes = self._fts_sizes(cache)[0]
            if totals is not None and rowids.size == ranks.size and int(rowids.max()) < sizes.shape[0]:
                g_idf = _bm25_idf(totals[0], int(n))
                s = -ranks / g_idf
                norm = _BM25_K1 * (1 - _BM25_B + _BM25_B * sizes[rowids] / totals[1])
                denom = _BM25_K1 + 1.0 - s
                with np.errstate(divide="ignore", invalid="ignore"):
                    f = s * norm / denom
                whole = np.rint(f)
                if bool(np.all((s > 0) & (denom > 0) & (whole >= 1) & (np.abs(f - whole) <= 1e-4 * whole))):
                    counts = whole
            if counts is None:
                found = self._phrase_counts(phrase, rowids.tolist())
                counts = np.array([found.get(int(r), 0) for r in rowids], dtype=np.float64)
            hit = (rowids, counts)
        if len(store) >= self._PHRASE_CACHE_MAX:
            store.clear()
        store[phrase] = hit
        return hit

    def _keyword_ranked(
        self,
        phrases: list[str],
        where_sql: str,
        where_params: Sequence[Any],
        visible_sql: str,
        visible_params: Sequence[Any],
        k: int,
    ) -> list[str]:
        """Keyword hits for a viewer who may not see every row: ids best first, at most k.

        The score is FTS5's bm25 (same tokenizer, same phrases, k1 1.2, b 0.75, the same idf
        with its floor), but its statistics (row count, average row length, and how many rows
        hold each phrase) are counted over the rows the viewer may see, in every state, not over
        the whole index. So a viewer gets exactly the ranking it would get if the rows it may not
        see did not exist; SQLite's bm25() counts them. `where_sql` (alias m) picks the rows
        that may be returned (state, visibility and filters). Ties go to the older row (lower
        rowid). Term counts come from _phrase_tf."""
        cache = self._fts_cache()
        sizes, present = self._fts_sizes(cache)
        length = sizes.shape[0]
        visible = self._rowid_mask(cache, f"1 = 1{visible_sql}", visible_params, length) & present
        n_rows = int(np.count_nonzero(visible))
        n_tokens = float(sizes[visible].sum())
        if n_rows == 0 or n_tokens == 0:
            return []
        avgdl = n_tokens / n_rows
        # A filter on entity links reads another table, which the FTS cache does not follow.
        wanted_cache = self._stats_cache() if "memory_entities" in where_sql else cache
        wanted = self._rowid_mask(wanted_cache, where_sql, where_params, length)
        total = np.zeros(sizes.shape[0], dtype=np.float64)
        matched = np.zeros(sizes.shape[0], dtype=bool)
        terms: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for phrase in dict.fromkeys(phrases):
            rowids, counts = self._phrase_tf(cache, phrase)
            if rowids.size and int(rowids[-1]) >= length:
                # A row committed by another process after the sizes were read: not part of
                # this snapshot (the next call sees it, as the FTS records changed).
                inside = rowids < length
                rowids, counts = rowids[inside], counts[inside]
            if not rowids.size:
                continue
            seen = int(np.count_nonzero(visible[rowids]))
            keep = wanted[rowids]
            rows, f = rowids[keep], counts[keep]
            if rows.size:
                idf = _bm25_idf(n_rows, seen)
                dl = sizes[rows]
                terms[phrase] = (rows, idf * ((f * (_BM25_K1 + 1.0)) / (f + _BM25_K1 * (1 - _BM25_B + _BM25_B * dl / avgdl))))
        for phrase in phrases:  # every phrase, repeats too, in query order, as bm25() sums them
            if phrase in terms:
                rows, part = terms[phrase]
                total[rows] += part
                matched[rows] = True
        cand = np.flatnonzero(matched)
        if cand.size == 0:
            return []
        order = cand[np.lexsort((cand, -total[cand]))][:k]
        top = [int(r) for r in order]
        marks = ",".join("?" * len(top))
        ids = dict(self._conn.execute(f"SELECT rowid, id FROM memories WHERE rowid IN ({marks})", top).fetchall())
        return [ids[r] for r in top if r in ids]

    @_locked
    def decisions(
        self,
        subject: str | None = None,
        since: str | None = None,
        limit: int = 50,
        only_owner_words: bool = False,
        viewer: str | None = None,
        client_id: str = "fleet",
    ) -> list[dict[str, Any]]:
        limit = max(1, min(limit, 200))
        visible_sql, visible_params = self._visible_clause(viewer, client_id)
        clauses = [
            "forgotten_at IS NULL",
            "superseded_by IS NULL",
            "kind IN ('decision', 'rule')",
            "note = 0",
        ]
        if only_owner_words:
            clauses.append("provenance = 'owner_words'")
        params: list[Any] = []
        if subject:
            clauses.append("LOWER(subject) = LOWER(?)")
            params.append(subject)
        if since:
            clauses.append("created_at >= ?")
            params.append(since)
        where = " AND ".join(clauses)
        rows = self._conn.execute(
            f"""
            SELECT * FROM memories m
            WHERE {where}{visible_sql}
            ORDER BY created_at DESC, rowid ASC
            LIMIT ?
            """,
            (*params, *visible_params, limit),
        ).fetchall()
        return [self._row_to_dict(r) for r in rows]

    @_locked
    def history(
        self, memory_id: str, viewer: str | None = None, client_id: str = "fleet"
    ) -> list[dict[str, Any]]:
        row = self._conn.execute("SELECT * FROM memories WHERE id = ?", (memory_id,)).fetchone()
        if not row or not self._can_view(row, viewer, client_id):
            raise ValueError(f"Memory not found: {memory_id}")

        # Walk forward to the head (cycle guard), then walk back over every predecessor.
        head = row
        seen_fwd: set[str] = {row["id"]}
        while head["superseded_by"]:
            nxt = self._conn.execute(
                "SELECT * FROM memories WHERE id = ?", (head["superseded_by"],)
            ).fetchone()
            if nxt is None or nxt["id"] in seen_fwd:
                break
            seen_fwd.add(nxt["id"])
            head = nxt

        found: list[tuple[int, sqlite3.Row]] = [(0, head)]
        visited: set[str] = {head["id"]}
        frontier = [head]
        depth = 0
        while frontier:
            depth += 1
            level: list[sqlite3.Row] = []
            for node in frontier:
                for prev in self._conn.execute(
                    "SELECT rowid AS _rid, * FROM memories WHERE superseded_by = ?",
                    (node["id"],),
                ).fetchall():
                    if prev["id"] in visited:
                        continue
                    visited.add(prev["id"])
                    level.append(prev)
                    found.append((depth, prev))
            frontier = level
        rids = {
            r["id"]: r["rowid"]
            for r in self._conn.execute(
                "SELECT id, rowid FROM memories WHERE id IN (%s)" % ",".join("?" * len(visited)),
                list(visited),
            ).fetchall()
        }
        found.sort(key=lambda t: (-t[0], t[1]["created_at"], rids.get(t[1]["id"], 0)))

        viewable: dict[str, bool] = {}

        def can_view(r: sqlite3.Row) -> bool:
            if r["id"] not in viewable:
                viewable[r["id"]] = self._can_view(r, viewer, client_id)
            return viewable[r["id"]]

        from recallkeeper_mcp.client_policy import owner_level

        # Which token wrote each row (R3-b) is shown only to an owner-level token used by a
        # privileged viewer (sensitivity.PRIVILEGED_VIEWERS).
        show_writer = resolve_viewer(viewer).bot in PRIVILEGED_VIEWERS and owner_level(client_id)
        chain: list[dict[str, Any]] = []
        for _depth, r in found:
            if not can_view(r):
                continue
            item = self._row_to_dict(r)
            if show_writer:
                item["written_by"] = r["written_by"]
            succ_id = r["superseded_by"]
            succ_ok = False
            if succ_id:
                succ = self._conn.execute(
                    "SELECT * FROM memories WHERE id = ?", (succ_id,)
                ).fetchone()
                succ_ok = succ is not None and can_view(succ)
            item["superseded_by"] = succ_id if succ_ok else None
            chain.append(item)
        return chain

    def _database_size_bytes(self) -> int:
        total = 0
        for path in (
            self.db_path,
            Path(f"{self.db_path}-wal"),
            Path(f"{self.db_path}-shm"),
        ):
            if path.is_file():
                total += path.stat().st_size
        return total

    @_locked
    def unregistered_author_count(self) -> int:
        """How many distinct authors have rows here but no bot id in this install's registry.

        Above zero on a database that predates its profile: the bots that wrote those rows
        are rejected as unknown until the profile lists them. Only a count leaves the store.
        """
        from recallkeeper_mcp.bots import canonical_bot

        rows = self._conn.execute("SELECT DISTINCT source_bot FROM memories").fetchall()
        return sum(1 for r in rows if canonical_bot(r["source_bot"]) is None)

    @_locked
    def stats(self, viewer: str | None = None, client_id: str = "fleet") -> dict[str, Any]:
        """Store counts. The fleet token sees every row; any other client only counts the
        memories, entity links, review flags and ingest_log rows it may see."""
        from recallkeeper_mcp.audit import review_counts

        visible_sql, visible_params = self._report_clause(viewer, client_id)
        active = "FROM memories m WHERE m.forgotten_at IS NULL" + visible_sql
        by_kind = {
            row["kind"]: row["n"]
            for row in self._conn.execute(
                "SELECT CASE WHEN m.note = 1 THEN 'note' ELSE m.kind END AS kind, COUNT(*) AS n "
                f"{active} GROUP BY 1",
                visible_params,
            )
        }
        by_bot = {
            row["source_bot"]: row["n"]
            for row in self._conn.execute(
                f"SELECT m.source_bot, COUNT(*) AS n {active} GROUP BY m.source_bot",
                visible_params,
            )
        }
        links_sql = "SELECT COUNT(*) FROM memory_entities me"
        # ingest_log rows count only when their memory still exists and is visible.
        ingested_sql = "SELECT l.outcome, COUNT(*) FROM ingest_log l"
        if client_id != "fleet":
            links_sql += " JOIN memories m ON m.id = me.memory_id WHERE 1 = 1" + visible_sql
            ingested_sql += " JOIN memories m ON m.id = l.memory_id WHERE 1 = 1" + visible_sql
        ingested_sql += " GROUP BY l.outcome"
        # The file size counts every row, so only the fleet token is told it.
        db_size = self._database_size_bytes() if client_id == "fleet" else None
        return {
            "by_kind": by_kind,
            "by_bot": by_bot,
            "db_size_bytes": db_size,
            "embedding_model": self.embeddings.model_name,
            "embeddings_enabled": self.embeddings.enabled,
            # Rows the backfill would still embed (not forgotten, no vector), scoped like
            # the other counts: every row for the fleet token, visible rows otherwise.
            "embeddings_missing": self._count_missing_embeddings(visible_sql, visible_params),
            "by_sensitivity": {
                row[0]: row[1]
                for row in self._conn.execute(
                    f"SELECT m.sensitivity, COUNT(*) {active} GROUP BY m.sensitivity",
                    visible_params,
                )
            },
            "by_provenance": {
                row["provenance"]: row["n"]
                for row in self._conn.execute(
                    f"SELECT m.provenance, COUNT(*) AS n {active} GROUP BY m.provenance",
                    visible_params,
                )
            },
            "pending_review": review_counts(self, viewer, client_id),
            "ingested": {
                row[0]: row[1] for row in self._conn.execute(ingested_sql, visible_params)
            },
            "valid_bots": valid_ids(),
            "entities": self._conn.execute("SELECT COUNT(*) FROM entities").fetchone()[0],
            "entity_links": self._conn.execute(links_sql, visible_params).fetchone()[0],
            "owner_effort": self._owner_effort(viewer, client_id),
        }

    def _owner_effort(self, viewer: str | None, client_id: str, now: datetime | None = None) -> dict[str, Any]:
        """How much the owner had to do, and what Recallkeeper did on its own, over 7 days (R3-b).
        Counts only, with the visibility of the other stats counts: every row for the fleet
        token; for any other client only flags and receipts whose memories it may see, and only
        its own feedback."""
        from datetime import timedelta

        from recallkeeper_mcp.audit import _row_visible
        from recallkeeper_mcp.cards import review_cards
        from recallkeeper_mcp.receipts import _receipt_visible
        from recallkeeper_mcp.summaries import SUMMARY_ROW_SQL

        since = ((now or datetime.now(timezone.utc)) - timedelta(days=7)).replace(microsecond=0).isoformat()
        fleet = client_id == "fleet"
        answered = 0
        for r in self._conn.execute(
            "SELECT * FROM pending_review WHERE status IN ('resolved', 'dismissed') "
            "AND resolved_at >= ? AND COALESCE(resolved_by, '') != 'system'",
            (since,),
        ):
            if fleet or _row_visible(self, r, viewer, client_id):
                answered += 1
        pending = review_cards(self, limit=1, viewer=viewer, client_id=client_id, with_last_run=False)["pending_cards"]
        auto_kinds = ("summary_built", "card_auto_closed", "entity_added", "alias_added", "owner_update")
        auto = {k: 0 for k in auto_kinds}

        for r in self._conn.execute(
            # An undone change no longer counts as a change Recallkeeper made on its own.
            f"SELECT kind, memory_ids FROM auto_changes WHERE created_at >= ? AND undone_at IS NULL "
            f"AND kind IN ({','.join('?' * len(auto_kinds))})",
            (since, *auto_kinds),
        ):
            if fleet or _receipt_visible(self, json.loads(r["memory_ids"]), viewer, client_id):
                auto[r["kind"]] += 1
        fb_sql = "SELECT rating, COUNT(*) FROM feedback WHERE created_at >= ?"
        fb_params: list[Any] = [since]
        if not fleet:
            fb_sql += " AND written_by = ?"
            fb_params.append(client_id)
        feedback = {"right": 0, "wrong": 0, "unclear": 0}
        for rating, n in self._conn.execute(fb_sql + " GROUP BY rating", fb_params):
            feedback[rating] = int(n)
        visible_sql, visible_params = self._report_clause(viewer, client_id)
        summaries = self._conn.execute(
            f"SELECT COUNT(*) FROM memories m WHERE m.forgotten_at IS NULL AND m.superseded_by IS NULL "
            f"AND {SUMMARY_ROW_SQL}{visible_sql}",
            visible_params,
        ).fetchone()[0]
        return {
            "cards_answered_7d": answered,
            "cards_pending": pending,
            "auto_closed_7d": auto["card_auto_closed"],
            "automatic_changes_7d": sum(auto.values()),
            "feedback_7d": feedback,
            "summaries_active": int(summaries),
        }

    _MISSING_VECTOR_SQL = (
        "m.forgotten_at IS NULL AND NOT EXISTS "
        "(SELECT 1 FROM memory_embeddings e WHERE e.memory_id = m.id)"
    )

    @_locked
    def _count_missing_embeddings(
        self, visible_sql: str = "", visible_params: Sequence[Any] = ()
    ) -> int:
        """Rows that are not forgotten and have no vector (visible_sql: leading AND, alias m)."""
        return int(
            self._conn.execute(
                f"SELECT COUNT(*) FROM memories m WHERE {self._MISSING_VECTOR_SQL}{visible_sql}",
                tuple(visible_params),
            ).fetchone()[0]
        )

    def backfill_embeddings(
        self,
        limit: int | None = None,
        *,
        batch_size: int = 8,
        stop: threading.Event | None = None,
    ) -> dict[str, Any]:
        """Embed rows that are not forgotten and have no vector yet (newest first).

        Rows written while embeddings were disabled get their vector here. The ids and text
        are read under the store lock. Each text is then embedded on its own WITHOUT the store
        lock, so the model's lock is free between texts and a tool call waits for at most one
        text; between texts the backfill checks `stop` and gives way to a tool call that is
        embedding. Every `batch_size` vectors are written in one short write transaction that
        only inserts while the row still exists and is not forgotten (`INSERT OR IGNORE`), so a
        purge or forget in between is skipped and a second run changes nothing. Returns counts:
        `candidates` selected, `stored`, `skipped` (gone, forgotten or already embedded
        meanwhile), `failed` (the model rejected the text) and `remaining` rows without a
        vector afterwards.
        """
        out: dict[str, Any] = {
            "enabled": bool(self.embeddings.enabled),
            "candidates": 0,
            "stored": 0,
            "skipped": 0,
            "failed": 0,
            "remaining": None,
        }
        if limit is not None and int(limit) <= 0:
            limit = None
        batch_size = max(1, int(batch_size))
        with self._write_lock:
            if self._closed:
                return out
            if not self.embeddings.enabled:
                out["remaining"] = self._count_missing_embeddings()
                return out
            sql = (
                f"SELECT m.id, m.content FROM memories m WHERE {self._MISSING_VECTOR_SQL} "
                "ORDER BY m.created_at DESC, m.id"
            )
            args: tuple[Any, ...] = ()
            if limit is not None:
                sql += " LIMIT ?"
                args = (int(limit),)
            todo = [(r[0], r[1]) for r in self._conn.execute(sql, args).fetchall()]
        out["candidates"] = len(todo)

        def stopped() -> bool:
            return self._closed or (stop is not None and stop.is_set())

        pending: list[tuple[str, Any]] = []

        def flush() -> bool:
            with self._write_lock:
                if self._closed:
                    return False
                with self._write_transaction():
                    for mid, vec in pending:
                        if self._store_vector(mid, vec, only_if_present=True):
                            out["stored"] += 1
                        else:
                            out["skipped"] += 1
            pending.clear()
            return True

        for mid, text in todo:
            if stopped():
                break
            self._yield_to_foreground(stop)
            if stopped() or not self.embeddings.enabled:
                break
            try:
                vectors = self.embeddings.embed([text])
            except Exception:
                log.warning("Embedding memory %s for the backfill failed", mid)
                out["failed"] += 1
                continue
            if len(vectors) != 1:
                out["failed"] += 1
                continue
            self._note_model_dim(vectors[0])
            pending.append((mid, vectors[0]))
            if len(pending) >= batch_size and not flush():
                break
        if pending and not self._closed:
            flush()
        with self._write_lock:
            if not self._closed:
                out["remaining"] = self._count_missing_embeddings()
        return out

    def _yield_to_foreground(self, stop: threading.Event | None, max_wait: float = 30.0) -> None:
        """Between backfill texts: let a tool call that waits for the model go first."""
        time.sleep(0.001)  # a thread blocked on the embedding lock takes it now
        deadline = time.monotonic() + max_wait
        while self._fg_embeds > 0 and time.monotonic() < deadline:
            if stop is not None:
                if stop.wait(0.005):
                    return
            else:
                time.sleep(0.005)

    def start_embedding_maintenance(
        self,
        allow_download: bool,
        *,
        retry_initial: float = 30.0,
        retry_max: float = 900.0,
        backfill_interval: float = 300.0,
    ) -> bool:
        """Start the background embedding thread (a daemon). False if one is already running.

        While embeddings are disabled it calls `embeddings.try_load(allow_download)`, at once
        and then with a backoff from `retry_initial` doubling up to `retry_max` seconds. Once
        they are enabled it runs `backfill_embeddings` at once and then every
        `backfill_interval` seconds. It takes the store lock only for database work and never
        holds it while loading the model or embedding. `close()` stops it.
        """
        with self._write_lock:
            if self._closed:
                raise RuntimeError("The store is closed")
            current = self._maint_thread
            if current is not None and current.is_alive():
                return False
            stop = threading.Event()
            self._maint_stop = stop
            thread = threading.Thread(
                target=self._embedding_maintenance_loop,
                args=(stop, bool(allow_download), float(retry_initial), float(retry_max),
                      float(backfill_interval)),
                name="recallkeeper-embedding-maintenance",
                daemon=True,
            )
            self._maint_thread = thread
            thread.start()
        return True

    def stop_embedding_maintenance(self, timeout: float | None = None) -> bool:
        """Stop the background embedding thread. True when it is no longer running.

        Waits up to `timeout` seconds (default `maintenance_join_timeout`). A caller that
        holds the store lock does not wait (the thread may be waiting for that lock); the
        thread then exits at its next check.
        """
        self._maint_stop.set()
        thread = self._maint_thread
        if thread is None:
            return True
        if thread is threading.current_thread():
            return False
        owns_lock = getattr(self._write_lock, "_is_owned", lambda: False)()
        wait = 0.0 if owns_lock else (self.maintenance_join_timeout if timeout is None else timeout)
        thread.join(max(0.0, wait))
        if thread.is_alive():
            if not owns_lock:
                log.warning("Embedding maintenance thread did not stop within %.1f s", wait)
            return False
        if self._maint_thread is thread:
            self._maint_thread = None
        return True

    def _embedding_maintenance_loop(
        self,
        stop: threading.Event,
        allow_download: bool,
        retry_initial: float,
        retry_max: float,
        interval: float,
    ) -> None:
        delay = retry_initial
        while not stop.is_set() and not self._closed:
            if not self.embeddings.enabled:
                try_load = getattr(self.embeddings, "try_load", None)
                try:
                    ok = bool(try_load(allow_download)) if try_load is not None else False
                except Exception:
                    log.exception("Embedding model load failed")
                    ok = False
                if stop.is_set():
                    break
                if not ok:
                    log.info(
                        "Embeddings still disabled (%s); next try in %.0f s",
                        getattr(self.embeddings, "last_error", None),
                        delay,
                    )
                    stop.wait(delay)
                    delay = min(delay * 2, retry_max)
                    continue
                delay = retry_initial
                log.info("Embeddings enabled by the background loader; backfilling vectors")
            try:
                result = self.backfill_embeddings(stop=stop)
                if result["stored"] or result["failed"]:
                    log.info(
                        "Embedding backfill: stored %d, skipped %d, failed %d, remaining %s",
                        result["stored"],
                        result["skipped"],
                        result["failed"],
                        result["remaining"],
                    )
            except Exception:
                if stop.is_set() or self._closed:
                    break
                log.exception("Embedding backfill failed")
            stop.wait(interval)

    @_locked
    def export_jsonl(self) -> list[str]:
        from recallkeeper_mcp.jsonl_io import export_lines

        return export_lines(self)

    @_locked
    def import_jsonl_line(self, obj: dict[str, Any]) -> str | None:
        from recallkeeper_mcp.jsonl_io import import_record

        return import_record(self, obj)

    @_locked
    def import_markdown_bullets(self, text: str, defaults: dict[str, Any]) -> list[str]:
        ids: list[str] = []
        for line in text.splitlines():
            stripped = line.strip()
            if not stripped.startswith(("-", "*")):
                continue
            content = stripped.lstrip("-*").strip()
            if not content:
                continue
            ids.append(
                self.remember(
                    content=content,
                    kind=str(defaults.get("kind", "fact")),
                    source_bot=str(defaults.get("source_bot", "import")),
                    tags=defaults.get("tags"),
                    subject=defaults.get("subject"),
                    created_at=defaults.get("created_at"),
                    provenance="imported",
                    enforce=False,
                )
            )
        return ids

    def backup_to(self, dest: Path) -> None:
        dest.parent.mkdir(parents=True, exist_ok=True)
        with self._write_lock:
            if self._conn.in_transaction:
                raise RuntimeError("Cannot back up while a write transaction is open")
            fd = os.open(str(dest), os.O_RDWR | os.O_CREAT, 0o600)
            os.close(fd)
            bck = sqlite3.connect(str(dest))
            try:
                self._conn.backup(bck)
            finally:
                bck.close()
            os.chmod(dest, 0o600)
