from __future__ import annotations

import dataclasses
import json
import logging
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from recallkeeper_mcp import dblock, dbguard
from recallkeeper_mcp.bots import author_match_slugs, require_bot
from recallkeeper_mcp.config import RecallFloor
from recallkeeper_mcp.dates import (
    normalize_created_at,
    parse_created_at,
    parse_iso_date,
    resolve_event_date,
)
from recallkeeper_mcp.embeddings import EmbeddingService, pack_vector
from recallkeeper_mcp.entities import (
    EntityMatcher,
    entities_of,
    link_memory,
    memory_haystack,
    require_entities,
)
from recallkeeper_mcp.kinds import parse_kind
from recallkeeper_mcp.migrations import SchemaVersionError, apply_migrations, schema_status
from recallkeeper_mcp.provenance import GOVERNED_KINDS, decide_kind
from recallkeeper_mcp.rejections import RejectedValueError
from recallkeeper_mcp.scopes import (
    ScopeError,
    WriteScope,
    call_scope,
    current_call_scope,
    row_get,
    visibility_now,
)
from recallkeeper_mcp.secrets_guard import check_no_secrets
from recallkeeper_mcp.sensitivity import (
    classify,
    parse_sensitivity,
    privileged_listing,
    rank,
    resolve_viewer,
)
from recallkeeper_mcp.site_profile import current_profile
from recallkeeper_mcp.store_bubbles import StoreBubblesMixin
from recallkeeper_mcp.store_fts import (
    RECALL_COMMON_WORDS,
    TEXT_MATCH_CHARS,
    StoreFtsMixin,
    _BOT_NAME_WORDS,
    _floor_words,
    _fts_row_tokens,
    _fts_varints,
)
from recallkeeper_mcp.store_locks import (
    _locked,
    _read_locked,
    content_hash,
    normalize_content,
    parse_tags,
    utc_now_iso,
)
from recallkeeper_mcp.store_maintenance import StoreMaintenanceMixin
from recallkeeper_mcp.store_search import StoreSearchMixin
from recallkeeper_mcp.vector_index import VectorIndex, VectorSnapshot
from recallkeeper_mcp.visibility import FLEET_CLIENT_ID, VisibilityScope, scope_for

log = logging.getLogger(__name__)

__all__ = [
    "MemoryStore",
    "FUTURE_CREATED_AT_SLACK",
    "RECALL_COMMON_WORDS",
    "TEXT_MATCH_CHARS",
    "_AUTHORITY_SQL",
    "_BOT_NAME_WORDS",
    "_authority",
    "_floor_words",
    "_fts_row_tokens",
    "_fts_varints",
    "_locked",
    "_read_locked",
    "content_hash",
    "normalize_content",
    "parse_tags",
    "utc_now_iso",
]

_SINGLETON_PROJECT_TAGS = ("goal", "next-step")

# How far ahead of the server clock a sent created_at may be before it is replaced by the
# write time. A day covers a date-only value from a client east of UTC (read as UTC midnight).
FUTURE_CREATED_AT_SLACK = timedelta(days=1)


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


def _policy_principal(client_id: str) -> str | None:
    from recallkeeper_mcp.client_policy import get_policy

    try:
        val = getattr(get_policy(client_id), "principal", None)
    except Exception:  # noqa: BLE001 - unconfigured policy defaults to None
        return None
    return val if isinstance(val, str) and val.strip() else None


class MemoryStore(StoreSearchMixin, StoreBubblesMixin, StoreFtsMixin, StoreMaintenanceMixin):
    """The memory database with concurrent WAL readers and one serialized writer.

    Threads: `_write_lock` (`RLock`) guards the primary read-write connection, write
    transactions, and schema mutations. Read methods run inside `_read_scope()`, which checks
    out a pooled `?mode=ro` WAL connection (`PRAGMA query_only=ON`) so reads overlap with each
    other and proceed while a writer computes embeddings or commits. `_index_lock` guards
    mutations, `refresh()`, and `snapshot()` on the copy-on-write `VectorIndex`; queries run
    lock-free against immutable `VectorSnapshot` views. `exclusive()` is a fair barrier that
    waits for active readers to drain and blocks new readers until it exits. Lock order:
    `_write_lock` first, then `_index_lock` or the embedding model's lock, never the reverse.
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
        is_memory = str(db_path) == ":memory:"
        if not is_memory:
            dbguard.check_database(db_path, allow_create=allow_create)
            # Read-only check before anything is opened or written. Never open a newer
            # schema read-write (R3-d1), even when migrate=True.
            status = schema_status(db_path)
            if status.exists and (status.unknown or (not migrate and not status.ok)):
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
        self._closing = False
        self._busy_timeout_ms = int(busy_timeout_ms)
        self._write_lock = threading.RLock()
        self._write_owner: int | None = None
        self._write_depth = 0
        self._index_lock = threading.RLock()
        self._gate_lock = threading.Lock()
        self._gate_cond = threading.Condition(self._gate_lock)
        self._active_readers = 0
        self._exclusive_owner: int | None = None
        self._exclusive_depth = 0
        self._exclusive_waiters = 0
        self._pool_lock = threading.Lock()
        self._read_pool: list[sqlite3.Connection] = []
        self._read_tls = threading.local()
        self._conn_caches_lock = threading.Lock()
        self._conn_caches: dict[int, dict[str, Any]] = {}
        self._primary_conn: Any = None
        self._orig_primary_conn: Any = None
        self._tx_depth = 0
        self._tx_failed = False
        # Vector index plus the index changes of the open write unit, applied after its COMMIT.
        self._index = VectorIndex()
        self._vec_queue: list[tuple[Any, ...]] = []
        self._index_tainted = False
        # Bumped at the end of every outermost write unit (commit or rollback); with
        # PRAGMA data_version it keys the per-connection recall statistics caches.
        self._write_gen = 0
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
        if is_memory:
            self._lock_fd: int | None = None
        else:
            db_path.parent.mkdir(parents=True, exist_ok=True)
            self._lock_fd = dblock.acquire_shared(db_path)
        try:
            conn = sqlite3.connect(str(db_path), check_same_thread=False)
            conn.row_factory = sqlite3.Row
            conn.execute(f"PRAGMA busy_timeout={int(busy_timeout_ms)}")
            self._primary_conn = conn
            self._orig_primary_conn = conn
            self._enable_wal(busy_timeout_ms)
            self._primary_conn.execute("PRAGMA foreign_keys=ON")
            self._init_schema()
        except BaseException:
            self.close()
            raise
        if not is_memory:
            dbguard.write_marker(db_path, schema_status(db_path).db_version)

    @property
    def _conn(self) -> Any:
        """Route concurrent WAL readers to their thread-local connection; writers and test
        connection overrides always use `_primary_conn`."""
        primary = self._primary_conn
        if primary is not self._orig_primary_conn:
            return primary
        if self._write_owner == threading.get_ident():
            return primary
        return getattr(self._read_tls, "conn", None) or primary

    @_conn.setter
    def _conn(self, value: Any) -> None:
        self._primary_conn = value

    def _conn_cache(self) -> dict[str, Any]:
        """Per-connection cache bucket so concurrent WAL readers never share mutable dicts."""
        conn_id = id(self._conn)
        with self._conn_caches_lock:
            return self._conn_caches.setdefault(conn_id, {})

    def _open_read_conn(self) -> sqlite3.Connection:
        uri = self.db_path.resolve().as_uri() + "?mode=ro"
        rconn = sqlite3.connect(uri, uri=True, check_same_thread=False)
        rconn.row_factory = sqlite3.Row
        rconn.execute(f"PRAGMA busy_timeout={int(self._busy_timeout_ms)}")
        rconn.execute("PRAGMA query_only=ON")
        return rconn

    def _close_read_conn(self, rconn: sqlite3.Connection) -> None:
        conn_id = id(rconn)
        with self._conn_caches_lock:
            self._conn_caches.pop(conn_id, None)
        with self._index_lock:
            self._index.drop_connection(conn_id)
        try:
            rconn.close()
        except Exception:  # noqa: BLE001 - best-effort cleanup on close
            log.debug("Closing pooled read connection failed", exc_info=True)

    @contextmanager
    def _hold_write_lock(self) -> Iterator[None]:
        me = threading.get_ident()
        with self._write_lock:
            prev_owner, prev_depth = self._write_owner, self._write_depth
            self._write_owner = me
            self._write_depth += 1
            try:
                yield
            finally:
                self._write_depth = prev_depth
                self._write_owner = prev_owner

    @contextmanager
    def _read_scope(self) -> Iterator[None]:
        """Run a read over a pooled `?mode=ro` WAL connection, or fall back to `_write_lock`
        for the writer/exclusive owner, mocked connections, `:memory:`, or raw uncommitted tx."""
        if getattr(self._read_tls, "conn", None) is not None:
            yield
            return
        me = threading.get_ident()
        if self._write_owner == me:
            yield
            return
        if self._primary_conn is not self._orig_primary_conn or str(self.db_path) == ":memory:":
            with self._hold_write_lock():
                yield
            return
        fallback = False
        with self._gate_cond:
            while self._exclusive_owner is not None or self._exclusive_waiters > 0:
                self._gate_cond.wait()
            if (
                self._closed
                or self._closing
                or self._primary_conn is not self._orig_primary_conn
                or (self._primary_conn.in_transaction and self._write_owner is None)
            ):
                fallback = True
            else:
                self._active_readers += 1
        if fallback:
            with self._hold_write_lock():
                yield
            return
        rconn: sqlite3.Connection | None = None
        try:
            with self._pool_lock:
                if self._read_pool:
                    rconn = self._read_pool.pop()
            if rconn is None:
                rconn = self._open_read_conn()
            self._read_tls.conn = rconn
            yield
        finally:
            self._read_tls.conn = None
            if rconn is not None:
                try:
                    if rconn.in_transaction:
                        rconn.rollback()
                except Exception:
                    self._close_read_conn(rconn)
                    rconn = None
            if rconn is not None:
                with self._pool_lock:
                    if not self._closed and not self._closing and len(self._read_pool) < 8:
                        self._read_pool.append(rconn)
                        rconn = None
                if rconn is not None:
                    self._close_read_conn(rconn)
            with self._gate_cond:
                self._active_readers -= 1
                if self._active_readers == 0:
                    self._gate_cond.notify_all()

    def _enable_wal(self, timeout_ms: int) -> None:
        """Switch to WAL. SQLite does not apply the busy timeout to this switch on a
        fresh file, so retry while another process is doing the same."""
        deadline = time.monotonic() + max(timeout_ms, 1000) / 1000
        while True:
            try:
                self._primary_conn.execute("PRAGMA journal_mode=WAL")
                return
            except sqlite3.OperationalError as exc:
                if "locked" not in str(exc) or time.monotonic() >= deadline:
                    raise
                time.sleep(0.05)

    def close(self) -> None:
        """Stop the embedding maintenance and use count threads, write the pending use counts,
        drain pooled readers, roll back anything open, close connections and drop the file lock.
        Idempotent."""
        if getattr(self._read_tls, "conn", None) is not None:
            raise RuntimeError("Cannot call close() while holding a read connection")
        self.stop_embedding_maintenance()
        self._use_stop.set()
        if not self._closed:
            self.flush_use_counts()
        with self._hold_write_lock():
            if self._closed:
                return
            with self._gate_cond:
                self._closing = True
                while self._active_readers > 0:
                    self._gate_cond.wait()
            self._closed = True
            with self._index_lock:
                self._index.invalidate()
            self._vec_queue = []
            with self._pool_lock:
                pooled, self._read_pool = self._read_pool, []
            for rconn in pooled:
                self._close_read_conn(rconn)
            with self._conn_caches_lock:
                self._conn_caches.clear()
            try:
                conn = getattr(self, "_primary_conn", None)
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

    def checkpoint(self, mode: str = "TRUNCATE") -> tuple[int, int, int]:
        """Run a WAL checkpoint. Returns (busy, log, checkpointed). Never raises."""
        mode = mode.upper()
        if mode not in ("PASSIVE", "FULL", "RESTART", "TRUNCATE"):
            mode = "TRUNCATE"
        try:
            with self._hold_write_lock():
                row = self._primary_conn.execute(f"PRAGMA wal_checkpoint({mode})").fetchone()
            return (int(row[0]), int(row[1]), int(row[2]))
        except Exception:
            log.exception("WAL checkpoint (%s) failed", mode)
            return (1, -1, -1)

    @contextmanager
    def exclusive(self) -> Iterator[MemoryStore]:
        """Hold exclusive access to the store (blocks new readers and waits for active ones).

        Re-entrant on the owning thread. Lock order is always `_write_lock` -> `_gate_cond`
        -> leaf locks (`_index_lock`, `_pool_lock`, etc.). Never wait for the embedding
        model's lock and then enter this.
        """
        if getattr(self._read_tls, "conn", None) is not None:
            raise RuntimeError("Cannot enter exclusive() while holding a read connection")
        me = threading.get_ident()
        with self._hold_write_lock():
            if self._exclusive_owner == me:
                self._exclusive_depth += 1
                try:
                    yield self
                finally:
                    self._exclusive_depth -= 1
                return
            with self._gate_cond:
                self._exclusive_waiters += 1
                try:
                    while self._active_readers > 0:
                        self._gate_cond.wait()
                finally:
                    self._exclusive_waiters -= 1
                self._exclusive_owner = me
                self._exclusive_depth = 1
            try:
                yield self
            finally:
                with self._gate_cond:
                    self._exclusive_depth = 0
                    self._exclusive_owner = None
                    self._gate_cond.notify_all()

    @contextmanager
    def _write_transaction(self, *, touches_memories: bool = True) -> Iterator[None]:
        """One write unit. Same-thread re-entry joins the outer unit.

        `touches_memories=False` is for a unit that writes only tables no read cache depends on
        (feedback, memory_use): it keeps the recall statistics caches (`_write_gen` is not
        bumped). Anything that writes memories, memory_entities or entities must leave it True.

        Only the outermost level runs BEGIN IMMEDIATE, COMMIT and ROLLBACK. An
        exception at any level propagates, and the outermost level rolls back
        everything. The connection is never left inside a transaction. Vector index
        changes queued during the unit are applied atomically with COMMIT under
        `_index_lock` and dropped on a rollback.
        """
        with self._hold_write_lock():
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
            if self._primary_conn.in_transaction:
                log.warning("Connection was left mid-transaction; rolling back before write")
                self._primary_conn.rollback()
            self._tx_depth = 1
            self._tx_failed = False
            self._vec_queue = []
            self._index_tainted = False
            committed = False
            applied_in_commit = False
            try:
                self._primary_conn.execute("BEGIN IMMEDIATE")
                yield
                if self._tx_failed:
                    raise RuntimeError(
                        "An inner write failed and its error was caught; "
                        "the whole write unit was rolled back"
                    )
                with self._index_lock:
                    self._primary_conn.commit()
                    committed = True
                    queue, self._vec_queue = self._vec_queue, []
                    self._apply_vector_queue(queue)
                    applied_in_commit = True
            except BaseException:
                if self._primary_conn.in_transaction:
                    self._primary_conn.rollback()
                raise
            finally:
                queue, self._vec_queue = self._vec_queue, []
                tainted, self._index_tainted = self._index_tainted, False
                self._tx_depth = 0
                self._tx_failed = False
                if touches_memories or not committed:
                    self._write_gen += 1
                if committed and not applied_in_commit:
                    self._apply_vector_queue(queue)
                elif not committed and tainted:
                    # The index read this unit's uncommitted rows: re-read the id list (cheap).
                    with self._index_lock:
                        self._index.mark_stale()

    def _apply_vector_queue(self, queue: list[tuple[Any, ...]]) -> None:
        """Apply a committed unit's vector changes to the index. Never raises."""
        with self._index_lock:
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
        if not bool(np.all(np.isfinite(arr))):
            raise ValueError("Embedding vector must contain only finite values")
        with self._index_lock:
            expected = self._model_dim
            if expected is None and self._index.loaded and len(self._index):
                expected = self._index.dim
        if expected is not None and arr.size != expected:
            raise ValueError(
                f"Embedding vector has {arr.size} dimensions; the model's vectors have {expected}"
            )
        blob = pack_vector(arr)
        if only_if_present:
            cur = self._primary_conn.execute(
                "INSERT OR IGNORE INTO memory_embeddings (memory_id, vector) "
                "SELECT ?, ? WHERE EXISTS "
                "(SELECT 1 FROM memories WHERE id = ? AND forgotten_at IS NULL)",
                (memory_id, blob, memory_id),
            )
        else:
            cur = self._primary_conn.execute(
                "INSERT INTO memory_embeddings (memory_id, vector) VALUES (?, ?)",
                (memory_id, blob),
            )
        if cur.rowcount != 1:
            return False
        self._vec_queue.append(("add", memory_id, arr, cur.lastrowid))
        return True

    def _vector_index(self) -> VectorIndex:
        """The index, brought up to date with the database under `_index_lock`."""
        with self._index_lock:
            if self._index.refresh(self._conn) and self._tx_depth > 0:
                self._index_tainted = True
            return self._index

    def _vector_snapshot(self) -> VectorSnapshot:
        """Refresh the index (tainting if inside an active write unit), then return a snapshot."""
        with self._index_lock:
            if self._write_owner == threading.get_ident() and self._tx_depth > 0:
                if self._index.refresh(self._conn):
                    self._index_tainted = True
            elif not self._conn.in_transaction:
                self._index.refresh(self._conn)
            return self._index.snapshot()

    @property
    def recall_min_cosine(self) -> float:
        """The hard cosine floor of recall (see `recall_floor`)."""
        return self.recall_floor.hard

    def _note_model_dim(self, vector: Any) -> None:
        """Remember the current model's vector dimension (from a vector it just produced)."""
        if vector is None:
            return
        dim = int(np.asarray(vector).reshape(-1).shape[0])
        if dim:
            with self._index_lock:
                if dim != self._model_dim:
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
        cc = self._conn_cache()
        if key != cc.get("stat_key") or self._tx_depth > 0:
            cc["stat_cache"] = {}
            cc["stat_key"] = key
        return cc["stat_cache"]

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
        if str(self.db_path) == ":memory:":
            from recallkeeper_mcp.migrations import _apply_locked

            _apply_locked(self._conn, self.db_path)
        else:
            apply_migrations(self._conn, self.db_path)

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
        principal: str | None = None,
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
                content, kind, source_bot, tags=tags, subject=subject, supersedes_id=supersedes_id,
                created_at=created_at, entities=entities, provenance=provenance, source_ref=source_ref,
                enforce=enforce, event_date=event_date, sensitivity=sensitivity, client_id=client_id,
                vector=vector, written_by=written_by, entity_link_source=entity_link_source,
                near_duplicate=near_duplicate, write_scope=write_scope, principal=principal,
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
        if replaced:
            with self._read_scope():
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
        principal: str | None = None,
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
        explicit_created_at = False
        if created_at is None or created_at == "":
            ts = utc_now_iso()
            event_basis = ts
        else:
            explicit_created_at = True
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
                explicit_created_at = False
        explicit = (
            require_entities(
                self._conn,
                entities,
                can_view=lambda eid: self._can_view_entity(eid, bot, client_id),
            )
            if entities
            else []
        )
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
            "principal": principal if principal is not None else _policy_principal(client_id),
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
                        "SELECT m.id, m.kind, m.note, m.provenance, m.created_at, m.legal_hold FROM memories m "
                        "WHERE m.id != ? AND m.forgotten_at IS NULL AND m.superseded_by IS NULL "
                        "AND m.hidden_by IS NULL AND m.scope = 'project' AND m.scope_key = ? "
                        "AND m.sensitivity = 'normal' AND m.expires_at IS NULL "
                        "AND LOWER(TRIM(COALESCE(m.subject, ''))) = ? "
                        "AND EXISTS (SELECT 1 FROM json_each(m.tags) je WHERE LOWER(CAST(je.value AS TEXT)) = 'goal') "
                        "ORDER BY m.created_at DESC, m.rowid DESC LIMIT 1",
                        (memory_id, where.key, subj_norm),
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
                        ts_dt, prior_dt = datetime.fromisoformat(ts), datetime.fromisoformat(prior["created_at"])
                        # Live writes share 1s resolution (utc_now_iso), so allow >= when omitted; explicit backfills require >.
                        is_newer = ts_dt > prior_dt if explicit_created_at else ts_dt >= prior_dt
                        blocked = (
                            self._conn.execute(
                                "SELECT 1 FROM summary_state WHERE scope = ? AND disabled = 1",
                                (f"goal_keep:{prior['id']}",),
                            ).fetchone()
                            is not None
                        )
                        if can_replace_governed and is_newer and not blocked and not prior["legal_hold"]:
                            self._mark_superseded(prior["id"], memory_id, bot, client_id)
                            write_receipt(
                                self, "goal_superseded",
                                f"A newer project goal in {where.key} replaced the previous active goal. The older goal is kept in history.",
                                memory_ids=[prior["id"], memory_id],
                                ref={"old_id": prior["id"], "new_id": memory_id, "project": where.key},
                                now=utc_now_iso(),
                            )
                            warnings.append(
                                f"superseded prior active goal {prior['id']} in project {where.key!r} (undoable via receipts)"
                            )
                        else:
                            warnings.append(
                                f"project {where.key!r} already has an active goal ({prior['id']}); call supersede if this replaces it"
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
        if row["legal_hold"]:
            raise ValueError(f"Memory {old_id} is under legal hold and cannot be superseded")
        self._conn.execute(
            "UPDATE memories SET superseded_by = ? WHERE id = ? AND superseded_by IS NULL AND legal_hold = 0",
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
        *,
        principal: str | None = None,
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
        use_principal = (
            principal
            if principal is not None
            else (_policy_principal(client_id) or old["principal"])
        )
        with self._write_transaction():
            out = self._remember_detailed_in_tx(
                new_content, use_kind, source_bot, tags=use_tags, subject=use_subject,
                provenance=provenance, source_ref=source_ref, sensitivity=old["sensitivity"],
                supersedes_id=old_id, client_id=client_id, skip_secret_check=True,
                inherit_entities_from=old_id, vector=vector,
                write_scope=WriteScope.from_row(old), principal=use_principal,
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
                "SELECT id, sensitivity, source_bot, content, subject, content_hash, forgotten_at, tags, legal_hold "
                "FROM memories WHERE id = ?",
                (memory_id,),
            ).fetchone()
            if not row or not self._can_view(row, source_bot, client_id):
                raise ValueError(f"Memory not found: {memory_id}")
            if row["legal_hold"]:
                raise ValueError(f"Memory {memory_id} is under legal hold and cannot be deleted")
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

        with self._hold_write_lock():
            prior_secure = self._conn.execute("PRAGMA secure_delete").fetchone()[0]
            self._conn.execute("PRAGMA secure_delete = ON")
            try:
                with self._write_transaction():
                    row = self._conn.execute(
                        "SELECT superseded_by, legal_hold FROM memories WHERE id = ?", (memory_id,)
                    ).fetchone()
                    if row is not None and row["legal_hold"]:
                        raise ValueError(
                            f"Memory {memory_id} is under legal hold and cannot be deleted"
                        )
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
                with self._hold_write_lock():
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
        """Whether any row is private, project, session or expires. Cached per connection until
        the data may have changed (another connection's commit or a write unit on this one)."""
        cacheable = self._tx_depth == 0 and not self._conn.in_transaction
        key: Any = None
        cc: dict[str, Any] | None = None
        if cacheable:
            version = int(self._conn.execute("PRAGMA data_version").fetchone()[0])
            key = (version, self._write_gen)
            cc = self._conn_cache()
            if key == cc.get("scoped_key"):
                return bool(cc["scoped_value"])
        row = self._conn.execute(
            "SELECT EXISTS(SELECT 1 FROM memories WHERE scope IN ('team', 'private', 'project', 'session'))"
            " OR EXISTS(SELECT 1 FROM memories WHERE expires_at IS NOT NULL)"
        ).fetchone()
        value = bool(row[0])
        if cacheable and cc is not None:
            cc["scoped_key"], cc["scoped_value"] = key, value
        return value

    @contextmanager
    def _narrowed_to(self, where: WriteScope | None) -> Iterator[None]:
        """Read in the team, project or session a write goes to, so its duplicate checks see
        the rows of that scope even when the caller set no call scope."""
        if where is None or where.scope not in ("team", "project", "session"):
            yield
            return
        now = current_call_scope()
        project = where.key if where.scope == "project" else now.project
        session = where.key if where.scope == "session" else now.session
        team = where.key if where.scope == "team" else now.team
        with call_scope(project, session, team):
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
        """A project or team write needs a token allowed that scope (the tool checks this first)."""
        if where.scope == "project":
            from recallkeeper_mcp.visibility import _projects_of

            allowed = _projects_of(client_id)
            if allowed is not None and where.key not in allowed:
                raise ScopeError(f"This token may not write to project {where.key!r}.")
        elif where.scope == "team":
            from recallkeeper_mcp.visibility import _teams_of

            allowed_teams = _teams_of(client_id)
            if allowed_teams is not None and where.key not in allowed_teams:
                raise ScopeError(f"This token may not write to team {where.key!r}.")

    @_read_locked
    def count_expired_due(self, now: str | None = None) -> int:
        """Count memories whose expiry has passed without modifying the database."""
        stamp = now or utc_now_iso()
        row = self._conn.execute(
            "SELECT COUNT(*) FROM memories "
            "WHERE forgotten_at IS NULL AND legal_hold = 0 AND expires_at IS NOT NULL AND expires_at <= ?",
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
                "WHERE forgotten_at IS NULL AND legal_hold = 0 AND expires_at IS NOT NULL AND expires_at <= ?",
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
        if viewer.bot not in current_profile().privileged_viewers():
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
                # (R3-d1): take apart the summary that folded it, or the summary itself,
                # and raise any superseded summary that folded it earlier.
                from recallkeeper_mcp.summaries import raise_historical_summaries, unfold

                if row["hidden_by"]:
                    unfold(self, row["hidden_by"], reason="private", now=utc_now_iso())
                self._unfold_if_summary(row, "private")
                raise_historical_summaries(self, [memory_id])
        return {"id": memory_id, "sensitivity": new, "previous": row["sensitivity"], "by": viewer.bot}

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

    @_read_locked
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

    @_read_locked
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

    @_read_locked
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


