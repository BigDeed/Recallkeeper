"""In-memory cosine index over the memory_embeddings table.

The index holds every stored vector as one L2-normalized float32 matrix, so the cosine of a
query against all rows is a single matrix product (`M @ q`) instead of a Python loop.

It only proposes candidate memory ids. Which of them a caller may see, and which pass its
filters, is still decided by SQL in the store (visibility is never read from the index).

Keeping it current:
- It is built lazily from the database on first use, and rebuilt after `invalidate()`.
- `refresh(conn)` compares the table's row count and highest rowid with what the index holds.
  It checks this when `PRAGMA data_version` changed (another connection or process committed)
  and on every call (a write on this same connection that did not go through the store's
  vector helper). Only a mismatch re-reads the id list; ids never change their vector, so only
  the vectors of new ids are loaded. A commit elsewhere that left the table alone costs one
  COUNT query. `mark_stale()` forces that id re-read once.
- The store applies its own inserts and deletes with `add` and `remove` after each commit.
- `prefer_dim(d)` sets the current model's dimension: vectors of another dimension are ignored
  and a full load keeps that dimension even when most stored vectors have another one.

The relevance floor is a pure function of a query's cosine array (`relevance_mask`), so it can
be calibrated offline on real data.

Not thread-safe by itself: the owning MemoryStore guards mutations, `refresh()`, and
`snapshot()` with its index lock. Queries against a returned `VectorSnapshot` are immutable
and lock-free.
"""

from __future__ import annotations

import logging
import sqlite3
import weakref
from collections import Counter
from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np

from recallkeeper_mcp.config import RecallFloor

log = logging.getLogger(__name__)

_SQL_CHUNK = 500


def normalized(vector: Any) -> np.ndarray | None:
    """A 1-D float32 unit vector, a zero vector unchanged, or None for an unusable value."""
    try:
        arr = np.asarray(vector, dtype=np.float32).reshape(-1)
    except (TypeError, ValueError):
        return None
    if arr.size == 0 or not bool(np.all(np.isfinite(arr))):
        return None
    norm = float(np.linalg.norm(arr.astype(np.float64)))
    if norm > 0.0:
        arr = (arr.astype(np.float64) / norm).astype(np.float32)
    return arr.astype(np.float32, copy=False)


def _decode(blob: Any) -> np.ndarray | None:
    if not isinstance(blob, (bytes, bytearray, memoryview)) or len(blob) % 4:
        return None
    return normalized(np.frombuffer(bytes(blob), dtype=np.float32))


# ---- relevance floor (pure functions) -------------------------------------------------------


def z_stats(population: Any, min_rows: int = RecallFloor().min_rows) -> tuple[float, float] | None:
    """(mean, std) of a query's cosines over a population of rows, or None when there are fewer
    than `min_rows` finite values or they are all (nearly) equal, so z is not meaningful."""
    pop = np.asarray(population, dtype=np.float64).reshape(-1)
    pop = pop[np.isfinite(pop)]
    if pop.size < max(2, int(min_rows)):
        return None
    std = float(pop.std())
    if std < 1e-6:
        return None
    return float(pop.mean()), std


def stable_top(values: Any, k: int) -> np.ndarray:
    """Positions of the k largest values, best first, equal values in position order: the
    first k of a stable descending sort, without sorting everything. (argpartition alone picks
    an arbitrary subset of the values tied at the k-th place, and which one depends on the rest
    of the array, so rows a viewer may not see could change it.)"""
    v = np.asarray(values).reshape(-1)
    k = min(int(k), int(v.size))
    if k <= 0:
        return np.zeros(0, dtype=np.int64)
    neg = -v
    if k < v.size:
        kth = np.partition(neg, k - 1)[k - 1]
        cand = np.flatnonzero(neg <= kth)
        return cand[np.argsort(neg[cand], kind="stable")][:k]
    return np.argsort(neg, kind="stable")


def floor_passes(cosines: Any, z: Any, floor: RecallFloor) -> np.ndarray:
    """Which candidates clear the semantic floor, given their cosines and z values.

    `z` is an array aligned with `cosines`, or None when there are no usable statistics (then
    only the hard floor applies). With z: (cos >= hard AND z >= hub_z) OR (cos >= soft AND
    z >= min_z). The hub rule drops a row that is close to every query (high cosine, low z)."""
    cos = np.asarray(cosines, dtype=np.float64).reshape(-1)
    if z is None:
        return cos >= floor.hard
    zz = np.asarray(z, dtype=np.float64).reshape(-1)
    return ((cos >= floor.hard) & (zz >= floor.hub_z)) | ((cos >= floor.soft) & (zz >= floor.min_z))


def relevance_mask(
    cosines: Any, floor: RecallFloor | None = None, population: Any = None
) -> np.ndarray:
    """The semantic floor as one pure function, for calibration.

    `cosines`: one query's cosines for the candidate rows. `population`: that query's cosines
    over every row the caller may see (the z statistics come from it); defaults to `cosines`
    itself, which is right when `cosines` already covers every row. Returns a bool array
    aligned with `cosines`: True where the row passes the floor."""
    floor = floor or RecallFloor()
    cos = np.asarray(cosines, dtype=np.float64).reshape(-1)
    stats = z_stats(cos if population is None else population, floor.min_rows)
    z = None if stats is None else (cos - stats[0]) / stats[1]
    return floor_passes(cos, z, floor)


@dataclass(frozen=True)
class VectorSnapshot:
    """Immutable, lock-free view of a VectorIndex matrix and id maps."""

    dim: int | None
    mat: np.ndarray
    ids_tuple: tuple[str, ...]
    pos_map: dict[str, int]
    generation: int

    def __len__(self) -> int:
        return len(self.ids_tuple)

    def __contains__(self, memory_id: object) -> bool:
        return memory_id in self.pos_map

    def ids(self) -> list[str]:
        return list(self.ids_tuple)

    def id_at(self, position: int) -> str:
        """The memory id at a row position of `scores()` arrays."""
        return self.ids_tuple[position]

    def position(self, memory_id: str) -> int | None:
        """The row position of an id in `scores()` arrays, or None when it is not indexed."""
        return self.pos_map.get(memory_id)

    def comparable(self, qvec: Any) -> bool:
        """Whether a query vector can be scored against this snapshot."""
        q = normalized(qvec)
        return q is not None and (self.dim is None or q.shape[0] == self.dim)

    def _query(self, qvec: Any) -> np.ndarray | None:
        q = normalized(qvec)
        if q is None or self.dim is None or q.shape[0] != self.dim:
            return None
        return q

    def scores(self, qvec: Any) -> np.ndarray | None:
        """Cosine of the query against every indexed row, aligned with `ids()`.

        None when the query cannot be compared (unusable, or another dimension)."""
        q = self._query(qvec)
        if q is None:
            return None if self.dim is not None else np.zeros(0, dtype=np.float32)
        return self.mat @ q

    def ranked(self, qvec: Any) -> tuple[list[str], np.ndarray, np.ndarray] | None:
        """(ids, order, scores): `order` lists row positions best first; `scores[i]` is the
        cosine of row i, whose id is `ids[i]`. None when the query cannot be compared."""
        s = self.scores(qvec)
        if s is None:
            return None
        order = np.argsort(-s, kind="stable")
        return list(self.ids_tuple), order, s

    def top_k(self, qvec: Any, k: int) -> list[tuple[str, float]]:
        """The k best (memory_id, cosine) pairs over the whole snapshot, best first."""
        s = self.scores(qvec)
        n = 0 if s is None else int(s.shape[0])
        if s is None or n == 0 or k <= 0:
            return []
        return [(self.ids_tuple[i], float(s[i])) for i in stable_top(s, k)]

    def cosines(self, qvec: Any, memory_ids: Iterable[str]) -> dict[str, float]:
        """Cosine for each given id that has a usable vector. Ids without one are left out."""
        q = self._query(qvec)
        if q is None:
            return {}
        positions = [(mid, self.pos_map[mid]) for mid in dict.fromkeys(memory_ids) if mid in self.pos_map]
        if not positions:
            return {}
        rows = self.mat[[p for _, p in positions]]
        values = rows @ q
        return {mid: float(v) for (mid, _), v in zip(positions, values)}


class VectorIndex:
    """L2-normalized float32 matrix of stored vectors plus id maps. See the module docstring."""

    def __init__(self) -> None:
        self._reset()
        self._loaded = False
        self._data_version: int | None = None
        self._conn_versions: dict[int, int] = {}
        self._conn_finalizers: dict[int, weakref.finalize[Any, Any]] = {}
        self._warned_dims: set[int] = set()
        self._preferred_dim: int | None = None
        self._force_sync = False
        self.full_loads = 0
        self.syncs = 0
        # Bumped on every change to the rows or their positions (keys position-based caches).
        self.generation = 0

    def _reset(self) -> None:
        self._dim: int | None = None
        self._mat = np.zeros((0, 0), dtype=np.float32)
        self._ids: list[str] = []
        self._pos: dict[str, int] = {}
        # Every id in memory_embeddings with its rowid, including vectors the matrix skipped
        # (wrong dimension or unreadable), so the table fingerprint still matches.
        self._rowids: dict[str, int] = {}
        self._max_rowid = 0
        self._cached_snapshot: VectorSnapshot | None = None
        self._snapshot_shared = False
        self._shared_len = 0
        self._clear_conn_versions()
        self.generation = getattr(self, "generation", 0) + 1

    def _clear_conn_versions(self) -> None:
        finalizers = getattr(self, "_conn_finalizers", None)
        if finalizers:
            for fin in list(finalizers.values()):
                fin.detach()
            finalizers.clear()
        self._conn_versions = {}

    def _track_conn_version(self, conn: Any, conn_id: int, version: int) -> None:
        if conn_id in self._conn_finalizers:
            self._conn_versions[conn_id] = version
            return
        idx_ref = weakref.ref(self)

        def _cleanup(cid: int = conn_id) -> None:
            idx = idx_ref()
            if idx is not None:
                idx._on_conn_gc(cid)

        try:
            fin = weakref.finalize(conn, _cleanup)
            fin.atexit = False  # type: ignore[misc]
        except TypeError:
            # Raw sqlite3.Connection objects are not weak-referenceable in CPython; do not
            # retain their id() without a finalizer (refresh always verifies rowid -> memory_id).
            return
        self._conn_finalizers[conn_id] = fin
        self._conn_versions[conn_id] = version

    def _on_conn_gc(self, conn_id: int) -> None:
        self._conn_versions.pop(conn_id, None)
        self._conn_finalizers.pop(conn_id, None)

    # ---- state -------------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self._ids)

    def __contains__(self, memory_id: object) -> bool:
        return memory_id in self._pos

    @property
    def dim(self) -> int | None:
        return self._dim

    @property
    def loaded(self) -> bool:
        return self._loaded

    def ids(self) -> list[str]:
        return list(self._ids)

    def id_at(self, position: int) -> str:
        """The memory id at a row position of `scores()` arrays."""
        return self._ids[position]

    def position(self, memory_id: str) -> int | None:
        """The row position of an id in `scores()` arrays, or None when it is not indexed."""
        return self._pos.get(memory_id)

    def invalidate(self) -> None:
        """Drop everything; the next refresh reloads the whole table."""
        self._reset()
        self._loaded = False

    def mark_stale(self) -> None:
        """Make the next refresh re-read the id list (cheap; vectors of known ids are kept)."""
        self._data_version = None
        self._clear_conn_versions()
        self._force_sync = True

    def drop_connection(self, conn_id: int) -> None:
        """Forget a closed connection's cached PRAGMA data_version."""
        self._conn_versions.pop(conn_id, None)
        fin = self._conn_finalizers.pop(conn_id, None)
        if fin is not None:
            fin.detach()

    def snapshot(self) -> VectorSnapshot:
        """Return an immutable snapshot sharing the active matrix slice (copy-on-write)."""
        if self._cached_snapshot is not None:
            return self._cached_snapshot
        self._snapshot_shared = True
        self._shared_len = max(self._shared_len, len(self._ids))
        view = self._mat[: len(self._ids)].view()
        view.setflags(write=False)
        snap = VectorSnapshot(
            dim=self._dim,
            mat=view,
            ids_tuple=tuple(self._ids),
            pos_map=dict(self._pos),
            generation=self.generation,
        )
        self._cached_snapshot = snap
        return snap

    def prefer_dim(self, dim: int | None) -> None:
        """Use the current model's dimension. A loaded index of another dimension is dropped."""
        if dim is None or dim == self._preferred_dim:
            return
        self._preferred_dim = int(dim)
        if self._dim is not None and self._dim != self._preferred_dim:
            log.warning(
                "Vector index dimension %d differs from the model (%d); reloading",
                self._dim,
                self._preferred_dim,
            )
            self.invalidate()

    # ---- keeping in sync with the database ---------------------------------------------

    @staticmethod
    def _db_fingerprint(conn: sqlite3.Connection) -> tuple[int, int]:
        row = conn.execute(
            "SELECT COUNT(*), COALESCE(MAX(rowid), 0) FROM memory_embeddings"
        ).fetchone()
        return int(row[0]), int(row[1])

    def _fingerprint(self) -> tuple[int, int]:
        return len(self._rowids), self._max_rowid

    def refresh(self, conn: sqlite3.Connection) -> bool:
        """Bring the index up to date with what `conn` sees. True when it read the table."""
        # Read the version first: a commit that lands after this read is caught next time.
        # PRAGMA data_version is per connection, so track it by id(conn) to prevent pooled
        # read connections from ping-ponging a single scalar.
        conn_id = id(conn)
        version = int(conn.execute("PRAGMA data_version").fetchone()[0])
        if not self._loaded:
            self._full_load(conn)
            self._data_version = version
            self._track_conn_version(conn, conn_id, version)
            return True
        changed = self._force_sync or self._db_fingerprint(conn) != self._fingerprint()
        if not changed and self._rowids:
            # Always verify the memory_id at max_rowid (single rowid lookup): catches both
            # another connection's delete+insert reusing max_rowid even if a connection id is
            # reused and same-connection delete+insert where PRAGMA data_version does not bump.
            top_id = max(self._rowids, key=self._rowids.__getitem__)
            row = conn.execute(
                "SELECT memory_id FROM memory_embeddings WHERE rowid = ?", (self._max_rowid,)
            ).fetchone()
            changed = row is None or row[0] != top_id
        if changed:
            self._force_sync = False
            self._sync(conn)
            self._data_version = version
            self._track_conn_version(conn, conn_id, version)
            return True
        # Same rows as before (possibly after another process's unrelated commit).
        self._data_version = version
        self._track_conn_version(conn, conn_id, version)
        return False

    def _full_load(self, conn: sqlite3.Connection) -> None:
        self._reset()
        rows = conn.execute("SELECT rowid, memory_id, vector FROM memory_embeddings").fetchall()
        decoded: list[tuple[str, int, np.ndarray | None]] = [
            (str(r[1]), int(r[0]), _decode(r[2])) for r in rows
        ]
        dims = Counter(v.shape[0] for _, _, v in decoded if v is not None)
        if self._preferred_dim is not None:
            self._dim = self._preferred_dim
        elif dims:
            self._dim = dims.most_common(1)[0][0]
        good = [(mid, v) for mid, _, v in decoded if v is not None and v.shape[0] == self._dim]
        for mid, rowid, _ in decoded:
            self._rowids[mid] = rowid
        self._max_rowid = max(self._rowids.values(), default=0)
        skipped = len(decoded) - len(good)
        if skipped:
            log.warning("Vector index skipped %d stored vectors (other dimension or unreadable)", skipped)
        if self._dim is not None:
            self._mat = np.zeros((max(64, len(good)), self._dim), dtype=np.float32)
            for i, (mid, vec) in enumerate(good):
                self._mat[i] = vec
                self._ids.append(mid)
                self._pos[mid] = i
        self._loaded = True
        self._force_sync = False
        self.full_loads += 1
        self.generation += 1

    def _sync(self, conn: sqlite3.Connection) -> None:
        current = {
            str(r[1]): int(r[0])
            for r in conn.execute("SELECT rowid, memory_id FROM memory_embeddings").fetchall()
        }
        for mid in [m for m in self._rowids if m not in current]:
            self._drop(mid)
        new_ids = [m for m in current if m not in self._rowids]
        # Rowids can move (VACUUM), so the map always takes the table's current values.
        self._rowids = dict(current)
        self._max_rowid = max(current.values(), default=0)
        for start in range(0, len(new_ids), _SQL_CHUNK):
            chunk = new_ids[start : start + _SQL_CHUNK]
            marks = ",".join("?" * len(chunk))
            for r in conn.execute(
                f"SELECT memory_id, vector FROM memory_embeddings WHERE memory_id IN ({marks})",
                chunk,
            ).fetchall():
                self._put(str(r[0]), _decode(r[1]))
        self._cached_snapshot = None
        self.syncs += 1
        self.generation += 1

    # ---- applying the store's own writes -----------------------------------------------

    def add(self, memory_id: str, vector: Any, rowid: int | None = None) -> bool:
        """Insert or replace one vector. A no-op before the first load (the load reads it)."""
        if not self._loaded:
            return False
        self._rowids[memory_id] = -1 if rowid is None else int(rowid)
        if rowid is not None and int(rowid) > self._max_rowid:
            self._max_rowid = int(rowid)
        return self._put(memory_id, normalized(vector))

    def remove(self, memory_id: str) -> None:
        """Remove one id. Idempotent."""
        if not self._loaded:
            return
        rowid = self._rowids.pop(memory_id, None)
        if rowid is not None and rowid == self._max_rowid:
            self._max_rowid = max(self._rowids.values(), default=0)
        self._drop(memory_id)

    def _put(self, memory_id: str, vec: np.ndarray | None) -> bool:
        if vec is None:
            self._drop(memory_id)
            return False
        self._cached_snapshot = None
        if self._dim is None:
            self._dim = self._preferred_dim or int(vec.shape[0])
            self._mat = np.zeros((64, self._dim), dtype=np.float32)
            self._snapshot_shared = False
            self._shared_len = 0
        if vec.shape[0] != self._dim:
            if vec.shape[0] not in self._warned_dims:
                self._warned_dims.add(int(vec.shape[0]))
                log.warning(
                    "Vector index ignores vectors of dimension %d (index dimension %d)",
                    vec.shape[0],
                    self._dim,
                )
            self._drop(memory_id)
            return False
        pos = self._pos.get(memory_id)
        if pos is None:
            pos = len(self._ids)
            if pos >= self._mat.shape[0]:
                grown = np.zeros((max(64, 2 * self._mat.shape[0]), self._dim), dtype=np.float32)
                grown[:pos] = self._mat[:pos]
                self._mat = grown
                self._snapshot_shared = False
                self._shared_len = 0
            self._ids.append(memory_id)
            self._pos[memory_id] = pos
        if self._snapshot_shared and pos < self._shared_len:
            # Overwriting any row covered by an outstanding snapshot view (including a slot
            # vacated by removing the last row) must copy-on-write first.
            self._mat = self._mat.copy()
            self._snapshot_shared = False
            self._shared_len = 0
        self._mat[pos] = vec
        self.generation += 1
        return True

    def _drop(self, memory_id: str) -> None:
        pos = self._pos.pop(memory_id, None)
        if pos is None:
            return
        self._cached_snapshot = None
        last = len(self._ids) - 1
        if pos != last:
            if self._snapshot_shared:
                # Swapping into an active row must not mutate an outstanding snapshot view.
                self._mat = self._mat.copy()
                self._snapshot_shared = False
                self._shared_len = 0
            moved = self._ids[last]
            self._mat[pos] = self._mat[last]
            self._ids[pos] = moved
            self._pos[moved] = pos
        self._ids.pop()
        self.generation += 1

    # ---- queries -----------------------------------------------------------------------

    def comparable(self, qvec: Any) -> bool:
        """Whether a query vector can be scored against this index."""
        q = normalized(qvec)
        return q is not None and (self._dim is None or q.shape[0] == self._dim)

    def _query(self, qvec: Any) -> np.ndarray | None:
        q = normalized(qvec)
        if q is None or self._dim is None or q.shape[0] != self._dim:
            return None
        return q

    def scores(self, qvec: Any) -> np.ndarray | None:
        """Cosine of the query against every indexed row, aligned with `ids()`.

        None when the query cannot be compared (unusable, or another dimension)."""
        q = self._query(qvec)
        if q is None:
            return None if self._dim is not None else np.zeros(0, dtype=np.float32)
        return self._mat[: len(self._ids)] @ q

    def ranked(self, qvec: Any) -> tuple[list[str], np.ndarray, np.ndarray] | None:
        """(ids, order, scores): `order` lists row positions best first; `scores[i]` is the
        cosine of row i, whose id is `ids[i]`. None when the query cannot be compared."""
        s = self.scores(qvec)
        if s is None:
            return None
        order = np.argsort(-s, kind="stable")
        return list(self._ids), order, s

    def top_k(self, qvec: Any, k: int) -> list[tuple[str, float]]:
        """The k best (memory_id, cosine) pairs over the whole index, best first."""
        s = self.scores(qvec)
        n = 0 if s is None else int(s.shape[0])
        if s is None or n == 0 or k <= 0:
            return []
        return [(self._ids[i], float(s[i])) for i in stable_top(s, k)]

    def cosines(self, qvec: Any, memory_ids: Iterable[str]) -> dict[str, float]:
        """Cosine for each given id that has a usable vector. Ids without one are left out."""
        q = self._query(qvec)
        if q is None:
            return {}
        positions = [(mid, self._pos[mid]) for mid in dict.fromkeys(memory_ids) if mid in self._pos]
        if not positions:
            return {}
        rows = self._mat[[p for _, p in positions]]
        values = rows @ q
        return {mid: float(v) for (mid, _), v in zip(positions, values)}
