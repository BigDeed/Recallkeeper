"""Shared lock decorators and pure content helpers for MemoryStore mixins."""

from __future__ import annotations

import functools
import hashlib
import re
from contextlib import AbstractContextManager
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Sequence, TypeVar

if TYPE_CHECKING:
    import sqlite3
    import threading

    import numpy as np

    from recallkeeper_mcp.config import RecallFloor
    from recallkeeper_mcp.embeddings import EmbeddingService
    from recallkeeper_mcp.vector_index import VectorSnapshot

    class _StoreMixinHost:
        db_path: Path
        embeddings: EmbeddingService
        recall_floor: RecallFloor
        maintenance_join_timeout: float
        _closed: bool
        _tx_depth: int
        _fg_embeds: int
        _write_lock: threading.RLock
        _conn: Any
        _use_lock: threading.Lock
        _use_counts: dict[str, int]
        _use_last: dict[str, str]
        _use_thread: threading.Thread | None
        _use_stop: threading.Event
        _maint_thread: threading.Thread | None
        _maint_stop: threading.Event

        def _hold_write_lock(self) -> AbstractContextManager[None]: ...
        def _read_scope(self) -> AbstractContextManager[None]: ...
        def _write_transaction(
            self, *, touches_memories: bool = True
        ) -> AbstractContextManager[None]: ...
        def _conn_cache(self) -> dict[str, Any]: ...
        def _stats_cache(self) -> dict[Any, Any]: ...
        def _vector_snapshot(self) -> VectorSnapshot: ...
        def _store_vector(
            self, memory_id: str, vector: Any, *, only_if_present: bool = False
        ) -> bool: ...
        def _note_model_dim(self, vector: Any) -> None: ...
        def _embed_foreground(self, text: str) -> Any: ...
        def _visible_clause(self, viewer: str | None, client_id: str) -> tuple[str, list[Any]]: ...
        def _render(self, scope: Any, alias: str = "m") -> tuple[str, list[Any]]: ...
        def _can_view(self, row: sqlite3.Row, viewer: str | None, client_id: str) -> bool: ...
        def _row_to_dict(self, row: sqlite3.Row) -> dict[str, Any]: ...
        def _recall_item(
            self,
            row: sqlite3.Row,
            score: float | None,
            cosine: float | None,
            matched_by: str,
        ) -> dict[str, Any]: ...
        def remember(self, *args: Any, **kwargs: Any) -> str: ...
        def _active_filter(self, include_superseded: bool, include_hidden: bool = False) -> str: ...
        def _apply_filters(
            self,
            kind: str | None,
            tags: list[str] | None,
            subject: str | None,
            entity: str | None = None,
        ) -> tuple[str, list[Any]]: ...
        def _unavailable(self, tool: str, exc: Exception) -> dict[str, Any]: ...
        def _recall_locked(self, *args: Any, **kwargs: Any) -> list[dict[str, Any]]: ...
        def _keyword_ranked(
            self,
            phrases: list[str],
            where_sql: str,
            where_params: Sequence[Any],
            visible_sql: str,
            visible_params: Sequence[Any],
            k: int,
        ) -> list[str]: ...
        def _real_keyword_ids(
            self, query: str, ids: list[str], active: str, params: Sequence[Any]
        ) -> set[str]: ...
        @staticmethod
        def _fts_phrases(query: str) -> list[str]: ...
        @staticmethod
        def _fts_query(query: str) -> str | None: ...
        @staticmethod
        def _text_fallback_allowed(query: str) -> bool: ...
        def _text_matches(
            self,
            query: str,
            where_sql: str,
            params: Sequence[Any],
            limit: int,
            index: VectorSnapshot | None,
            scores: np.ndarray | None,
        ) -> list[dict[str, Any]]: ...
        def _can_view_entity(self, entity_id: str, viewer: str | None, client_id: str) -> bool: ...
        def note_use(self, ids: Sequence[str], *, now: str | None = None) -> None: ...
else:
    class _StoreMixinHost:
        pass

_WHITESPACE = re.compile(r"\s+")
_F = TypeVar("_F", bound=Callable[..., Any])


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def normalize_content(content: str) -> str:
    return _WHITESPACE.sub(" ", content.strip().lower())


def content_hash(content: str) -> str:
    return hashlib.sha256(normalize_content(content).encode("utf-8")).hexdigest()


def _locked(fn: _F) -> _F:
    """Run a store write method while holding the write lock (re-entrant)."""

    @functools.wraps(fn)
    def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
        with self._hold_write_lock():
            return fn(self, *args, **kwargs)

    return wrapper  # type: ignore[return-value]


def _read_locked(fn: _F) -> _F:
    """Run a store read method inside `_read_scope()` (concurrent WAL reader or writer fallback)."""

    @functools.wraps(fn)
    def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
        with self._read_scope():
            return fn(self, *args, **kwargs)

    return wrapper  # type: ignore[return-value]


def parse_tags(tags: list[str] | None) -> list[str]:
    if not tags:
        return []
    return [t.strip() for t in tags if t and t.strip()]
