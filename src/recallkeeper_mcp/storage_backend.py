"""Storage backend protocol and URL-based factory (SQLite default, optional Postgres+pgvector)."""

from __future__ import annotations

import urllib.parse
from collections.abc import Callable, Sequence
from datetime import date, datetime, tzinfo
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from recallkeeper_mcp.config import RecallFloor
from recallkeeper_mcp.embeddings import EmbeddingService
from recallkeeper_mcp.scopes import WriteScope
from recallkeeper_mcp.store import MemoryStore


@runtime_checkable
class StorageBackend(Protocol):
    """Minimal contract shared by MemoryStore (SQLite) and PostgresMemoryStore."""

    embeddings: EmbeddingService

    @property
    def db_path(self) -> Path | None: ...

    def database_present(self) -> bool: ...

    def probe_ready(self) -> bool: ...

    def metrics_gauges(self) -> tuple[int, int]: ...

    def unregistered_author_count(self) -> int: ...

    def note_use(self, ids: Sequence[str]) -> None: ...

    def start_embedding_maintenance(self, allow_download: bool) -> Any: ...

    def stop_embedding_maintenance(self) -> Any: ...

    def start_use_flush(self) -> Any: ...

    def checkpoint(self, mode: str = "TRUNCATE") -> Any: ...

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
    ) -> dict[str, Any]: ...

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
    ) -> dict[str, Any]: ...

    def forget(
        self,
        memory_id: str,
        reason: str,
        source_bot: str,
        client_id: str = "fleet",
        *,
        rejected: bool = False,
    ) -> dict[str, bool]: ...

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
    ) -> list[dict[str, Any]]: ...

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
    ) -> dict[str, Any]: ...

    def brief(
        self,
        viewer: str | None = None,
        client_id: str = "fleet",
        topic: str | None = None,
        *,
        now: datetime | None = None,
        tz: tzinfo | None = None,
        denied: frozenset[str] = frozenset(),
    ) -> dict[str, Any]: ...

    def bubble(
        self,
        *,
        project: str,
        topic: str,
        budget: int = ...,
        viewer: str | None,
        client_id: str,
        denied: frozenset[str] = frozenset(),
        since: str | None = None,
    ) -> Any: ...

    def decisions(
        self,
        subject: str | None = None,
        since: str | None = None,
        limit: int = 50,
        only_owner_words: bool = False,
        viewer: str | None = None,
        client_id: str = "fleet",
    ) -> list[dict[str, Any]]: ...

    def history(
        self,
        memory_id: str,
        viewer: str | None = None,
        client_id: str = "fleet",
    ) -> list[dict[str, Any]]: ...

    def stats(
        self,
        viewer: str | None = None,
        client_id: str = "fleet",
    ) -> dict[str, Any]: ...

    def close(self) -> None: ...


def _sqlite_path_from_url(raw_url: str, fallback: Path) -> Path:
    parts = urllib.parse.urlsplit(raw_url)
    if parts.query:
        raise ValueError(
            f"Unsupported query parameters in sqlite URL {raw_url!r}: {parts.query!r}"
        )
    netloc = urllib.parse.unquote(parts.netloc or "")
    path = urllib.parse.unquote(parts.path or "")
    if netloc:
        if netloc == ":memory:" and path in ("", "/"):
            return Path(":memory:")
        raise ValueError(
            f"Invalid sqlite URL {raw_url!r}: use sqlite:///path or sqlite:///:memory:"
        )
    if not path or path == "/":
        return fallback
    if path in ("/:memory:", ":memory:"):
        return Path(":memory:")
    if path.startswith("//"):
        return Path(path[1:])
    if path.startswith("/") and len(path) >= 3 and path[2] == ":":
        # Windows drive URI such as sqlite:///C:/data/recallkeeper.db
        return Path(path[1:])
    return Path(path)


def open_storage_backend(
    settings: Any,
    embeddings: EmbeddingService,
    *,
    allow_create: bool = True,
    migrate: bool = True,
    connect_fn: Callable[[str], Any] | None = None,
) -> StorageBackend:
    """Open the configured storage backend (SQLite default, or optional Postgres+pgvector)."""
    raw_url = (getattr(settings, "database_url", None) or "").strip()
    if not raw_url:
        return MemoryStore(
            settings.db_path,
            embeddings,
            recall_floor=settings.recall_floor,
            migrate=migrate,
            allow_create=allow_create,
        )
    parts = urllib.parse.urlsplit(raw_url)
    scheme = parts.scheme.lower()
    if scheme == "sqlite":
        db_path = _sqlite_path_from_url(raw_url, settings.db_path)
        return MemoryStore(
            db_path,
            embeddings,
            recall_floor=settings.recall_floor,
            migrate=migrate,
            allow_create=allow_create,
        )
    if scheme in ("postgresql", "postgres"):
        from recallkeeper_mcp.postgres_backend import PostgresMemoryStore

        return PostgresMemoryStore(
            raw_url,
            embeddings,
            connect_fn=connect_fn,
            init_schema=migrate,
            vector_dim=embeddings.dimension,
        )
    raise ValueError(
        f"Unsupported RECALLKEEPER_DATABASE_URL scheme {scheme!r}: "
        "expected sqlite, postgresql, or postgres"
    )
