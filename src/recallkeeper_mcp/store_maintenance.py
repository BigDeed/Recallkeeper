"""Use counts, entities, stats, embedding maintenance, and import/export for MemoryStore."""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from recallkeeper_mcp.bots import valid_ids
from recallkeeper_mcp.crypto_at_rest import (
    Keyring,
    decrypt_content,
    encrypt_content,
    is_encrypted,
    load_keyring,
    should_encrypt_sensitivity,
)
from recallkeeper_mcp.entities import (
    add_entity as _add_entity,
    entities_of,
    entity_dict,
    resolve_entity as _resolve_entity,
    update_entity as _update_entity,
)
from recallkeeper_mcp.secrets_guard import check_no_secrets
from recallkeeper_mcp.store_locks import _StoreMixinHost, _locked, _read_locked, utc_now_iso
from recallkeeper_mcp.visibility import report_scope_for

log = logging.getLogger("recallkeeper_mcp.store")


class StoreMaintenanceMixin(_StoreMixinHost):
    """Use-count flushing, entity CRUD, stats, embedding backfill, and I/O helpers."""

    USE_COUNT_MAX_IDS = 100_000
    USE_FLUSH_SECONDS = 60.0
    _MISSING_VECTOR_SQL = (
        "m.forgotten_at IS NULL AND NOT EXISTS "
        "(SELECT 1 FROM memory_embeddings e WHERE e.memory_id = m.id)"
    )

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
            with self._hold_write_lock():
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
        with self._hold_write_lock():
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

    @_read_locked
    def entities_of(self, memory_id: str) -> list[str]:
        return entities_of(self._conn, memory_id)

    @_read_locked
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
            can_view_entity = None
            if client_id != "fleet":
                allowed_entities = self._visible_entities(viewer, client_id)
                can_view_entity = allowed_entities.__contains__
            out = _add_entity(
                self._conn, name, etype, aliases, description, commit=False,
                visible_sql=visible_sql, visible_params=visible_params,
                can_view_entity=can_view_entity,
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
            can_view_entity = self._check_entity_access(entity, viewer, client_id)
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
                can_view_entity=can_view_entity,
            )
            return self._filter_link_report(out, viewer, client_id)
        with self._write_transaction():
            can_view_entity = self._check_entity_access(entity, viewer, client_id)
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
                can_view_entity=can_view_entity,
            )
            return self._filter_link_report(out, viewer, client_id)

    def _check_entity_access(
        self, entity: str, viewer: str | None, client_id: str
    ) -> Any:
        """For non-fleet clients, ensure the target entity is visible and return a predicate
        for redacting unreadable entity ids in alias-collision errors."""
        if client_id == "fleet":
            return None
        allowed = self._visible_entities(viewer, client_id)
        row = _resolve_entity(self._conn, entity)
        if row is None or row["id"] not in allowed:
            raise ValueError(self.unknown_entity_message(entity, viewer, client_id))
        return allowed.__contains__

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

    @_read_locked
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

    @_read_locked
    def unregistered_author_count(self) -> int:
        """How many distinct authors have rows here but no bot id in this install's registry.

        Above zero on a database that predates its profile: the bots that wrote those rows
        are rejected as unknown until the profile lists them. Only a count leaves the store.
        """
        from recallkeeper_mcp.bots import canonical_bot

        rows = self._conn.execute("SELECT DISTINCT source_bot FROM memories").fetchall()
        return sum(1 for r in rows if canonical_bot(r["source_bot"]) is None)

    @_read_locked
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
            "entities": (
                self._conn.execute("SELECT COUNT(*) FROM entities").fetchone()[0]
                if client_id == "fleet"
                else len(self._visible_entities(viewer, client_id))
            ),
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
        auto_kinds = (
            "summary_built", "card_auto_closed", "entity_added", "alias_added",
            "owner_update", "goal_superseded",
        )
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

    @_read_locked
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
        with self._hold_write_lock():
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
            todo = [
                (
                    r[0],
                    decrypt_content(str(r[1]), memory_id=str(r[0]))
                    if isinstance(r[1], str) and is_encrypted(r[1])
                    else r[1],
                )
                for r in self._conn.execute(sql, args).fetchall()
            ]
        out["candidates"] = len(todo)

        def stopped() -> bool:
            return self._closed or (stop is not None and stop.is_set())

        pending: list[tuple[str, Any]] = []

        def flush() -> bool:
            with self._hold_write_lock():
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
        with self._hold_write_lock():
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
        with self._hold_write_lock():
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

    @_read_locked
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

    def database_present(self) -> bool:
        """Whether the backing SQLite database file exists (or is in-memory)."""
        from recallkeeper_mcp import dbguard

        return not dbguard.database_missing(self.db_path)

    def probe_ready(self) -> bool:
        """Lightweight readiness probe against the SQLite connection."""
        with self._read_scope():
            row = self._conn.execute("SELECT 1").fetchone()
        return row is not None and int(row[0]) == 1

    def metrics_gauges(self) -> tuple[int, int]:
        """Return `(active_not_forgotten, embeddings_missing)` counts for Prometheus gauges."""
        with self._read_scope():
            row = self._conn.execute(
                "SELECT COUNT(*) FROM memories WHERE forgotten_at IS NULL"
            ).fetchone()
            total = int(row[0]) if row is not None else 0
            missing = self._count_missing_embeddings()
        return total, missing

    def backup_to(self, dest: Path) -> None:
        import tempfile

        if dest.is_symlink():
            raise ValueError(f"Refusing to back up to symlink: {dest}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        with self._hold_write_lock():
            if self._conn.in_transaction:
                raise RuntimeError("Cannot back up while a write transaction is open")
            if dest.is_symlink():
                raise ValueError(f"Refusing to back up to symlink: {dest}")
            fd, tmp_name = tempfile.mkstemp(
                prefix=f".{dest.name}.", suffix=".tmp", dir=dest.parent
            )
            tmp_path = Path(tmp_name)
            try:
                if os.name != "nt" and hasattr(os, "fchmod"):
                    os.fchmod(fd, 0o600)
                os.close(fd)
                fd = -1
                bck = sqlite3.connect(str(tmp_path))
                try:
                    self._conn.backup(bck)
                finally:
                    bck.close()
                if dest.is_symlink():
                    raise ValueError(f"Refusing to back up to symlink: {dest}")
                os.replace(tmp_path, dest)
            except BaseException:
                if fd >= 0:
                    try:
                        os.close(fd)
                    except OSError:
                        pass
                for suffix in ("", "-wal", "-shm"):
                    try:
                        Path(str(tmp_path) + suffix).unlink()
                    except OSError:
                        pass
                raise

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

    def answer_card(
        self, card_id: str, choice: str, answered_by: str, new_text: str | None = None,
        note: str = "", provenance: str | None = "owner_words", client_id: str = "fleet",
    ) -> dict[str, Any]:
        """Apply one answer to a review card in one write transaction (see cards.answer_card)."""
        from recallkeeper_mcp.cards import answer_card

        check_no_secrets(note)
        vector = None
        if new_text is not None and new_text.strip():
            check_no_secrets(new_text)
            if choice.strip().lower() == "replace":
                vector = self._embed_foreground(new_text.strip())
        with self._hold_write_lock():
            with self._write_transaction():
                return answer_card(
                    self, card_id, choice, answered_by, new_text=new_text, note=note,
                    provenance=provenance, client_id=client_id, vector=vector,
                )


def _stored_kid(ciphertext: str) -> str:
    parts = ciphertext.split(":", 3)
    return parts[2] if len(parts) == 4 else ""


def rotate_encryption_key(
    store: Any,
    *,
    old_keyring: Keyring | None = None,
    new_keyring: Keyring,
) -> dict[str, int]:
    """Re-encrypt all encrypted rows and newly eligible rows to `new_keyring.active_kid`."""
    if getattr(store, "db_path", None) is None:
        return store.rotate_encryption_key(old_keyring=old_keyring, new_keyring=new_keyring)
    dec_ring = old_keyring if old_keyring is not None else load_keyring()
    rotated = 0
    encrypted_new = 0
    skipped_unencrypted = 0
    total_checked = 0
    with store._hold_write_lock():
        with store._write_transaction():
            rows = store._conn.execute(
                "SELECT id, content, sensitivity FROM memories"
            ).fetchall()
            for row in rows:
                total_checked += 1
                mid = str(row["id"])
                raw = str(row["content"] or "")
                sens = str(row["sensitivity"] or "normal")
                if is_encrypted(raw):
                    kid = _stored_kid(raw)
                    if kid == new_keyring.active_kid:
                        continue
                    use_ring: Keyring | None
                    if dec_ring is not None and kid in dec_ring.keys:
                        use_ring = dec_ring
                    elif kid in new_keyring.keys:
                        use_ring = new_keyring
                    else:
                        use_ring = dec_ring if dec_ring is not None else new_keyring
                    plaintext = decrypt_content(raw, memory_id=mid, keyring=use_ring)
                    new_ct = encrypt_content(plaintext, memory_id=mid, keyring=new_keyring)
                    store._conn.execute(
                        "UPDATE memories SET content = ? WHERE id = ?",
                        (new_ct, mid),
                    )
                    rotated += 1
                elif should_encrypt_sensitivity(sens, keyring=new_keyring):
                    new_ct = encrypt_content(raw, memory_id=mid, keyring=new_keyring)
                    store._conn.execute(
                        "UPDATE memories SET content = ? WHERE id = ?",
                        (new_ct, mid),
                    )
                    encrypted_new += 1
                else:
                    skipped_unencrypted += 1
        if (rotated > 0 or encrypted_new > 0) and store.db_path != ":memory:":
            if not store._conn.in_transaction:
                store._conn.execute("VACUUM")
    if (rotated > 0 or encrypted_new > 0) and hasattr(store, "checkpoint"):
        store.checkpoint("TRUNCATE")
    return {
        "rotated": rotated,
        "encrypted_new": encrypted_new,
        "skipped_unencrypted": skipped_unencrypted,
        "total_checked": total_checked,
    }
