"""Search, ask, brief, decisions, history, and timeline methods for MemoryStore."""

from __future__ import annotations

import dataclasses
import json
import logging
import os
import re
import sqlite3
from datetime import date, datetime, timezone, tzinfo
from typing import TYPE_CHECKING, Any, Sequence

import numpy as np

from recallkeeper_mcp.config import RecallFloor, parse_min_cosine
from recallkeeper_mcp.dates import normalize_created_at
from recallkeeper_mcp.entities import EntityMatcher, resolve_entity
from recallkeeper_mcp.kinds import parse_kind
from recallkeeper_mcp.store_fts import (
    _CACHE_MISSING,
    _clean_utf8,
    _escape_like,
    _lru_get,
    _lru_set,
)
from recallkeeper_mcp.sensitivity import resolve_viewer
from recallkeeper_mcp.site_profile import current_profile
from recallkeeper_mcp.store_locks import _StoreMixinHost, _read_locked, normalize_content, parse_tags
from recallkeeper_mcp.vector_index import VectorSnapshot, floor_passes, stable_top, z_stats

log = logging.getLogger("recallkeeper_mcp.store")


class StoreSearchMixin(_StoreMixinHost):
    """Read-only search, Q&A, briefing, history, and timeline queries."""

    if TYPE_CHECKING:

        def unknown_entity_message(
            self, ref: str, viewer: str | None, client_id: str
        ) -> str: ...

        def _real_keyword_ids(
            self,
            query: str,
            ids: list[str],
            active: str,
            params: Sequence[Any],
            viewer: str | None = None,
            client_id: str = "fleet",
        ) -> set[str]: ...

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
            from recallkeeper_mcp.ask import CONFIDENCE_LEVELS, row_day
            from recallkeeper_mcp.summaries import is_summary

            def _eval_candidates(cands: list[dict[str, Any]]) -> dict[str, Any]:
                # Summary hooks (R3-b). A summary holds the OLD values of a series. When a current
                # note that shares one of its entities (or its subject for subject-keyed project
                # summaries) is also a candidate, the summary is left out, so it can neither
                # outrank nor lower the confidence of the newest value. Otherwise it may answer,
                # but it never joins a series. When a date span is active, only in-span plain
                # notes may suppress an in-span summary.
                in_span = (
                    [c for c in cands if (d := row_day(c, tz)) is not None and span.contains(d)]
                    if span is not None
                    else cands
                )
                plain_ents = {
                    e for c in in_span if not is_summary(c) for e in (c.get("entities") or [])
                }
                plain_subjs = {
                    (c.get("subject") or "").strip().lower()
                    for c in in_span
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
                with self._read_scope():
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
                    return self._summary_answer(built, filtered, viewer=viewer, client_id=client_id)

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
        from recallkeeper_mcp.ask import common_entities
        from recallkeeper_mcp.cues import entity_cues
        from recallkeeper_mcp.entities import resolve_entity
        from recallkeeper_mcp.vector_index import normalized

        with self._read_scope():
            common = common_entities(self, viewer, client_id)
            cued: list[str] = []
            resolved_entity_id: str | None = None
            if entity is None:
                cued = [
                    e for e in entity_cues(text, EntityMatcher(self._conn))
                    if e not in common and self._can_view_entity(e, viewer, client_id)
                ][:2]
            else:
                erow = resolve_entity(self._conn, entity)
                if erow is not None and self._can_view_entity(erow["id"], viewer, client_id):
                    resolved_entity_id = erow["id"]
                    cued = [resolved_entity_id]
                else:
                    return candidates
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
                        entity=entity,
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
                    self.recall(
                        text,
                        limit=subj_limit,
                        subject=subj,
                        entity=entity,
                        viewer=viewer,
                        client_id=client_id,
                    )
                )
                extra.extend(
                    self.recall(
                        "",
                        limit=subj_limit,
                        subject=subj,
                        entity=entity,
                        viewer=viewer,
                        client_id=client_id,
                    )
                )

        seen = {c["id"] for c in candidates}
        new_rows: list[dict[str, Any]] = []
        for row in extra:
            if row["id"] not in seen:
                seen.add(row["id"])
                new_rows.append(row)
        if resolved_entity_id is not None and new_rows:
            linked_ids: set[str] = set()
            row_ids = [r["id"] for r in new_rows]
            with self._read_scope():
                for start in range(0, len(row_ids), 500):
                    chunk = row_ids[start : start + 500]
                    marks = ",".join("?" * len(chunk))
                    linked_ids.update(
                        r[0]
                        for r in self._conn.execute(
                            "SELECT memory_id FROM memory_entities "
                            f"WHERE entity_id = ? AND memory_id IN ({marks})",
                            (resolved_entity_id, *chunk),
                        )
                    )
            new_rows = [r for r in new_rows if r["id"] in linked_ids]
        if not new_rows:
            return candidates

        qvec = normalized(self._embed_foreground(text)) if self.embeddings.enabled and text.strip() else None
        merged = list(candidates)
        with self._read_scope():
            visible_sql, visible_params = self._visible_clause(viewer, client_id)
            active = self._active_filter(False) + visible_sql
            real_kw_ids = self._real_keyword_ids(
                text,
                [r["id"] for r in new_rows],
                active,
                visible_params,
                viewer=viewer,
                client_id=client_id,
            )
            snap: VectorSnapshot | None = None
            scores: np.ndarray | None = None
            stats: tuple[float, float] | None = None
            if qvec is not None:
                cand_snap = self._vector_snapshot()
                if cand_snap.comparable(qvec):
                    snap = cand_snap
                    scores = snap.scores(qvec)
                    if scores is not None:
                        population = self._population_positions(snap, active, visible_params)
                        stats = z_stats(scores[population], self.recall_floor.min_rows)
            for row in new_rows:
                pos = snap.position(row["id"]) if (snap is not None and scores is not None) else None
                raw_cos = float(scores[pos]) if (pos is not None and scores is not None) else None
                true_cos = None if raw_cos is None else round(raw_cos, 4)
                has_orig_word = row["id"] in real_kw_ids
                if raw_cos is not None:
                    z_arr = (
                        None
                        if stats is None
                        else np.array([(raw_cos - stats[0]) / stats[1]], dtype=np.float64)
                    )
                    has_sem = bool(
                        floor_passes(np.array([raw_cos], dtype=np.float64), z_arr, self.recall_floor)[0]
                    )
                else:
                    has_sem = False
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
        snap = self._vector_snapshot()
        out: dict[str, np.ndarray] = {}
        for mid in dict.fromkeys(memory_ids):
            pos = snap.position(mid)
            if pos is not None:
                out[mid] = snap.mat[pos]
        return out

    def _summary_answer(
        self,
        out: dict[str, Any],
        candidates: list[dict[str, Any]],
        viewer: str | None = None,
        client_id: str = "fleet",
    ) -> dict[str, Any]:
        """When ask quotes a summary note (R3-b): from_summary true, originals (how many active
        notes visible to the caller it folded), confidence at most "fairly sure", and why says
        the original notes are kept."""
        from recallkeeper_mcp.summaries import is_summary

        current = out.get("current") or {}
        top = next((c for c in candidates if c.get("id") == current.get("id")), None)
        if top is None or not is_summary(top):
            return out
        visible_sql, visible_params = self._visible_clause(viewer, client_id)
        out["from_summary"] = True
        out["originals"] = int(
            self._conn.execute(
                "SELECT COUNT(*) FROM memories m "
                f"WHERE m.hidden_by = ? AND m.forgotten_at IS NULL{visible_sql}",
                (current["id"], *visible_params),
            ).fetchone()[0]
        )
        if out.get("confidence") == "sure":
            out["confidence"] = "fairly sure"
        out["why"] = (
            f"{out.get('why') or ''} This answer is a summary of older notes; the original notes "
            "are kept and recall with include_hidden finds them."
        ).strip()
        return out

    @_read_locked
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
        cued = [
            e
            for e in entity_cues(question, EntityMatcher(self._conn))
            if e not in common and self._can_view_entity(e, viewer, client_id)
        ]
        if len(cued) != 1:
            return candidates
        extra = self.rows_in_range(
            span.start, span.end, entity=cued[0], viewer=viewer, client_id=client_id,
            limit=DATE_POOL, tz=tz,
        )
        seen = {c["id"] for c in candidates}
        return list(candidates) + [r for r in extra if r["id"] not in seen]

    @_read_locked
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
        extra_sql, extra_params = self._apply_filters(
            None, None, None, entity, viewer=viewer, client_id=client_id
        )
        wide_start = date.min if start == date.min else start - timedelta(days=1)
        wide_end = date.max if end == date.max else end + timedelta(days=1)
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
                wide_start.isoformat(),
                wide_end.isoformat(),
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
            with self._read_scope():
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
        query = _clean_utf8(query)
        limit = max(1, min(limit, 100))
        use = floor or self.recall_floor
        if min_cosine is not None:
            use = dataclasses.replace(use, hard=parse_min_cosine(min_cosine))
        # Embedded before taking the store lock when the caller does not hold it already.
        qvec = self._embed_foreground(query) if query.strip() else None
        with self._read_scope():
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
        vec_snap: VectorSnapshot | None = None,
    ) -> list[dict[str, Any]]:
        query = _clean_utf8(query)
        pool = max(50, 3 * limit)
        visible_sql, visible_params = self._visible_clause(viewer, client_id)
        active = (
            self._active_filter(include_superseded, include_hidden) + visible_sql + eligibility_sql
        )
        active_params = [*visible_params, *eligibility_params]
        extra_sql, extra_params = self._apply_filters(
            kind, tags, subject, entity, viewer=viewer, client_id=client_id
        )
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
        index: VectorSnapshot | None = None
        if qvec is not None:
            index = vec_snap if vec_snap is not None else self._vector_snapshot()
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
            real_keyword = self._real_keyword_ids(
                query, list(fts_ranks), active, active_params, viewer=viewer, client_id=client_id
            )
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

    def _recall_item(
        self, row: sqlite3.Row, score: float | None, cosine: float | None, matched_by: str
    ) -> dict[str, Any]:
        item = self._row_to_dict(row)
        item["score"] = None if score is None else round(float(score), 6)
        item["cosine"] = None if cosine is None else round(float(cosine), 4)
        item["matched_by"] = matched_by
        return item

    _POP_CACHE_MAX = 64

    def _population_positions(
        self, index: VectorSnapshot, active: str, params: Sequence[Any]
    ) -> np.ndarray:
        """Index positions of the rows that satisfy `active` (state and visibility), cached
        until the data or the index changes. Its cosines give the z statistics."""
        cache = self._stats_cache()
        key = ("population", index.generation, active, tuple(params))
        hit = _lru_get(cache, "population-pos", key)
        if hit is not _CACHE_MISSING:
            return hit
        positions = []
        for (mid,) in self._conn.execute(f"SELECT m.id FROM memories m WHERE {active}", tuple(params)):
            pos = index.position(mid)
            if pos is not None:
                positions.append(pos)
        arr = np.array(sorted(positions), dtype=np.int64)
        _lru_set(cache, "population-pos", key, arr, self._POP_CACHE_MAX)
        return arr

    @staticmethod
    def _top_positions(
        index: VectorSnapshot, scores: np.ndarray, positions: np.ndarray, k: int
    ) -> list[tuple[str, float]]:
        """The k best (id, cosine) among the given index positions, best first; equal cosines
        keep position order (see vector_index.stable_top)."""
        if k <= 0 or positions.size == 0:
            return []
        sub = scores[positions]
        order = stable_top(sub, k)
        return [(index.id_at(int(positions[i])), float(sub[i])) for i in order]

    _FILTER_SCORE_CAP = 5000

    def _filtered_candidates(
        self,
        index: VectorSnapshot,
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
        index: VectorSnapshot,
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
        with self._read_scope():
            index = self._vector_snapshot()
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

    @_read_locked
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
            "hidden_by IS NULL",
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
            params.append(normalize_created_at(since))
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

    @_read_locked
    def history(
        self, memory_id: str, viewer: str | None = None, client_id: str = "fleet"
    ) -> list[dict[str, Any]]:
        row = self._conn.execute("SELECT * FROM memories WHERE id = ?", (memory_id,)).fetchone()
        if not row or not self._can_view(row, viewer, client_id):
            raise ValueError(f"Memory not found: {memory_id}")

        viewable: dict[str, bool] = {row["id"]: True}

        def can_view(r: sqlite3.Row) -> bool:
            if r["id"] not in viewable:
                viewable[r["id"]] = self._can_view(r, viewer, client_id)
            return viewable[r["id"]]

        # Walk forward to the head and back over predecessors, stopping at unreadable rows
        # so hidden intermediate entries never bridge visible segments or reveal linkage.
        head = row
        seen_fwd: set[str] = {row["id"]}
        while head["superseded_by"]:
            nxt = self._conn.execute(
                "SELECT * FROM memories WHERE id = ?", (head["superseded_by"],)
            ).fetchone()
            if nxt is None or nxt["id"] in seen_fwd or not can_view(nxt):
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
                    if prev["id"] in visited or not can_view(prev):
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

        from recallkeeper_mcp.client_policy import owner_level

        # Which token wrote each row (R3-b) is shown only to an owner-level token used by a
        # privileged viewer (current_profile().privileged_viewers()).
        show_writer = (
            resolve_viewer(viewer).bot in current_profile().privileged_viewers()
            and owner_level(client_id)
        )
        chain: list[dict[str, Any]] = []
        for _depth, r in found:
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
            item["superseded"] = succ_ok
            chain.append(item)
        return chain

    @_read_locked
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
        viewer: str | None = None,
        client_id: str = "fleet",
    ) -> tuple[str, list[Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if entity:
            ent = resolve_entity(self._conn, entity)
            if ent is None or not self._can_view_entity(ent["id"], viewer, client_id):
                raise ValueError(self.unknown_entity_message(entity, viewer, client_id))
            clauses.append("m.id IN (SELECT memory_id FROM memory_entities WHERE entity_id = ?)")
            params.append(ent["id"])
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

