"""Project Memory Bubble compilation mixin for MemoryStore."""

from __future__ import annotations

import json
import logging
import re
from datetime import timezone
from typing import TYPE_CHECKING, Any

from recallkeeper_mcp.audit import differing_types
from recallkeeper_mcp.bubbles import (
    DEFAULT_BUDGET,
    BUBBLE_PRIORITY_TAGS,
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
from recallkeeper_mcp.scopes import ScopeError, call_scope, parse_project
from recallkeeper_mcp.store_fts import _escape_like
from recallkeeper_mcp.store_locks import _StoreMixinHost, normalize_content
from recallkeeper_mcp.visibility import _projects_of, _teams_of, scope_for

if TYPE_CHECKING:
    from recallkeeper_mcp.vector_index import VectorSnapshot

log = logging.getLogger("recallkeeper_mcp.store")

# The bubble selector's bounded candidate pools. Every pool is fetched with
# one bounded query; a pool that comes back full marks the bubble partial.
_BUBBLE_CORE_LIMIT = 64
_BUBBLE_TAG_LIMIT = 24
_BUBBLE_POOL = 48
_BUBBLE_OVERLAP_PROJECTS_MAX = 8
_APPLIES_TO_RE = re.compile(r"^applies-to-([a-z0-9][a-z0-9._-]*)$")



class StoreBubblesMixin(_StoreMixinHost):
    """Budgeted, deterministic project Memory Bubble compilation."""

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
        decisions that apply to it by subject or by a global or project tag;
        a shared rule with no subject is not treated as applying everywhere),
        selected independently of recency.
        The details are normal project rows: rows tagged goal, current-state, blocker,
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
            with self._read_scope():
                # Refresh the vector snapshot before BEGIN so pooled WAL
                # connections keep PRAGMA data_version checks clean and never
                # mark the index tainted inside a read transaction.
                vec_snap = self._vector_snapshot() if qvec is not None else None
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
                            validated, topic.strip(), size, qvec, viewer, client_id, denied, since,
                            vec_snap=vec_snap,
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
        *,
        vec_snap: VectorSnapshot | None = None,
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
        from recallkeeper_mcp.site_profile import current_profile
        from recallkeeper_mcp.store import datetime as _datetime

        now = _datetime.now(timezone.utc).replace(microsecond=0).isoformat()
        allowed_teams = _teams_of(client_id)
        owning_teams = tuple(
            t
            for t in current_profile().teams_for_project(project)
            if allowed_teams is None or t in allowed_teams
        )
        team_clause = ""
        team_params: list[Any] = []
        if owning_teams:
            t_marks = ",".join("?" * len(owning_teams))
            team_clause = (
                f" OR (m.scope = 'team' AND m.scope_key IN ({t_marks})"
                " AND m.provenance = 'owner_words'"
                " AND m.kind IN ('rule', 'decision') AND COALESCE(m.note, 0) = 0)"
            )
            team_params = list(owning_teams)
        # The candidate gate, in SQL: fresh visibility and state (from the
        # two calls above), normal sensitivity, current expiry, and only a
        # project row of this project, a permitted owning-team owner rule or
        # decision, or a shared owner rule or decision.
        eligible_sql = (
            " AND m.sensitivity = 'normal'"
            " AND ((m.scope = 'shared' AND m.provenance = 'owner_words'"
            " AND m.kind IN ('rule', 'decision') AND COALESCE(m.note, 0) = 0)"
            f"{team_clause}"
            " OR (m.scope = 'project' AND m.scope_key = ?))"
            " AND (m.expires_at IS NULL OR m.expires_at > ?)"
        )
        base_where = f"{active}{visible_sql}{eligible_sql}"
        base_params: list[Any] = [*visible_params, *team_params, project, now]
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
            team_rows: list[Any] = []
            if owning_teams:
                team_rows = self._conn.execute(
                    f"SELECT m.* FROM memories m WHERE {base_where} AND {governed}"
                    " AND m.scope = 'team'" + order,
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
            # an exact project or topic subject, or an exact global/project
            # tag (via json_each). A shared rule with no subject applies only
            # when one of those matches, not to every bubble.
            relevance = (
                " AND (LOWER(TRIM(m.subject)) = ? OR LOWER(TRIM(m.subject)) = ?"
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
                or len(team_rows) > _BUBBLE_CORE_LIMIT
                or len(in_core_rows) > _BUBBLE_CORE_LIMIT
                or len(shared_rows) > _BUBBLE_CORE_LIMIT
            )
            seen_core_ids: set[str] = set()
            seen: set[str] = set()
            for row in (
                *project_rows[:_BUBBLE_CORE_LIMIT],
                *team_rows[:_BUBBLE_CORE_LIMIT],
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
                    eligibility_sql=detail_sql, eligibility_params=detail_params, vec_snap=vec_snap,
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
        likes = " OR ".join("m.tags LIKE ? ESCAPE '\\'" for _tag in BUBBLE_PRIORITY_TAGS)
        tag_params = [f'%"{_escape_like(tag)}"%' for tag in BUBBLE_PRIORITY_TAGS]
        order = "CASE " + " ".join(
            f"WHEN m.tags LIKE ? ESCAPE '\\' THEN {i}" for i, _tag in enumerate(BUBBLE_PRIORITY_TAGS)
        ) + f" ELSE {len(BUBBLE_PRIORITY_TAGS)} END"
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
                " WHERE status = 'pending' AND flag_type = 'conflict' AND severity != 'info'"
                f" AND ({clauses})",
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
