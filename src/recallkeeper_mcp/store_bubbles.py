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
    split_project_branch,
    unchanged_bubble,
)
from recallkeeper_mcp.crypto_at_rest import decrypt_content, is_encrypted
from recallkeeper_mcp.playbooks import parse_playbook, playbook_feedback_stats, playbook_lexical_score
from recallkeeper_mcp.scopes import WriteScope, call_scope, row_get, parse_project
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


def _plain_row(row: Any) -> Any:
    raw = row["content"]
    if isinstance(raw, str) and is_encrypted(raw):
        d = dict(row)
        d["content"] = decrypt_content(raw, memory_id=str(d["id"]))
        return d
    return row
_SINGLETON_BRANCH_TAGS = ("goal", "current-state", "next-step")
_PROMOTE_SINGLETON_TAGS = ("goal", "current-state")


def _row_branch_tags(tags: list[str]) -> set[str]:
    return {
        t.strip().lower()[7:]
        for t in tags
        if t.strip().lower().startswith("branch:") and t.strip()[7:]
    }


def _branch_tag_sql(lowered_tags: set[str], alias: str = "m") -> tuple[str, tuple[Any, ...]]:
    """Match rows with the exact same `branch:*` tag set (base rows have none)."""
    branch_tags = sorted({t[7:] for t in lowered_tags if t.startswith("branch:") and t[7:]})
    if not branch_tags:
        return (
            f" AND NOT EXISTS (SELECT 1 FROM json_each({alias}.tags) je"
            " WHERE LOWER(CAST(je.value AS TEXT)) LIKE 'branch:%')",
            (),
        )
    sql = (
        "".join(
            f" AND EXISTS (SELECT 1 FROM json_each({alias}.tags) je"
            " WHERE LOWER(CAST(je.value AS TEXT)) = ?)"
            for _ in branch_tags
        )
        + f" AND (SELECT COUNT(DISTINCT LOWER(CAST(je.value AS TEXT))) FROM json_each({alias}.tags) je"
        " WHERE LOWER(CAST(je.value AS TEXT)) LIKE 'branch:%') = ?"
    )
    return sql, (*(f"branch:{b}" for b in branch_tags), len(branch_tags))


def _branch_sql_clause(branch: str | None, alias: str = "m") -> tuple[str, list[Any]]:
    if branch is None:
        return (
            f" AND NOT EXISTS (SELECT 1 FROM json_each({alias}.tags) je"
            " WHERE LOWER(CAST(je.value AS TEXT)) LIKE 'branch:%')",
            [],
        )
    return (
        f" AND (NOT EXISTS (SELECT 1 FROM json_each({alias}.tags) je"
        " WHERE LOWER(CAST(je.value AS TEXT)) LIKE 'branch:%')"
        f" OR EXISTS (SELECT 1 FROM json_each({alias}.tags) je"
        " WHERE LOWER(CAST(je.value AS TEXT)) = ?))",
        [f"branch:{branch}"],
    )


def _apply_branch_singleton_overrides(
    details: list[tuple[str, BubbleItem, str | None]], branch: str
) -> list[tuple[str, BubbleItem, str | None]]:
    overridden: set[str] = set()
    for _mid, item, _subj in details:
        if branch in _row_branch_tags(item["tags"]):
            lower_tags = {t.strip().lower() for t in item["tags"]}
            for stag in _SINGLETON_BRANCH_TAGS:
                if stag in lower_tags:
                    overridden.add(stag)
    if not overridden:
        return details
    out: list[tuple[str, BubbleItem, str | None]] = []
    for entry in details:
        _mid, item, _subj = entry
        if branch in _row_branch_tags(item["tags"]):
            out.append(entry)
            continue
        lower_tags = {t.strip().lower() for t in item["tags"]}
        if overridden & lower_tags:
            continue
        out.append(entry)
    return out


def _apply_blocked_by_readiness(
    candidates: list[tuple[str, BubbleItem, str | None]],
    details: list[tuple[str, BubbleItem, str | None]],
) -> tuple[list[tuple[str, BubbleItem, str | None]], set[str]]:
    has_blocked_tag = any(
        t.strip().lower().startswith("blocked-by:")
        for _mid, item, _subj in details
        for t in item["tags"]
    )
    if not has_blocked_tag:
        return details, set()
    blocker_targets: set[str] = set()
    step_owners: dict[str, set[str]] = {}
    for mid, item, subject in candidates:
        lower_tags = [t.strip().lower() for t in item["tags"]]
        tag_set = set(lower_tags)
        if "blocker" in tag_set:
            blocker_targets.add(mid[:8].lower())
            if subject and str(subject).strip():
                blocker_targets.add(" ".join(str(subject).strip().lower().split()))
            for t in lower_tags:
                if t.startswith("blocker:") and t[8:]:
                    blocker_targets.add(t[8:])
                elif t.startswith("step:") and t[5:]:
                    blocker_targets.add(t[5:])
        if "next-step" in tag_set:
            for t in lower_tags:
                if t.startswith("step:") and t[5:]:
                    step_owners.setdefault(t[5:], set()).add(mid)
    blocked_ids: set[str] = set()
    for mid, item, _subject in details:
        lower_tags = [t.strip().lower() for t in item["tags"]]
        if "next-step" not in lower_tags:
            continue
        for t in lower_tags:
            if not t.startswith("blocked-by:") or not t[11:]:
                continue
            target = t[11:]
            if target in blocker_targets or bool(step_owners.get(target, set()) - {mid}):
                blocked_ids.add(mid)
                break
    if not blocked_ids:
        return details, set()
    unblocked = [entry for entry in details if entry[0] not in blocked_ids]
    blocked = [entry for entry in details if entry[0] in blocked_ids]
    return [*unblocked, *blocked], blocked_ids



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
        base_project, branch = split_project_branch(project)
        full_project = base_project if branch is None else f"{base_project}@{branch}"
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
                    with call_scope(base_project, None):
                        return self._bubble_locked(
                            base_project, topic.strip(), size, qvec, viewer, client_id, denied, since,
                            vec_snap=vec_snap, branch=branch, cursor_project=full_project,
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
        branch: str | None = None,
        cursor_project: str | None = None,
    ) -> BubbleV1:
        full_project = cursor_project or project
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
        branch_sql, branch_params = _branch_sql_clause(branch, "m")
        eligible_sql = (
            " AND m.sensitivity = 'normal'"
            " AND ((m.scope = 'shared' AND m.provenance = 'owner_words'"
            " AND m.kind IN ('rule', 'decision') AND COALESCE(m.note, 0) = 0)"
            f"{team_clause}"
            f" OR (m.scope = 'project' AND m.scope_key = ?{branch_sql}))"
            " AND (m.expires_at IS NULL OR m.expires_at > ?)"
        )
        base_where = f"{active}{visible_sql}{eligible_sql}"
        base_params: list[Any] = [*visible_params, *team_params, project, *branch_params, now]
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
            no_branch_sql, _no_branch_params = _branch_sql_clause(None, "m")
            incoming_where = (
                f"{active}{sens_sql} AND m.sensitivity = 'normal'"
                " AND (m.expires_at IS NULL OR m.expires_at > ?)"
                f"{foreign_scope_sql}{no_branch_sql}"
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
                prow = _plain_row(row)
                norm = normalize_content(prow["content"])
                if mid in seen_core_ids or norm in seen:
                    continue
                seen_core_ids.add(mid)
                seen.add(norm)
                core.append((mid, item_from_row(prow), row["subject"]))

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
                    f" AND m.scope = 'project' AND m.scope_key = ?{branch_sql}"
                    " AND m.sensitivity = 'normal'"
                    " AND (m.expires_at IS NULL OR m.expires_at > ?)"
                )
                detail_params: list[Any] = [project, *branch_params, now]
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
                    no_branch_sql, _no_branch_params = _branch_sql_clause(None, "m")
                    target_where = (
                        f"{active}{target_vis_sql} AND m.sensitivity = 'normal'"
                        " AND m.scope = 'project' AND m.scope_key = ?"
                        f"{no_branch_sql}"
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
            if branch is not None:
                details = _apply_branch_singleton_overrides(details, branch)
            incomplete = incomplete or tag_full

            if topic:
                pb_core, pb_details, demoted_pb = self._bubble_matching_playbooks(
                    project,
                    topic,
                    active,
                    visible_sql,
                    visible_params,
                    branch_sql,
                    branch_params,
                    now,
                    denied,
                )
                if demoted_pb:
                    details = [d for d in details if d[0] not in demoted_pb]
                    seen_ids -= demoted_pb
                for entry in pb_core:
                    mid, item, _subj = entry
                    norm = normalize_content(item["text"])
                    if mid in seen_ids or norm in seen_content:
                        continue
                    seen_ids.add(mid)
                    seen_content.add(norm)
                    core.insert(0, entry)
                if pb_details:
                    promoted_pb: list[tuple[str, BubbleItem, str | None]] = []
                    for entry in pb_details:
                        mid, item, _subj = entry
                        norm = normalize_content(item["text"])
                        if mid in seen_ids:
                            details = [d for d in details if d[0] != mid]
                            promoted_pb.append(entry)
                        elif norm not in seen_content:
                            seen_ids.add(mid)
                            seen_content.add(norm)
                            promoted_pb.append(entry)
                    if promoted_pb:
                        details = [*promoted_pb, *details]

        candidates = [*core, *details]
        conflict_candidates = candidates
        if sentinel is not None and sentinel[0] not in seen_ids:
            conflict_candidates = [*candidates, sentinel]
        unresolved, has_review_card = self._bubble_unresolved(conflict_candidates, denied)
        details, blocked_ids = _apply_blocked_by_readiness(candidates, details)
        unresolved = unresolved | blocked_ids
        details = prune_stale_next_steps(details, unresolved)
        packed = pack_bubble(
            [(mid, item) for mid, item, _s in core],
            [(mid, item) for mid, item, _s in details],
            budget,
            incomplete=incomplete,
            has_candidates=bool(candidates),
            unresolved_ids=unresolved,
            project=full_project,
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

    def _bubble_matching_playbooks(
        self,
        project: str,
        topic: str,
        active: str,
        visible_sql: str,
        visible_params: list[Any],
        branch_sql: str,
        branch_params: list[Any],
        now: str,
        denied: frozenset[str],
    ) -> tuple[
        list[tuple[str, BubbleItem, str | None]],
        list[tuple[str, BubbleItem, str | None]],
        set[str],
    ]:
        rows = self._conn.execute(
            f"SELECT m.* FROM memories m WHERE {active}{visible_sql}"
            " AND m.sensitivity = 'normal'"
            " AND (m.expires_at IS NULL OR m.expires_at > ?)"
            " AND EXISTS (SELECT 1 FROM json_each(m.tags) je"
            " WHERE LOWER(CAST(je.value AS TEXT)) = 'playbook')"
            " AND ((m.scope = 'project' AND m.scope_key = ?)"
            " OR (m.scope = 'shared' AND EXISTS (SELECT 1 FROM json_each(m.tags) je"
            " WHERE LOWER(CAST(je.value AS TEXT)) = ?)))"
            f"{branch_sql}",
            (*visible_params, now, project, f"applies-to-{project}", *branch_params),
        ).fetchall()
        if not rows:
            return [], [], set()
        stats = playbook_feedback_stats(self, [str(r["id"]) for r in rows])
        matched: list[tuple[float, Any, BubbleItem]] = []
        demoted_ids: set[str] = set()
        for row in rows:
            mid = str(row["id"])
            fb = stats.get(mid, {"right": 0, "wrong": 0, "win_rate": 0.5})
            if int(fb["wrong"]) > int(fb["right"]) + 1:
                demoted_ids.add(mid)
                continue
            prow = _plain_row(row)
            pb = parse_playbook(prow)
            lex = playbook_lexical_score(topic, pb)
            if lex <= 0.0:
                continue
            matched.append((lex * float(fb["win_rate"]), prow, item_from_row(prow)))
        matched.sort(key=lambda t: (-t[0], str(t[1]["id"])))
        pb_core: list[tuple[str, BubbleItem, str | None]] = []
        pb_details: list[tuple[str, BubbleItem, str | None]] = []
        for _score, row, item in matched:
            is_owner_gov = (
                row["provenance"] == "owner_words"
                and row["kind"] in ("rule", "decision")
                and not row["note"]
            )
            entry = (str(row["id"]), item, row["subject"])
            if is_owner_gov:
                if "decisions" not in denied:
                    pb_core.append(entry)
            else:
                pb_details.append(entry)
        return pb_core, pb_details, demoted_ids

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
        return [(r["id"], item_from_row(_plain_row(r)), r["subject"]) for r in rows[:_BUBBLE_TAG_LIMIT]], len(rows) > _BUBBLE_TAG_LIMIT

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


def promote_branch(
    store: Any,
    *,
    project: str,
    branch: str,
    source_bot: str,
    client_id: str = "fleet",
    dry_run: bool = False,
) -> dict[str, Any]:
    """Promote active visible `branch:<branch>` rows in `project` into base project scope."""
    if getattr(store, "db_path", None) is None and callable(getattr(store, "promote_branch", None)):
        return dict(
            store.promote_branch(
                project=project,
                branch=branch,
                source_bot=source_bot,
                client_id=client_id,
                dry_run=dry_run,
            )
        )

    from recallkeeper_mcp.bots import require_bot
    from recallkeeper_mcp.receipts import new_key, utc_now

    base_project, parsed_branch = split_project_branch(f"{project}@{branch}")
    assert parsed_branch is not None
    bot = require_bot(source_bot)
    projects = _projects_of(client_id)
    if projects is not None and base_project not in projects:
        allowed = ", ".join(sorted(projects)) or "none"
        raise ValueError(
            f"Token client {client_id!r} may not use project {base_project!r}; "
            f"allowed projects: {allowed}."
        )
    branch_tag = f"branch:{parsed_branch}"

    def _collect() -> tuple[list[Any], list[tuple[Any, list[str], set[str]]], list[Any], list[str]]:
        now_iso = utc_now()
        with call_scope(base_project, None):
            visible_sql, visible_params = store._visible_clause(bot, client_id)
        rows = store._conn.execute(
            "SELECT m.* FROM memories m"
            " WHERE m.forgotten_at IS NULL AND m.superseded_by IS NULL AND m.hidden_by IS NULL"
            " AND (m.expires_at IS NULL OR m.expires_at > ?)"
            f" AND m.scope = 'project' AND m.scope_key = ?{visible_sql}"
            " AND EXISTS (SELECT 1 FROM json_each(m.tags) je"
            " WHERE LOWER(CAST(je.value AS TEXT)) = ?)"
            " ORDER BY m.created_at ASC, m.rowid ASC",
            (now_iso, base_project, *visible_params, branch_tag),
        ).fetchall()
        plan: list[tuple[Any, list[str], set[str]]] = []
        skipped_held: list[str] = []
        singletons: set[str] = set()
        for row in rows:
            if row["legal_hold"]:
                skipped_held.append(str(row["id"]))
                continue
            try:
                raw_tags = json.loads(row["tags"] or "[]")
            except ValueError:
                raw_tags = []
            new_tags = [str(t) for t in raw_tags if str(t).strip().lower() != branch_tag]
            hit_singletons = {
                str(t).strip().lower() for t in new_tags if str(t).strip().lower() in _PROMOTE_SINGLETON_TAGS
            }
            singletons |= hit_singletons
            plan.append((row, new_tags, hit_singletons))

        base_rows: list[Any] = []
        if singletons:
            marks = ",".join("?" * len(singletons))
            with call_scope(base_project, None):
                bvis_sql, bvis_params = store._visible_clause(bot, client_id)
            candidates = store._conn.execute(
                "SELECT m.* FROM memories m"
                " WHERE m.forgotten_at IS NULL AND m.superseded_by IS NULL AND m.hidden_by IS NULL"
                " AND (m.expires_at IS NULL OR m.expires_at > ?)"
                f" AND m.scope = 'project' AND m.scope_key = ?{bvis_sql}"
                " AND NOT EXISTS (SELECT 1 FROM json_each(m.tags) je"
                " WHERE LOWER(CAST(je.value AS TEXT)) LIKE 'branch:%')"
                " AND EXISTS (SELECT 1 FROM json_each(m.tags) je"
                f" WHERE LOWER(CAST(je.value AS TEXT)) IN ({marks}))"
                " ORDER BY m.created_at ASC, m.rowid ASC",
                (now_iso, base_project, *bvis_params, *sorted(singletons)),
            ).fetchall()
            for crow in candidates:
                if crow["legal_hold"]:
                    skipped_held.append(str(crow["id"]))
                else:
                    base_rows.append(crow)
        return rows, plan, base_rows, skipped_held

    with store._read_scope():
        _rows, plan, base_rows, skipped_held = _collect()

    if dry_run:
        return {
            "project": base_project,
            "branch": parsed_branch,
            "dry_run": True,
            "promoted": len(plan),
            "superseded_base": len(base_rows),
            "skipped_legal_hold": skipped_held,
            "items": [
                {"old_id": str(row["id"]), "new_id": None, "tags": new_tags}
                for row, new_tags, _s in plan
            ],
            "receipt_key": None,
        }

    if not plan:
        return {
            "project": base_project,
            "branch": parsed_branch,
            "dry_run": False,
            "promoted": 0,
            "superseded_base": 0,
            "skipped_legal_hold": skipped_held,
            "items": [],
            "receipt_key": None,
        }

    vectors = {
        str(row["id"]): store._embed_foreground(str(_plain_row(row)["content"]))
        for row, _nt, _s in plan
    }
    promoted_items: list[dict[str, Any]] = []
    superseded_base_ids: list[str] = []
    with store._hold_write_lock():
        with store._write_transaction():
            _rows, plan, base_rows, skipped_held = _collect()
            if not plan:
                return {
                    "project": base_project,
                    "branch": parsed_branch,
                    "dry_run": False,
                    "promoted": 0,
                    "superseded_base": 0,
                    "skipped_legal_hold": skipped_held,
                    "items": [],
                    "receipt_key": None,
                }
            new_by_singleton: dict[str, str] = {}
            memory_ids: list[str] = []
            for row, new_tags, hit_singletons in plan:
                old_id = str(row["id"])
                use_kind = "note" if row["note"] else str(row["kind"])
                vec = vectors.get(old_id)
                # Hide old_id only within this atomic transaction so identical
                # text promotes to a new base row instead of self-deduping back
                # onto the branch row; line 1097 still calls _mark_superseded.
                store._conn.execute(
                    "UPDATE memories SET hidden_by = ? WHERE id = ? AND hidden_by IS NULL",
                    (old_id, old_id),
                )
                try:
                    out = store._remember_detailed_in_tx(
                        str(_plain_row(row)["content"]),
                        use_kind,
                        bot,
                        tags=new_tags,
                        subject=row["subject"],
                        provenance=row["provenance"],
                        source_ref=row["source_ref"],
                        sensitivity=row["sensitivity"],
                        supersedes_id=old_id,
                        client_id=client_id,
                        skip_secret_check=True,
                        inherit_entities_from=old_id,
                        vector=vec,
                        write_scope=WriteScope("project", base_project, row["expires_at"]),
                        principal=row["principal"],
                        valid_from=row_get(row, "valid_from"),
                        valid_until=row_get(row, "valid_until"),
                    )
                finally:
                    store._conn.execute(
                        "UPDATE memories SET hidden_by = NULL WHERE id = ? AND hidden_by = ?",
                        (old_id, old_id),
                    )
                new_id = str(out["id"])
                for stag in hit_singletons:
                    new_by_singleton[stag] = new_id
                promoted_items.append({"old_id": old_id, "new_id": new_id, "tags": new_tags})
                memory_ids.extend([old_id, new_id])

            for crow in base_rows:
                base_id = str(crow["id"])
                try:
                    ctags = {str(t).strip().lower() for t in json.loads(crow["tags"] or "[]")}
                except ValueError:
                    ctags = set()
                successor = next(
                    (new_by_singleton[s] for s in _PROMOTE_SINGLETON_TAGS if s in ctags and s in new_by_singleton),
                    None,
                )
                if successor is None or successor == base_id:
                    continue
                cur = store._conn.execute(
                    "UPDATE memories SET superseded_by = ? "
                    "WHERE id = ? AND forgotten_at IS NULL AND superseded_by IS NULL AND legal_hold = 0",
                    (successor, base_id),
                )
                if cur.rowcount == 1:
                    superseded_base_ids.append(base_id)
                    memory_ids.append(base_id)

            ids_json = json.dumps(sorted(set(memory_ids)))
            ref_obj = {
                "project": base_project,
                "branch": parsed_branch,
                "promoted": promoted_items,
                "superseded_base": superseded_base_ids,
            }
            ref_json = json.dumps(ref_obj, sort_keys=True)
            receipt_key = new_key(f"receipt\x00branch_promoted\x00{ids_json}\x00{ref_json}")
            store._conn.execute(
                "INSERT INTO auto_changes (key, created_at, kind, description, memory_ids, ref, actor) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    receipt_key,
                    utc_now(),
                    "branch_promoted",
                    f"Promoted {len(promoted_items)} note(s) from branch '{parsed_branch}' into project '{base_project}'.",
                    ids_json,
                    ref_json,
                    bot,
                ),
            )
    return {
        "project": base_project,
        "branch": parsed_branch,
        "dry_run": False,
        "promoted": len(promoted_items),
        "superseded_base": len(superseded_base_ids),
        "skipped_legal_hold": skipped_held,
        "items": promoted_items,
        "receipt_key": receipt_key,
    }
