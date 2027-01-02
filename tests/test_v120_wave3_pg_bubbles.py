"""Wave 3B: Postgres parity tests for branch bubbles, blocked-by readiness, playbooks, and promote_branch."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pytest

from recallkeeper_mcp.bubbles import BUBBLE_PRIORITY_TAGS, BubbleItem, BubbleV1
from recallkeeper_mcp.embeddings import EmbeddingService
from recallkeeper_mcp.postgres_backend import PostgresMemoryStore
from recallkeeper_mcp.scopes import WriteScope


class _Emb3(EmbeddingService):
    def embed_one(self, text: str) -> Any:
        val = float(max(1, len(text)))
        return np.array([val, 1.0, 0.5], dtype=np.float32)


@dataclass
class _PgBubbleState:
    memories: dict[str, dict[str, Any]] = field(default_factory=dict)
    entities: dict[str, dict[str, Any]] = field(default_factory=dict)
    memory_entities: list[tuple[str, str, str]] = field(default_factory=list)
    feedback: list[dict[str, Any]] = field(default_factory=list)
    auto_changes: dict[str, dict[str, Any]] = field(default_factory=dict)
    queries: list[str] = field(default_factory=list)
    _next_fb_id: int = 1
    _next_ac_id: int = 1


def _row_tags(row: dict[str, Any]) -> list[str]:
    raw = row.get("tags")
    if isinstance(raw, list):
        return [str(t) for t in raw]
    if isinstance(raw, str):
        try:
            loaded = json.loads(raw)
        except ValueError:
            return []
        return [str(t) for t in loaded] if isinstance(loaded, list) else []
    return []


class _PgBubbleCursor:
    def __init__(self, state: _PgBubbleState) -> None:
        self._s = state
        self._rows: list[dict[str, Any]] = []
        self.rowcount: int = 0

    def execute(self, sql: str, params: Any = ()) -> None:
        norm = " ".join(sql.split())
        self._s.queries.append(norm)
        plist = list(params or ())
        self.rowcount = 0
        if norm.startswith(("CREATE ", "ALTER ", "DROP ", "SET ", "DO ")):
            self._rows = []
            return
        if norm.startswith("SELECT * FROM rejected_values"):
            self._rows = []
            return
        if norm.startswith("SELECT id, name, aliases FROM entities"):
            self._rows = [
                {"id": e["id"], "name": e["name"], "aliases": e["aliases"]}
                for e in self._s.entities.values()
            ]
            return
        if norm.startswith("SELECT * FROM entities WHERE id = %s"):
            e = self._s.entities.get(str(params[0]))
            self._rows = [dict(e)] if e else []
            return
        if norm.startswith("SELECT entity_id FROM memory_entities WHERE memory_id = %s"):
            mid = str(plist[0])
            self._rows = [{"entity_id": e} for m, e, _s in self._s.memory_entities if m == mid]
            return
        if norm.startswith("INSERT INTO memories"):
            cols = [c.strip() for c in norm.split("(", 1)[1].split(")", 1)[0].split(",")]
            row = dict(zip(cols, plist, strict=False))
            row.setdefault("superseded_by", None)
            row.setdefault("forgotten_at", None)
            row.setdefault("hidden_by", None)
            row.setdefault("legal_hold", 0)
            row.setdefault("expires_at", None)
            self._s.memories[str(row["id"])] = row
            self.rowcount = 1
            self._rows = []
            return
        if norm.startswith("SELECT * FROM memories WHERE id = %s"):
            r = self._s.memories.get(str(plist[0]))
            self._rows = [dict(r)] if r else []
            return
        if norm.startswith("SELECT m.* FROM memories m WHERE m.content_hash"):
            ch = str(plist[0])
            rows = [
                dict(r)
                for r in self._s.memories.values()
                if r.get("content_hash") == ch
                and r.get("forgotten_at") is None
                and r.get("superseded_by") is None
                and r.get("hidden_by") is None
            ]
            if "AND m.scope = %s AND m.scope_key IS NOT DISTINCT FROM %s" in norm:
                tok = "AND m.scope = %s AND m.scope_key IS NOT DISTINCT FROM %s"
                idx = norm[: norm.index(tok)].count("%s")
                want_sc, want_sk = str(plist[idx]), plist[idx + 1]
                rows = [
                    r
                    for r in rows
                    if r.get("scope") == want_sc and r.get("scope_key") == want_sk
                ]
            if "ARRAY_AGG(DISTINCT LOWER(t)" in norm:
                tok = "= ARRAY["
                tail = norm[norm.index(tok) + len(tok) :]
                n_tags = tail.split("]", 1)[0].count("%s")
                want_bset = {str(p).lower() for p in plist[-n_tags:]} if n_tags else set()
                rows = [
                    r
                    for r in rows
                    if {t.lower() for t in _row_tags(r) if t.lower().startswith("branch:")}
                    == want_bset
                ]
            elif "WHERE LEFT(LOWER(t), 7) = 'branch:'" in norm:
                rows = [
                    r
                    for r in rows
                    if not any(t.lower().startswith("branch:") for t in _row_tags(r))
                ]
            rows.sort(key=lambda r: (str(r.get("created_at") or ""), str(r["id"])))
            self._rows = rows[:1] if norm.endswith("LIMIT 1") else rows
            return
        if norm.startswith("UPDATE memories SET superseded_by = NULL WHERE id = %s"):
            r = self._s.memories.get(str(plist[0]))
            if r is not None:
                r["superseded_by"] = None
                self.rowcount = 1
            self._rows = []
            return
        if norm.startswith("UPDATE memories SET superseded_by = %s WHERE id = %s"):
            new_id, target_id = str(plist[0]), str(plist[1])
            r = self._s.memories.get(target_id)
            guard_ok = True
            if r is not None:
                if "superseded_by IS NULL" in norm and r.get("superseded_by") is not None:
                    guard_ok = False
                if "forgotten_at IS NULL" in norm and r.get("forgotten_at") is not None:
                    guard_ok = False
                if "legal_hold = 0" in norm and r.get("legal_hold"):
                    guard_ok = False
            if r is not None and guard_ok:
                r["superseded_by"] = new_id
                self.rowcount = 1
            self._rows = []
            return
        if norm.startswith("UPDATE memories SET forgotten_at = %s"):
            stamp, reason, by, target_id = plist[0], plist[1], plist[2], str(plist[3])
            r = self._s.memories.get(target_id)
            if (
                r is not None
                and r.get("forgotten_at") is None
                and ("superseded_by IS NULL" not in norm or r.get("superseded_by") is None)
                and ("legal_hold = 0" not in norm or not r.get("legal_hold"))
            ):
                r["forgotten_at"] = stamp
                r["forget_reason"] = reason
                r["forget_written_by"] = by
                self.rowcount = 1
            self._rows = []
            return
        if norm.startswith("INSERT INTO feedback"):
            created_at, rating, about, confidence, memory_id, note, written_by = plist
            fid = self._s._next_fb_id
            self._s._next_fb_id += 1
            self._s.feedback.append(
                {
                    "id": fid,
                    "created_at": created_at,
                    "rating": rating,
                    "about": about,
                    "confidence": confidence,
                    "memory_id": memory_id,
                    "note": note,
                    "written_by": written_by,
                }
            )
            self._rows = [{"id": fid}]
            return
        if norm.startswith("SELECT memory_id, rating, COUNT(*) AS cnt FROM feedback WHERE memory_id IN"):
            wanted = {str(x) for x in plist}
            counts: dict[tuple[str, str], int] = {}
            for fb in self._s.feedback:
                mid = str(fb.get("memory_id") or "")
                rating = str(fb.get("rating") or "")
                if mid in wanted:
                    counts[(mid, rating)] = counts.get((mid, rating), 0) + 1
            self._rows = [
                {"memory_id": mid, "rating": rating, "cnt": cnt}
                for (mid, rating), cnt in counts.items()
            ]
            return
        if norm.startswith("SELECT memory_ids FROM pending_review WHERE status = 'pending'"):
            self._rows = []
            return
        if norm.startswith("INSERT INTO auto_changes"):
            key, created_at, kind, description, memory_ids, ref, actor = plist
            acid = self._s._next_ac_id
            self._s._next_ac_id += 1
            self._s.auto_changes[str(key)] = {
                "id": acid,
                "key": str(key),
                "created_at": str(created_at),
                "kind": str(kind),
                "description": str(description),
                "memory_ids": str(memory_ids),
                "ref": str(ref),
                "actor": str(actor),
                "undone_at": None,
                "undone_by": None,
            }
            self.rowcount = 1
            self._rows = []
            return
        if norm.startswith("SELECT * FROM auto_changes WHERE key = %s"):
            ac = self._s.auto_changes.get(str(plist[0]))
            self._rows = [dict(ac)] if ac else []
            return
        if norm.startswith("SELECT * FROM auto_changes"):
            rows = list(reversed(list(self._s.auto_changes.values())))
            if "WHERE kind = %s" in norm:
                want_kind = str(plist[0])
                rows = [r for r in rows if r["kind"] == want_kind]
            self._rows = [dict(r) for r in rows]
            return
        if norm.startswith("UPDATE auto_changes SET undone_at = %s"):
            stamp, by, key = plist[0], plist[1], str(plist[2])
            if key in self._s.auto_changes:
                self._s.auto_changes[key]["undone_at"] = stamp
                self._s.auto_changes[key]["undone_by"] = by
                self.rowcount = 1
            self._rows = []
            return
        if "m.embedding <=> %s::vector" in norm:
            self._rows = [
                {**r, "cosine": 0.8}
                for r in self._s.memories.values()
                if r.get("forgotten_at") is None
                and r.get("superseded_by") is None
                and r.get("hidden_by") is None
            ]
            return
        if "plainto_tsquery" in norm:
            q = str(plist[0]).lower()
            self._rows = [
                {**r, "rank": 0.4}
                for r in self._s.memories.values()
                if r.get("forgotten_at") is None
                and r.get("superseded_by") is None
                and r.get("hidden_by") is None
                and q in str(r.get("content") or "").lower()
            ]
            return
        if norm.startswith("SELECT m.* FROM memories m WHERE "):
            rows = [
                dict(r)
                for r in self._s.memories.values()
                if r.get("forgotten_at") is None
                and r.get("superseded_by") is None
                and r.get("hidden_by") is None
            ]
            if "m.sensitivity = 'normal'" in norm:
                rows = [r for r in rows if str(r.get("sensitivity") or "normal") == "normal"]
            gov_clause = (
                "AND m.provenance = 'owner_words' AND m.kind IN ('rule', 'decision') "
                "AND COALESCE(m.note, 0) = 0"
            )
            if (
                f"{gov_clause} ORDER BY" in norm
                or f"{gov_clause} AND m.scope = 'shared'" in norm
            ):
                rows = [
                    r
                    for r in rows
                    if str(r.get("provenance") or "") == "owner_words"
                    and r.get("kind") in ("rule", "decision")
                    and not r.get("note")
                ]
            if "AND m.scope = 'project' AND m.scope_key = %s" in norm:
                tok = "m.scope = 'project' AND m.scope_key = %s"
                want_proj = str(plist[norm[: norm.index(tok)].count("%s")])
                rows = [r for r in rows if r.get("scope") == "project" and r.get("scope_key") == want_proj]
            elif "m.scope = 'project' AND m.scope_key <> %s" in norm:
                tok = "m.scope_key <> %s"
                excl = str(plist[norm[: norm.index(tok)].count("%s")])
                rows = [r for r in rows if r.get("scope") == "project" and r.get("scope_key") != excl]
            elif "AND m.scope = 'project'" in norm:
                rows = [r for r in rows if r.get("scope") == "project"]
            elif "AND m.scope = 'shared'" in norm:
                rows = [r for r in rows if str(r.get("scope") or "shared") == "shared"]
            if "LOWER(t) = 'playbook'" in norm:
                rows = [r for r in rows if "playbook" in {t.lower() for t in _row_tags(r)}]
            for m in re.finditer(r"LOWER\(t\) = %s", norm):
                val = str(plist[norm[: m.start()].count("%s")]).lower()
                if val.startswith("applies-to-"):
                    rows = [r for r in rows if val in {t.lower() for t in _row_tags(r)}]
            if "OR EXISTS (SELECT 1 FROM jsonb_array_elements_text(m.tags) t WHERE LOWER(t) = %s)" in norm:
                tok = "OR EXISTS (SELECT 1 FROM jsonb_array_elements_text(m.tags) t WHERE LOWER(t) = %s)"
                want_btag = str(plist[norm[: norm.index(tok)].count("%s")]).lower()
                rows = [
                    r
                    for r in rows
                    if not any(t.lower().startswith("branch:") for t in _row_tags(r))
                    or want_btag in {t.lower() for t in _row_tags(r)}
                ]
            elif "WHERE LEFT(LOWER(t), 7) = 'branch:'" in norm:
                rows = [r for r in rows if not any(t.lower().startswith("branch:") for t in _row_tags(r))]
            if "AND (EXISTS (SELECT 1 FROM jsonb_array_elements_text(m.tags) t WHERE LOWER(t) = %s)" in norm:
                prio_set = {t.lower() for t in BUBBLE_PRIORITY_TAGS}
                rows = [r for r in rows if {t.lower() for t in _row_tags(r)} & prio_set]
                rank_map = {t.lower(): i for i, t in enumerate(BUBBLE_PRIORITY_TAGS)}
                rows.sort(
                    key=lambda r: (
                        min((rank_map[t.lower()] for t in _row_tags(r) if t.lower() in rank_map), default=99),
                        -int(str(r.get("created_at") or "").replace("-", "").replace(":", "").replace("T", "")[:14] or 0),
                        str(r["id"]),
                    )
                )
            self._rows = rows
            return
        raise AssertionError(f"Unexpected SQL: {norm}")

    def fetchone(self) -> dict[str, Any] | None:
        return self._rows[0] if self._rows else None

    def fetchall(self) -> list[dict[str, Any]]:
        return list(self._rows)


class _PgBubbleConn:
    def __init__(self, state: _PgBubbleState) -> None:
        self._s = state

    def cursor(self) -> _PgBubbleCursor:
        return _PgBubbleCursor(self._s)

    def commit(self) -> None:
        return None

    def rollback(self) -> None:
        return None

    def close(self) -> None:
        return None


def _make_pg(state: _PgBubbleState) -> PostgresMemoryStore:
    emb = _Emb3(model_name="emb3", enabled=True, _model=object(), provider="fastembed")
    return PostgresMemoryStore(
        "postgresql://u@localhost/rk",
        emb,
        connect_fn=lambda _u: _PgBubbleConn(state),
        init_schema=True,
        vector_dim=3,
    )


def test_pg_bubble_branch_overlay_singleton_override_and_cursors() -> None:
    state = _PgBubbleState()
    pg = _make_pg(state)
    try:
        scope = WriteScope("project", "alpha")
        pg.remember_detailed(
            "Ship v1 core.", "note", "robin", tags=["goal"], write_scope=scope, created_at="2026-01-01T00:00:00+00:00"
        )
        pg.remember_detailed(
            "Base WIP state.", "note", "robin", tags=["current-state"], write_scope=scope, created_at="2026-01-01T00:01:00+00:00"
        )
        pg.remember_detailed(
            "Write base docs.", "note", "robin", tags=["next-step"], write_scope=scope, created_at="2026-01-01T00:02:00+00:00"
        )
        pg.remember_detailed(
            "Ship OAuth goal.", "note", "robin", tags=["goal", "branch:feat/oauth"], write_scope=scope, created_at="2026-01-02T00:00:00+00:00"
        )
        pg.remember_detailed(
            "OAuth WIP state.", "note", "robin", tags=["current-state", "branch:feat/oauth"], write_scope=scope, created_at="2026-01-02T00:01:00+00:00"
        )
        pg.remember_detailed(
            "Add PKCE step.", "note", "robin", tags=["next-step", "branch:feat/oauth"], write_scope=scope, created_at="2026-01-02T00:02:00+00:00"
        )
        pg.remember_detailed(
            "Other branch secret.", "note", "robin", tags=["goal", "branch:feat/other"], write_scope=scope, created_at="2026-01-02T00:03:00+00:00"
        )

        base_bub = pg.bubble(project="alpha", topic="", viewer="robin", client_id="fleet")
        base_texts = [i["text"] for i in base_bub["details"]]
        assert set(base_bub.keys()) == set(BubbleV1.__annotations__.keys())
        assert all(set(i.keys()) <= set(BubbleItem.__annotations__.keys()) for i in base_bub["details"])
        assert "Ship v1 core." in base_texts
        assert "Ship OAuth goal." not in base_texts
        assert "Other branch secret." not in base_texts

        br_bub = pg.bubble(project="alpha@feat/oauth", topic="", viewer="robin", client_id="fleet")
        br_texts = [i["text"] for i in br_bub["details"]]
        assert "Ship OAuth goal." in br_texts
        assert "OAuth WIP state." in br_texts
        assert "Add PKCE step." in br_texts
        assert "Ship v1 core." not in br_texts
        assert "Base WIP state." not in br_texts
        assert "Write base docs." not in br_texts
        assert "Other branch secret." not in br_texts
        assert br_bub["cursor"] != base_bub["cursor"]

        unchanged = pg.bubble(
            project="alpha@feat/oauth", topic="", viewer="robin", client_id="fleet", since=br_bub["cursor"]
        )
        assert unchanged["mode"] == "unchanged"

        for bad in ("alpha@", "alpha@bad branch", "alpha@../x", "alpha@a/.."):
            with pytest.raises(ValueError):
                pg.bubble(project=bad, topic="", viewer="robin", client_id="fleet")
    finally:
        pg.close()


def test_pg_bubble_blocked_by_readiness_ordering() -> None:
    state = _PgBubbleState()
    pg = _make_pg(state)
    try:
        scope = WriteScope("project", "alpha")
        pg.remember_detailed(
            "Migration blocked.", "note", "robin", tags=["blocker", "blocker:db-mig"], subject="auth-gate", write_scope=scope, created_at="2026-01-01T00:00:00+00:00"
        )
        pg.remember_detailed(
            "Older unblocked step.", "note", "robin", tags=["next-step", "step:ready"], write_scope=scope, created_at="2026-01-01T00:01:00+00:00"
        )
        pg.remember_detailed(
            "Newer blocked step.", "note", "robin", tags=["next-step", "blocked-by:db-mig"], write_scope=scope, created_at="2026-01-01T00:05:00+00:00"
        )
        bub = pg.bubble(project="alpha", topic="", viewer="robin", client_id="fleet")
        steps = [i for i in bub["details"] if "next-step" in i["tags"]]
        assert [s["text"] for s in steps] == ["Older unblocked step.", "Newer blocked step."]
        assert steps[0]["unresolved"] is False
        assert steps[1]["unresolved"] is True

        # W3B-1: core owner_words blocker rule and multi-space subject normalization.
        pg.remember_detailed(
            "OAuth credentials missing.",
            "rule",
            "robin",
            provenance="owner_words",
            tags=["blocker"],
            subject="oauth   creds",
            write_scope=scope,
            created_at="2026-01-01T00:00:30+00:00",
        )
        pg.remember_detailed(
            "Step waiting on core blocker.",
            "note",
            "robin",
            tags=["next-step", "blocked-by:oauth creds"],
            write_scope=scope,
            created_at="2026-01-01T00:06:00+00:00",
        )
        bub2 = pg.bubble(project="alpha", topic="", viewer="robin", client_id="fleet")
        steps2 = [i for i in bub2["details"] if "next-step" in i["tags"]]
        assert [s["text"] for s in steps2] == [
            "Older unblocked step.",
            "Step waiting on core blocker.",
            "Newer blocked step.",
        ]
        assert steps2[0]["unresolved"] is False
        assert steps2[1]["unresolved"] is True
        assert steps2[2]["unresolved"] is True
    finally:
        pg.close()


def test_pg_bubble_playbook_trigger_and_feedback_demotion() -> None:
    state = _PgBubbleState()
    pg = PostgresMemoryStore(
        "postgresql://u@localhost/rk",
        EmbeddingService(model_name="unused", enabled=False),
        connect_fn=lambda _u: _PgBubbleConn(state),
        init_schema=True,
        vector_dim=3,
    )
    try:
        scope = WriteScope("project", "alpha")
        pb_good = pg.remember_detailed(
            "Playbook: Deploy API\nTrigger: deploy\nSteps:\n1. Build image.",
            "note",
            "robin",
            tags=["playbook", "playbook:deploy-api", "trigger:deploy"],
            write_scope=scope,
            created_at="2026-01-01T00:00:00+00:00",
        )
        pb_bad = pg.remember_detailed(
            "Playbook: Legacy Deploy\nTrigger: deploy\nSteps:\n1. Push tarball.",
            "note",
            "robin",
            tags=["playbook", "playbook:deploy-old", "trigger:deploy"],
            write_scope=scope,
            created_at="2026-01-01T00:01:00+00:00",
        )
        pg.feedback(rating="right", about="recall", memory_id=pb_good["id"], viewer="robin", client_id="fleet")
        pg.feedback(rating="right", about="recall", memory_id=pb_good["id"], viewer="robin", client_id="fleet")
        pg.feedback(rating="wrong", about="recall", memory_id=pb_bad["id"], viewer="robin", client_id="fleet")
        pg.feedback(rating="wrong", about="recall", memory_id=pb_bad["id"], viewer="robin", client_id="fleet")

        counts = pg.feedback_counts([pb_good["id"], pb_bad["id"]])
        assert counts[pb_good["id"]]["right"] == 2
        assert counts[pb_bad["id"]]["wrong"] == 2

        bub = pg.bubble(project="alpha", topic="deploy service", viewer="robin", client_id="fleet")
        texts = [i["text"] for i in bub["details"]]
        assert any("Deploy API" in t for t in texts)
        assert not any("Legacy Deploy" in t for t in texts)
        assert "Deploy API" in texts[0]

        bub_other = pg.bubble(project="alpha", topic="billing invoice", viewer="robin", client_id="fleet")
        assert bub_other["details"] == []

        # W3B-3: short 1-2 char topics must not substring-match trigger tags.
        from recallkeeper_mcp.postgres_ops import _playbook_match_key, _playbook_tokens

        pb_row = {"content": "Playbook: Deploy API\nTrigger: deploy api"}
        pb_tags = ["playbook", "trigger:deploy api"]
        assert _playbook_match_key(pb_row, pb_tags, "a", _playbook_tokens("a")) is None
        assert _playbook_match_key(pb_row, pb_tags, "de", _playbook_tokens("de")) is None
        assert _playbook_match_key(pb_row, pb_tags, "dep", _playbook_tokens("dep")) is None
        assert _playbook_match_key(pb_row, pb_tags, "deploy", _playbook_tokens("deploy")) is not None
        assert pg.bubble(project="alpha", topic="z", viewer="robin", client_id="fleet")["details"] == []
        assert pg.bubble(project="alpha", topic="qx", viewer="robin", client_id="fleet")["details"] == []
    finally:
        pg.close()


def test_pg_promote_branch_dry_run_live_and_undo() -> None:
    state = _PgBubbleState()
    pg = _make_pg(state)
    try:
        scope = WriteScope("project", "alpha")
        base_goal = pg.remember_detailed(
            "Old goal.", "note", "robin", tags=["goal"], write_scope=scope, created_at="2026-01-01T00:00:00+00:00"
        )
        base_state = pg.remember_detailed(
            "Old state.", "note", "robin", tags=["current-state"], write_scope=scope, created_at="2026-01-01T00:01:00+00:00"
        )
        br_goal = pg.remember_detailed(
            "OAuth goal.", "note", "robin", tags=["goal", "branch:feat/oauth"], write_scope=scope, created_at="2026-01-02T00:00:00+00:00"
        )
        br_state = pg.remember_detailed(
            "OAuth state.", "note", "robin", tags=["current-state", "branch:feat/oauth"], write_scope=scope, created_at="2026-01-02T00:01:00+00:00"
        )
        pg.remember_detailed(
            "Ship PKCE.", "note", "robin", tags=["next-step", "branch:feat/oauth"], write_scope=scope, created_at="2026-01-02T00:02:00+00:00"
        )

        expected_keys = {
            "project",
            "branch",
            "dry_run",
            "promoted",
            "superseded_base",
            "skipped_legal_hold",
            "items",
            "receipt_key",
        }
        held_state = pg.remember_detailed(
            "Held base state.", "note", "robin", tags=["current-state"], write_scope=scope, created_at="2026-01-01T00:01:30+00:00"
        )
        state.memories[held_state["id"]]["legal_hold"] = 1

        dry = pg.promote_branch(project="alpha", branch="feat/oauth", source_bot="robin", dry_run=True)
        assert set(dry.keys()) == expected_keys
        assert dry["dry_run"] is True
        assert dry["promoted"] == 3
        assert dry["superseded_base"] == 2
        assert dry["skipped_legal_hold"] == [held_state["id"]]
        assert dry["receipt_key"] is None
        assert len(dry["items"]) == 3
        assert all(item["new_id"] is None for item in dry["items"])
        assert state.memories[base_goal["id"]]["superseded_by"] is None
        assert state.memories[br_goal["id"]]["superseded_by"] is None

        live = pg.promote_branch(project="alpha", branch="feat/oauth", source_bot="robin", dry_run=False)
        assert set(live.keys()) == expected_keys
        assert live["dry_run"] is False
        assert live["promoted"] == 3
        assert live["superseded_base"] == 2
        assert live["skipped_legal_hold"] == [held_state["id"]]
        assert live["receipt_key"] is not None
        assert len(live["items"]) == 3
        assert all(item["new_id"] is not None for item in live["items"])
        assert state.memories[held_state["id"]]["superseded_by"] is None
        assert state.memories[br_goal["id"]]["superseded_by"] is not None
        assert state.memories[br_state["id"]]["superseded_by"] is not None
        assert state.memories[base_goal["id"]]["superseded_by"] is not None
        assert state.memories[base_state["id"]]["superseded_by"] is not None

        bub = pg.bubble(project="alpha", topic="", viewer="robin", client_id="fleet")
        texts = [i["text"] for i in bub["details"]]
        assert "OAuth goal." in texts
        assert "OAuth state." in texts
        assert "Ship PKCE." in texts
        assert "Old goal." not in texts
        assert "Old state." not in texts

        rcpts = pg.receipts(kind="branch_promoted", viewer="robin", client_id="fleet")
        assert rcpts["total"] == 1
        undone = pg.undo(live["receipt_key"], client_id="fleet", viewer="robin")
        assert undone["undone"] is True
        assert state.memories[base_goal["id"]]["superseded_by"] is None
        assert state.memories[br_goal["id"]]["superseded_by"] is None
    finally:
        pg.close()


def test_pg_exact_dup_scoped_by_branch_tags() -> None:
    state = _PgBubbleState()
    pg = _make_pg(state)
    try:
        scope = WriteScope("project", "alpha")
        base = pg.remember_detailed(
            "Current state: deploying oauth",
            "note",
            "robin",
            tags=["current-state"],
            write_scope=scope,
            created_at="2026-01-01T00:00:00+00:00",
        )
        base_dup = pg.remember_detailed(
            "Current state: deploying oauth",
            "note",
            "robin",
            tags=["current-state"],
            write_scope=scope,
            created_at="2026-01-01T00:01:00+00:00",
        )
        assert base_dup["duplicate"] is True
        assert base_dup["id"] == base["id"]

        br_a = pg.remember_detailed(
            "Current state: deploying oauth",
            "note",
            "robin",
            tags=["current-state", "branch:feat/a"],
            write_scope=scope,
            created_at="2026-01-01T00:02:00+00:00",
        )
        assert br_a.get("duplicate") is not True
        assert br_a["id"] != base["id"]
        assert _row_tags(state.memories[base["id"]]) == ["current-state"]
        assert _row_tags(state.memories[br_a["id"]]) == ["current-state", "branch:feat/a"]

        br_a_dup = pg.remember_detailed(
            "Current state: deploying oauth",
            "note",
            "robin",
            tags=["current-state", "branch:feat/a"],
            write_scope=scope,
            created_at="2026-01-01T00:03:00+00:00",
        )
        assert br_a_dup["duplicate"] is True
        assert br_a_dup["id"] == br_a["id"]

        br_b = pg.remember_detailed(
            "Current state: deploying oauth",
            "note",
            "robin",
            tags=["current-state", "branch:feat/b"],
            write_scope=scope,
            created_at="2026-01-01T00:04:00+00:00",
        )
        assert br_b.get("duplicate") is not True
        assert br_b["id"] not in {base["id"], br_a["id"]}
        assert _row_tags(state.memories[br_b["id"]]) == ["current-state", "branch:feat/b"]

        base_bub = pg.bubble(project="alpha", topic="", viewer="robin", client_id="fleet")
        assert any("deploying oauth" in i["text"] for i in base_bub["details"])
        assert any(
            "WHERE m.content_hash = %s" in q and "LEFT(LOWER(t), 7) = 'branch:'" in q
            for q in state.queries
        )
        from recallkeeper_mcp.postgres_backend import _pg_exact_branch_sql
        from recallkeeper_mcp.postgres_ops import _pg_branch_sql

        for sql_text, _sql_params in (
            _pg_exact_branch_sql([]),
            _pg_exact_branch_sql(["branch:feat/a", "branch:feat/b"]),
            _pg_branch_sql(None),
            _pg_branch_sql("feat/a"),
        ):
            assert re.findall(r"%(?![sbt%])", sql_text) == []
    finally:
        pg.close()
