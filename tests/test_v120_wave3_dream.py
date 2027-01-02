"""Tests for v1.2.0 Wave 3C: zero-LLM sleep-time consolidation (`dream`) and scheduler gating."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from recallkeeper_mcp import client_policy
from recallkeeper_mcp.benchmarks import run_all_benchmarks
from recallkeeper_mcp.client_policy import ClientPolicy, install_policies
from recallkeeper_mcp.dream import DUPLICATE_FLAG_TYPE, run_dream
from recallkeeper_mcp.embeddings import EmbeddingService
from recallkeeper_mcp.scheduler import (
    DEFAULT_DREAM_INTERVAL_SECONDS,
    MIN_DREAM_INTERVAL_SECONDS,
    Scheduler,
)
from recallkeeper_mcp.scopes import WriteScope, call_scope
from recallkeeper_mcp.sensitivity import RESTRICTED
from recallkeeper_mcp.site_profile import current_profile
from recallkeeper_mcp.store import MemoryStore


def _actors() -> tuple[str, str, str, str]:
    profile = current_profile()
    owner_id = profile.owner_id
    reg = sorted(profile.registry())
    privileged = profile.privileged_viewers()
    non_priv = [b for b in reg if b not in privileged and b != owner_id]
    priv_only = [b for b in reg if b in privileged and b != owner_id]
    worker_a = non_priv[0] if non_priv else owner_id
    worker_b = non_priv[1] if len(non_priv) > 1 else worker_a
    priv_bot = priv_only[0] if priv_only else owner_id
    return owner_id, worker_a, worker_b, priv_bot


def _open_store(tmp_path: Path, name: str = "dream.db") -> MemoryStore:
    return MemoryStore(tmp_path / name, EmbeddingService(model_name="none", enabled=False), allow_create=True)


def _snapshot_counts(store: MemoryStore) -> dict[str, int]:
    conn = store._conn
    return {
        "memories": int(conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]),
        "pending_review": int(conn.execute("SELECT COUNT(*) FROM pending_review").fetchone()[0]),
        "entity_relations": int(conn.execute("SELECT COUNT(*) FROM entity_relations").fetchone()[0]),
        "auto_changes": int(conn.execute("SELECT COUNT(*) FROM auto_changes").fetchone()[0]),
    }


def test_dream_dry_run_makes_no_writes(tmp_path: Path) -> None:
    _owner, worker_a, _worker_b, _priv = _actors()
    store = _open_store(tmp_path)
    try:
        store.add_entity("svc-alpha", "thing")
        store.add_entity("svc-beta", "thing")
        m1 = store.remember(
            "Staging worker pool timeout after deploy retry check",
            "fact",
            worker_a,
            subject="worker-retry",
            entities=["svc-alpha", "svc-beta"],
            tags=["failed-attempt"],
            write_scope=WriteScope("project", "proj-a"),
        )
        store.remember(
            "Staging worker pool timeout after deploy retry checks",
            "fact",
            worker_a,
            subject="worker-retry",
            entities=["svc-alpha", "svc-beta"],
            tags=["current-state"],
            write_scope=WriteScope("project", "proj-a"),
        )
        # Clear any auto-extracted edge so co-occurrence discovery has work to propose.
        store._conn.execute("DELETE FROM entity_relations")
        store._conn.commit()
        assert m1

        before = _snapshot_counts(store)
        res = run_dream(store, project="proj-a", dry_run=True)
        after = _snapshot_counts(store)

        assert res["dry_run"] is True
        assert res["duplicates_flagged"] == 1
        assert res["relations_proposed"] == 1
        assert res["playbook_drafts"] == 1
        assert res["receipt_key"] is None
        assert after == before
    finally:
        store.close()


def test_dream_duplicates_isolated_by_bucket_and_skip_owner_words(tmp_path: Path) -> None:
    owner_id, worker_a, _worker_b, priv_bot = _actors()
    store = _open_store(tmp_path)
    try:
        # Near-duplicates in different scopes/sensitivities must NEVER pair across buckets.
        store.remember(
            "Cache refresh job runs every five minutes on staging",
            "fact",
            worker_a,
            write_scope=WriteScope("project", "proj-a"),
        )
        store.remember(
            "Cache refresh job runs every five minutes on staging",
            "fact",
            worker_a,
            write_scope=WriteScope("project", "proj-b"),
        )
        store.remember(
            "Cache refresh job runs every five minutes on staging",
            "fact",
            owner_id,
            write_scope=WriteScope("private"),
        )
        store.remember(
            "Cache refresh job runs every five minutes on staging",
            "fact",
            priv_bot,
            sensitivity="medical",
            write_scope=WriteScope("project", "proj-a"),
        )

        # Two near-duplicate owner_words rows in proj-a must NEVER be flagged.
        store.remember(
            "Owner rule: deploy checklist stays read only during freeze week",
            "rule",
            owner_id,
            provenance="owner_words",
            source_ref="chat:1",
            write_scope=WriteScope("project", "proj-a"),
        )
        store.remember(
            "Owner rule: deploy checklist stays read only during freeze weeks",
            "rule",
            owner_id,
            provenance="owner_words",
            source_ref="chat:2",
            write_scope=WriteScope("project", "proj-a"),
        )

        # True near-duplicate pair inside identical (project, proj-a, normal) bucket.
        d1 = store.remember(
            "Billing sync retry limit is set to three attempts",
            "fact",
            worker_a,
            write_scope=WriteScope("project", "proj-a"),
        )
        d2 = store.remember(
            "Billing sync retry limit is set to three attempt",
            "fact",
            worker_a,
            write_scope=WriteScope("project", "proj-a"),
        )

        res1 = run_dream(store)
        assert res1["duplicates_flagged"] == 1

        flags = store._conn.execute(
            "SELECT flag_type, memory_ids, status FROM pending_review"
        ).fetchall()
        assert len(flags) == 1
        assert flags[0]["flag_type"] == DUPLICATE_FLAG_TYPE
        assert json.loads(flags[0]["memory_ids"]) == sorted([d1, d2])
        assert flags[0]["status"] == "pending"

        # Rerun is idempotent (even after dismissal).
        store._conn.execute("UPDATE pending_review SET status = 'dismissed'")
        store._conn.commit()
        res2 = run_dream(store)
        assert res2["duplicates_flagged"] == 0
        count = store._conn.execute("SELECT COUNT(*) FROM pending_review").fetchone()[0]
        assert count == 1
    finally:
        store.close()


def test_dream_cooccurrence_relations_isolated_and_non_oracle(tmp_path: Path) -> None:
    owner_id, worker_a, _worker_b, priv_bot = _actors()
    store = _open_store(tmp_path)
    prior_policies = dict(client_policy._REGISTRY)
    try:
        install_policies(
            {
                "fleet": ClientPolicy(
                    client_id="fleet",
                    allowed_bots=frozenset({owner_id, worker_a, priv_bot}),
                    owner_words=True,
                    sensitivity_read=frozenset(RESTRICTED),
                    write=True,
                    tools_denied=frozenset(),
                    role="admin",
                ),
                "tenant-b": ClientPolicy(
                    client_id="tenant-b",
                    allowed_bots=frozenset({worker_a}),
                    owner_words=False,
                    sensitivity_read=frozenset(),
                    write=True,
                    tools_denied=frozenset(),
                    projects=frozenset({"proj-b"}),
                    role="member",
                ),
            }
        )
        store.add_entity("hub-x", "thing")
        store.add_entity("hub-y", "thing")
        store.add_entity("priv-a", "thing")
        store.add_entity("priv-b", "thing")

        # Cross-bucket single occurrences must NOT combine into a co-occurrence edge.
        store.remember(
            "Cross bucket note one links hub-x and hub-y",
            "fact",
            worker_a,
            entities=["hub-x", "hub-y"],
            write_scope=WriteScope("project", "proj-a"),
        )
        store.remember(
            "Cross bucket note two links hub-x and hub-y",
            "fact",
            worker_a,
            entities=["hub-x", "hub-y"],
            write_scope=WriteScope("project", "proj-b"),
        )

        # Two medical rows in proj-a share priv-a and priv-b.
        med1 = store.remember(
            "Clinical note one references priv-a and priv-b dosage",
            "fact",
            priv_bot,
            entities=["priv-a", "priv-b"],
            sensitivity="medical",
            write_scope=WriteScope("project", "proj-a"),
        )
        med2 = store.remember(
            "Clinical note two references priv-a and priv-b checkup",
            "fact",
            priv_bot,
            entities=["priv-a", "priv-b"],
            sensitivity="medical",
            write_scope=WriteScope("project", "proj-a"),
        )
        store._conn.execute("DELETE FROM entity_relations")
        store._conn.commit()

        res = run_dream(store)
        assert res["relations_proposed"] == 1

        rel_rows = store._conn.execute(
            "SELECT source_entity, relation, target_entity, memory_id FROM entity_relations"
        ).fetchall()
        assert len(rel_rows) == 1
        assert rel_rows[0]["relation"] == "related_to"
        assert {rel_rows[0]["source_entity"], rel_rows[0]["target_entity"]} == {"priv-a", "priv-b"}
        assert rel_rows[0]["memory_id"] in {med1, med2}

        # Owner sees the edge; restricted tenant-b must NOT see it.
        owner_nb = store.entity_neighbors("priv-a", hops=1, viewer=owner_id, client_id="fleet")
        assert any(item["entity"] == "priv-b" for item in owner_nb)
        with call_scope("proj-b", None, None):
            restricted_nb = store.entity_neighbors(
                "priv-a", hops=1, viewer=worker_a, client_id="tenant-b"
            )
            assert restricted_nb == []
    finally:
        install_policies(prior_policies)
        store.close()


def test_dream_playbook_draft_receipt_undo_and_idempotency(tmp_path: Path) -> None:
    owner_id, worker_a, _worker_b, _priv = _actors()
    store = _open_store(tmp_path)
    try:
        store.add_entity("oauth-gateway", "thing")
        store.remember(
            "Increasing idle timeout alone still dropped oauth callbacks",
            "note",
            worker_a,
            subject="oauth-callback-fix",
            entities=["oauth-gateway"],
            tags=["failed-attempt"],
            write_scope=WriteScope("project", "proj-alpha"),
        )
        store.remember(
            "Enable sticky session cookies on the ingress pool to fix callbacks",
            "note",
            worker_a,
            subject="oauth-callback-fix",
            entities=["oauth-gateway"],
            tags=["current-state"],
            write_scope=WriteScope("project", "proj-alpha"),
        )
        # owner_words failed-attempt on another subject must not produce a draft.
        store.remember(
            "Owner tried raising memory limit for exporter task",
            "note",
            owner_id,
            subject="exporter-mem",
            tags=["failed-attempt"],
            provenance="owner_words",
            source_ref="chat:5",
            write_scope=WriteScope("project", "proj-alpha"),
        )
        store.remember(
            "Lowered batch size for exporter task",
            "note",
            worker_a,
            subject="exporter-mem",
            tags=["current-state"],
            write_scope=WriteScope("project", "proj-alpha"),
        )

        res1 = run_dream(store, project="proj-alpha")
        assert res1["playbook_drafts"] == 1
        assert res1["receipt_key"] is not None

        draft_rows = store._conn.execute(
            "SELECT id, kind, note, provenance, tags, scope, scope_key, forgotten_at "
            "FROM memories WHERE tags LIKE '%playbook-draft%'"
        ).fetchall()
        assert len(draft_rows) == 1
        draft = draft_rows[0]
        assert draft["kind"] == "fact" or draft["note"] == 1
        assert draft["note"] == 1
        assert draft["provenance"] == "bot_inferred"
        assert draft["scope"] == "project"
        assert draft["scope_key"] == "proj-alpha"
        draft_tags = set(json.loads(draft["tags"]))
        assert {"playbook-draft", "dream-proposed"} <= draft_tags

        # Rerun is idempotent.
        res2 = run_dream(store, project="proj-alpha")
        assert res2["playbook_drafts"] == 0
        assert res2["receipt_key"] is None

        # Undo via receipt retires the draft and blocks recreating it.
        undone = store.undo(res1["receipt_key"], client_id="fleet", viewer=owner_id)
        assert undone["undone"] is True
        forgotten = store._conn.execute(
            "SELECT forgotten_at FROM memories WHERE id = ?", (draft["id"],)
        ).fetchone()[0]
        assert forgotten is not None

        res3 = run_dream(store, project="proj-alpha")
        assert res3["playbook_drafts"] == 0
    finally:
        store.close()


def test_dream_playbook_draft_blocks_secrets_and_rejected_values(tmp_path: Path) -> None:
    owner_id, worker_a, _worker_b, _priv = _actors()
    store = _open_store(tmp_path)
    try:
        # 1) Legacy row containing a secret (injected after write via SQLite).
        sec_id = store.remember(
            "Attempted rotating webhook token manually",
            "note",
            worker_a,
            subject="webhook-secret-fix",
            tags=["failed-attempt"],
            write_scope=WriteScope("project", "proj-sec"),
        )
        store.remember(
            "Use managed key rotation for webhook endpoint",
            "note",
            worker_a,
            subject="webhook-secret-fix",
            tags=["current-state"],
            write_scope=WriteScope("project", "proj-sec"),
        )
        fake_secret = "sk_" + "live_" + "0123456789abcdef0123456789"
        store._conn.execute(
            "UPDATE memories SET content = ? WHERE id = ?",
            (f"Attempted hardcoded token {fake_secret} for webhook", sec_id),
        )
        store._conn.commit()

        # 2) Rejected value tombstone.
        wrong_id = store.remember(
            "Vendor surcharge fee is $999",
            "fact",
            worker_a,
            subject="surcharge-fix",
        )
        store.forget(wrong_id, "wrong amount", owner_id, "fleet", rejected=True)
        store.remember(
            "Tried paying vendor surcharge fee of $999",
            "note",
            worker_a,
            subject="surcharge-fix",
            tags=["failed-attempt"],
            write_scope=WriteScope("project", "proj-sec"),
        )
        r_id = store.remember(
            "Temporary placeholder note for surcharge fix",
            "note",
            worker_a,
            subject="surcharge-fix",
            tags=["current-state"],
            write_scope=WriteScope("project", "proj-sec"),
        )
        store._conn.execute(
            "UPDATE memories SET content = ? WHERE id = ?",
            ("Vendor surcharge fee is $999", r_id),
        )
        store._conn.commit()

        res = run_dream(store, project="proj-sec")
        assert res["playbook_drafts"] == 0
        assert res["skipped_secrets"] >= 1
        assert res["skipped_rejected"] >= 1
        draft_count = store._conn.execute(
            "SELECT COUNT(*) FROM memories WHERE tags LIKE '%playbook-draft%'"
        ).fetchone()[0]
        assert draft_count == 0
    finally:
        store.close()


def test_dream_max_proposals_cap(tmp_path: Path) -> None:
    _owner, worker_a, _worker_b, _priv = _actors()
    store = _open_store(tmp_path)
    try:
        for idx in range(3):
            store.remember(
                f"Service sample-{idx} startup check uses port 808{idx} retries",
                "fact",
                worker_a,
                write_scope=WriteScope("project", f"cap-{idx}"),
            )
            store.remember(
                f"Service sample-{idx} startup check uses port 808{idx} retry",
                "fact",
                worker_a,
                write_scope=WriteScope("project", f"cap-{idx}"),
            )
        res = run_dream(store, max_proposals=2)
        total = res["duplicates_flagged"] + res["relations_proposed"] + res["playbook_drafts"]
        assert total == 2
    finally:
        store.close()


def test_dream_scheduler_default_off_and_env_gating(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = _open_store(tmp_path)
    try:
        monkeypatch.delenv("RECALLKEEPER_DREAM", raising=False)
        monkeypatch.delenv("RECALLKEEPER_DREAM_INTERVAL_SECONDS", raising=False)
        sched_off = Scheduler(store=store, data_dir=tmp_path)
        assert [j.name for j in sched_off.jobs] == ["upkeep", "backup", "audit"]

        monkeypatch.setenv("RECALLKEEPER_DREAM", "1")
        monkeypatch.setenv("RECALLKEEPER_DREAM_INTERVAL_SECONDS", "15")
        sched_clamped = Scheduler(store=store, data_dir=tmp_path)
        dream_job = next(j for j in sched_clamped.jobs if j.name == "dream")
        assert dream_job.interval_seconds == float(MIN_DREAM_INTERVAL_SECONDS)

        monkeypatch.delenv("RECALLKEEPER_DREAM_INTERVAL_SECONDS", raising=False)
        sched_default = Scheduler(store=store, data_dir=tmp_path)
        dream_default = next(j for j in sched_default.jobs if j.name == "dream")
        assert dream_default.interval_seconds == float(DEFAULT_DREAM_INTERVAL_SECONDS)

        # Verify interval scheduling and non-raising failure handling.
        t0 = datetime(2026, 5, 1, 1, 0, tzinfo=timezone.utc)
        calls: list[int] = []

        def _boom() -> None:
            calls.append(1)
            raise RuntimeError("boom")

        dream_job.run = _boom
        sched_clamped.jobs = [dream_job]
        out1 = sched_clamped.run_due(now=t0)
        assert out1 == {"dream": "failed: RuntimeError"}
        assert len(calls) == 1

        out2 = sched_clamped.run_due(now=t0 + timedelta(seconds=30))
        assert out2 == {}
        assert len(calls) == 1

        out3 = sched_clamped.run_due(now=t0 + timedelta(seconds=61))
        assert out3 == {"dream": "failed: RuntimeError"}
        assert len(calls) == 2
    finally:
        store.close()


class _FakePgLock:
    def __enter__(self) -> _FakePgLock:
        return self

    def __exit__(self, *args: object) -> None:
        return None


class _FakePgStore:
    """Minimal PostgresMemoryStore double for testing dream.py PG SQL paths."""

    def __init__(self) -> None:
        self.db_path = None
        self._lock = _FakePgLock()
        self.memories: list[dict[str, Any]] = []
        self.memory_entities: list[dict[str, str]] = []
        self.entity_relations: list[dict[str, str]] = []
        self.pending_review: list[dict[str, Any]] = []
        self.auto_changes: list[dict[str, Any]] = []
        self._commits = 0
        self._rollbacks = 0

    def _fetchall(self, sql: str, params: list[Any] | tuple[Any, ...] = ()) -> list[dict[str, Any]]:
        if "FROM memories" in sql:
            rows = [
                r
                for r in self.memories
                if r.get("forgotten_at") is None
                and r.get("superseded_by") is None
                and r.get("hidden_by") is None
            ]
            if "scope_key = %s" in sql and params:
                rows = [
                    r for r in rows if r["scope"] == "project" and r["scope_key"] == params[0]
                ]
            return list(rows)
        if "FROM memory_entities" in sql:
            return list(self.memory_entities)
        if "FROM entity_relations" in sql:
            return list(self.entity_relations)
        if "FROM summary_state" in sql:
            return []
        return []

    def _fetchone(self, sql: str, params: list[Any] | tuple[Any, ...] = ()) -> dict[str, Any] | None:
        if "FROM pending_review WHERE fingerprint = %s" in sql:
            fp = str(params[0])
            return next((r for r in self.pending_review if r["fingerprint"] == fp), None)
        return None

    def _execute(self, sql: str, params: list[Any] | tuple[Any, ...] = ()) -> Any:
        if "INSERT INTO pending_review" in sql:
            fp, ftype, sev, mids, summary, detail, created, last_seen = params
            self.pending_review.append(
                {
                    "id": len(self.pending_review) + 1,
                    "fingerprint": fp,
                    "flag_type": ftype,
                    "severity": sev,
                    "memory_ids": json.loads(mids),
                    "summary": summary,
                    "detail": json.loads(detail),
                    "status": "pending",
                    "created_at": created,
                    "last_seen_at": last_seen,
                }
            )
        elif "INSERT INTO auto_changes" in sql:
            key, created, kind, desc, mids, ref, actor = params
            self.auto_changes.append(
                {
                    "key": key,
                    "created_at": created,
                    "kind": kind,
                    "description": desc,
                    "memory_ids": json.loads(mids),
                    "ref": json.loads(ref),
                    "actor": actor,
                }
            )
        return None

    def _commit(self) -> None:
        self._commits += 1

    def _rollback(self) -> None:
        self._rollbacks += 1

    def add_entity_relation(
        self,
        source_entity: str,
        relation: str,
        target_entity: str,
        *,
        memory_id: str | None = None,
        viewer: str | None = None,
        client_id: str = "fleet",
    ) -> str:
        eid = f"rel-{len(self.entity_relations) + 1}"
        self.entity_relations.append(
            {
                "id": eid,
                "source_entity": source_entity,
                "relation": relation,
                "target_entity": target_entity,
                "memory_id": str(memory_id or ""),
            }
        )
        return eid

    def remember_detailed(
        self,
        content: str,
        kind: str,
        source_bot: str,
        *,
        tags: list[str] | None = None,
        subject: str | None = None,
        entities: list[str] | None = None,
        provenance: str | None = None,
        enforce: bool = True,
        sensitivity: str = "normal",
        client_id: str = "fleet",
        write_scope: WriteScope | None = None,
    ) -> dict[str, Any]:
        assert kind == "note"
        assert provenance == "bot_inferred"
        assert enforce is True
        mid = f"pg-mem-{len(self.memories) + 1}"
        self.memories.append(
            {
                "id": mid,
                "content": content,
                "kind": "fact",
                "note": 1,
                "provenance": provenance,
                "subject": subject,
                "tags": json.dumps(tags or []),
                "scope": write_scope.scope if write_scope else "shared",
                "scope_key": write_scope.key if write_scope else "",
                "sensitivity": sensitivity,
                "source_bot": source_bot,
                "created_at": "2026-04-01T00:00:00+00:00",
                "forgotten_at": None,
                "superseded_by": None,
                "hidden_by": None,
            }
        )
        return {"id": mid, "duplicate": False}


def test_dream_fake_pg_compatibility() -> None:
    _owner, worker_a, _worker_b, _priv = _actors()
    pg = _FakePgStore()
    pg.memories = [
        {
            "id": "m1",
            "content": "Queue worker timeout retry failed on cluster west",
            "kind": "fact",
            "note": 1,
            "provenance": "bot_inferred",
            "subject": "queue-retry",
            "tags": json.dumps(["failed-attempt"]),
            "scope": "project",
            "scope_key": "pg-proj",
            "sensitivity": "normal",
            "source_bot": worker_a,
            "created_at": "2026-03-01T00:00:00+00:00",
            "forgotten_at": None,
            "superseded_by": None,
            "hidden_by": None,
        },
        {
            "id": "m2",
            "content": "Queue worker timeout retry failed on cluster wests",
            "kind": "fact",
            "note": 1,
            "provenance": "bot_inferred",
            "subject": "queue-retry",
            "tags": json.dumps(["current-state"]),
            "scope": "project",
            "scope_key": "pg-proj",
            "sensitivity": "normal",
            "source_bot": worker_a,
            "created_at": "2026-03-02T00:00:00+00:00",
            "forgotten_at": None,
            "superseded_by": None,
            "hidden_by": None,
        },
    ]
    pg.memory_entities = [
        {"memory_id": "m1", "entity_id": "queue-svc"},
        {"memory_id": "m1", "entity_id": "west-cluster"},
        {"memory_id": "m2", "entity_id": "queue-svc"},
        {"memory_id": "m2", "entity_id": "west-cluster"},
    ]

    dry = run_dream(pg, project="pg-proj", dry_run=True)
    assert dry["duplicates_flagged"] == 1
    assert dry["relations_proposed"] == 1
    assert dry["playbook_drafts"] == 1
    assert pg.pending_review == []
    assert pg.entity_relations == []
    assert pg.auto_changes == []

    live = run_dream(pg, project="pg-proj")
    assert live["duplicates_flagged"] == 1
    assert live["relations_proposed"] == 1
    assert live["playbook_drafts"] == 1
    assert live["receipt_key"] is not None
    assert len(pg.pending_review) == 1
    assert len(pg.entity_relations) == 1
    assert len(pg.auto_changes) == 1
    assert pg.auto_changes[0]["kind"] == "summary_built"

    rerun = run_dream(pg, project="pg-proj")
    assert rerun["duplicates_flagged"] == 0
    assert rerun["relations_proposed"] == 0
    assert rerun["playbook_drafts"] == 0


def test_dream_cooccurrence_same_pair_gets_edge_per_bucket(tmp_path: Path) -> None:
    """An edge in `private` must never suppress or leak into `shared` (W3C-1)."""
    owner_id, worker_a, _worker_b, _priv = _actors()
    store = _open_store(tmp_path)
    try:
        store.add_entity("api-gw", "thing")
        store.add_entity("auth-svc", "thing")
        p1 = store.remember(
            "Private observation one connects api-gw and auth-svc",
            "fact",
            owner_id,
            entities=["api-gw", "auth-svc"],
            write_scope=WriteScope("private"),
        )
        p2 = store.remember(
            "Private observation two connects api-gw and auth-svc",
            "fact",
            owner_id,
            entities=["api-gw", "auth-svc"],
            write_scope=WriteScope("private"),
        )
        s1 = store.remember(
            "Shared note alpha mentions api-gw and auth-svc",
            "fact",
            worker_a,
            entities=["api-gw", "auth-svc"],
            write_scope=WriteScope("shared"),
        )
        s2 = store.remember(
            "Shared note beta mentions api-gw and auth-svc",
            "fact",
            worker_a,
            entities=["api-gw", "auth-svc"],
            write_scope=WriteScope("shared"),
        )
        store._conn.execute("DELETE FROM entity_relations")
        store._conn.commit()

        res1 = run_dream(store)
        assert res1["relations_proposed"] == 2
        rel_rows = store._conn.execute(
            "SELECT er.source_entity, er.target_entity, er.relation, er.memory_id, m.scope "
            "FROM entity_relations er JOIN memories m ON m.id = er.memory_id"
        ).fetchall()
        assert len(rel_rows) == 2
        by_scope = {r["scope"]: r for r in rel_rows}
        assert set(by_scope) == {"private", "shared"}
        assert by_scope["private"]["memory_id"] in {p1, p2}
        assert by_scope["shared"]["memory_id"] in {s1, s2}
        assert all(r["relation"] == "related_to" for r in rel_rows)

        # Rerun is idempotent in both buckets.
        res2 = run_dream(store)
        assert res2["relations_proposed"] == 0
    finally:
        store.close()


def test_benchmarks_restores_prior_client_policies() -> None:
    owner_id, _worker_a, _worker_b, _priv = _actors()
    sentinel = ClientPolicy(
        client_id="sentinel-client",
        allowed_bots=frozenset({owner_id}),
        owner_words=False,
        sensitivity_read=frozenset(),
        write=False,
        tools_denied=frozenset(),
    )
    prior = dict(client_policy._REGISTRY)
    try:
        install_policies({"sentinel-client": sentinel})
        report = run_all_benchmarks(quick=True)
        assert report["summary"]["passed"] is True
        assert client_policy._REGISTRY == {"sentinel-client": sentinel}
    finally:
        install_policies(prior)
