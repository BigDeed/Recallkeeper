"""Tests for v0.5.0 schema migration v11, principal tracking, legal hold, and JSONL round-trip."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from recallkeeper_mcp import jsonl_io, migrations
from recallkeeper_mcp.embeddings import EmbeddingService
from recallkeeper_mcp.migrations import applied_versions, rollback_migration
from recallkeeper_mcp.scopes import WriteScope
from recallkeeper_mcp.store import MemoryStore


def _schema(conn) -> list[tuple]:
    return sorted(
        tuple(r)
        for r in conn.execute(
            "SELECT type, name, tbl_name, sql FROM sqlite_master WHERE name NOT LIKE 'sqlite_autoindex%'"
        )
    )


def test_migration_11_up_down_restores_exact_v10_ddl_and_retires_enterprise_rows(
    tmp_data: Path, disabled_embeddings: EmbeddingService
) -> None:
    db = tmp_data / "v11.db"
    st = MemoryStore(db, disabled_embeddings)
    try:
        conn = st._conn
        assert applied_versions(conn)[-1] == 12
        shared_id = st.remember("Shared hallway light switch info", "fact", "pike")
        med_id = st.remember("Clinic appointment date", "fact", "pike", sensitivity="medical")

        rollback_migration(conn, 12, db)
        rollback_migration(conn, 11, db)
        assert applied_versions(conn)[-1] == 10
        v10_schema = _schema(conn)
        mem_cols = {r[1] for r in conn.execute("PRAGMA table_info(memories)")}
        assert not ({"principal", "legal_hold", "legal_hold_reason"} & mem_cols)
        assert conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='access_audit_log'"
        ).fetchone() is None

        # Upgrade 10 -> 12 cleanly.
        migrations.apply_migrations(conn, db)
        assert applied_versions(conn)[-1] == 12
        mem_cols_v12 = {r[1] for r in conn.execute("PRAGMA table_info(memories)")}
        assert {"principal", "legal_hold", "legal_hold_reason"} <= mem_cols_v12
        assert conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='access_audit_log'"
        ).fetchone() is not None

        # Insert team-scoped and enterprise-sensitivity rows directly so this test stays
        # independent of concurrent scopes.py/sensitivity.py changes.
        with st._write_transaction():
            conn.execute(
                "INSERT INTO memories (id, content, kind, source_bot, tags, content_hash, created_at, "
                "provenance, sensitivity, scope, scope_key, principal, legal_hold, legal_hold_reason) "
                "VALUES ('team-1', 'Team alpha runbook', 'fact', 'pike', '[]', 'h-t1', "
                "'2026-01-01T00:00:00+00:00', 'bot_inferred', 'normal', 'team', 'alpha', 'alice', 0, NULL)"
            )
            conn.execute(
                "INSERT INTO memories (id, content, kind, source_bot, tags, content_hash, created_at, "
                "provenance, sensitivity, scope, scope_key, principal, legal_hold, legal_hold_reason) "
                "VALUES ('conf-1', 'Quarterly forecast notes', 'fact', 'pike', '[]', 'h-c1', "
                "'2026-01-01T00:00:00+00:00', 'bot_inferred', 'confidential', 'shared', NULL, 'bob', 0, NULL)"
            )

        rollback_migration(conn, 12, db)
        rollback_migration(conn, 11, db)
        assert applied_versions(conn)[-1] == 10
        assert _schema(conn) == v10_schema
        rows = {
            r["id"]: r
            for r in conn.execute("SELECT id, forgotten_at, forget_reason FROM memories")
        }
        assert rows[shared_id]["forgotten_at"] is None
        assert rows[med_id]["forgotten_at"] is None
        assert rows["team-1"]["forgotten_at"] is not None
        assert rows["team-1"]["forget_reason"] == migrations.M11_ROLLBACK_REASON
        assert rows["conf-1"]["forgotten_at"] is not None
        assert rows["conf-1"]["forget_reason"] == migrations.M11_ROLLBACK_REASON
    finally:
        st.close()


def test_principal_persistence_and_supersede_inheritance(
    tmp_data: Path, disabled_embeddings: EmbeddingService
) -> None:
    st = MemoryStore(tmp_data / "principal.db", disabled_embeddings)
    try:
        out1 = st.remember_detailed("Rotate certs quarterly", "fact", "pike", principal="alice")
        assert st._primary_conn.execute(
            "SELECT principal FROM memories WHERE id = ?", (out1["id"],)
        ).fetchone()[0] == "alice"

        out2 = st.supersede_detailed(out1["id"], "Rotate certs monthly", "pike")
        assert st._primary_conn.execute(
            "SELECT principal FROM memories WHERE id = ?", (out2["id"],)
        ).fetchone()[0] == "alice"

        out3 = st.supersede_detailed(out2["id"], "Rotate certs weekly", "pike", principal="carol")
        assert st._primary_conn.execute(
            "SELECT principal FROM memories WHERE id = ?", (out3["id"],)
        ).fetchone()[0] == "carol"
    finally:
        st.close()


def test_legal_hold_blocks_forget_hard_purge_and_expiry(
    tmp_data: Path, disabled_embeddings: EmbeddingService
) -> None:
    st = MemoryStore(tmp_data / "hold.db", disabled_embeddings)
    try:
        mid = st.remember("Retention-protected record", "fact", "pike")
        exp_id = st.remember(
            "Expired retention-protected record",
            "fact",
            "pike",
            write_scope=WriteScope("session", "sess-1", "2020-01-01T00:00:00+00:00"),
        )
        with st._write_transaction():
            st._conn.execute(
                "UPDATE memories SET legal_hold = 1, legal_hold_reason = 'matter-42' WHERE id IN (?, ?)",
                (mid, exp_id),
            )

        with pytest.raises(ValueError, match="legal hold"):
            st.forget(mid, "cleanup", "pike")
        with pytest.raises(ValueError, match="legal hold"):
            st.hard_purge(mid)
        assert st.count_expired_due("2026-12-30T00:00:00+00:00") == 0
        assert st.expire_due("2026-12-30T00:00:00+00:00") == 0

        # Clearing hold restores normal forget/expire/purge behavior.
        with st._write_transaction():
            st._conn.execute(
                "UPDATE memories SET legal_hold = 0, legal_hold_reason = NULL WHERE id IN (?, ?)",
                (mid, exp_id),
            )
        assert st.count_expired_due("2026-12-30T00:00:00+00:00") == 1
        assert st.expire_due("2026-12-30T00:00:00+00:00") == 1
        st.forget(mid, "cleanup", "pike")
        assert st.hard_purge(mid) is True
    finally:
        st.close()


def test_jsonl_v11_roundtrip_and_older_v2_defaults(
    tmp_data: Path, disabled_embeddings: EmbeddingService
) -> None:
    src = MemoryStore(tmp_data / "src.db", disabled_embeddings)
    dst = MemoryStore(tmp_data / "dst.db", disabled_embeddings)
    try:
        mid = src.remember_detailed(
            "Compliance record under hold", "fact", "pike", principal="alice"
        )["id"]
        with src._write_transaction():
            src._conn.execute(
                "UPDATE memories SET legal_hold = 1, legal_hold_reason = 'audit-2026' WHERE id = ?",
                (mid,),
            )
        lines = jsonl_io.export_lines(src)
        exported = json.loads(lines[0])
        assert exported["principal"] == "alice"
        assert exported["legal_hold"] == 1
        assert exported["legal_hold_reason"] == "audit-2026"

        # Round-trip verbatim into dst.
        res = jsonl_io.import_lines(dst, lines)
        assert res.imported == 1
        row = dst._primary_conn.execute(
            "SELECT principal, legal_hold, legal_hold_reason FROM memories WHERE id = ?",
            (mid,),
        ).fetchone()
        assert tuple(row) == ("alice", 1, "audit-2026")

        # Older v2 line omitting v11 fields imports cleanly with defaults (None, 0, None).
        old_rec = dict(exported)
        old_rec["id"] = "legacy-v10-row"
        old_rec["content"] = "Older v2 export record"
        old_rec["content_hash"] = ""
        for k in ("principal", "legal_hold", "legal_hold_reason"):
            old_rec.pop(k, None)
        res2 = jsonl_io.import_lines(dst, [json.dumps(old_rec)])
        assert res2.imported == 1
        row2 = dst._primary_conn.execute(
            "SELECT principal, legal_hold, legal_hold_reason FROM memories WHERE id = 'legacy-v10-row'"
        ).fetchone()
        assert tuple(row2) == (None, 0, None)

        # Invalid legal_hold value is rejected.
        bad_rec = dict(exported)
        bad_rec["id"] = "bad-hold-row"
        bad_rec["legal_hold"] = "yes"
        with pytest.raises(jsonl_io.ImportFormatError, match="legal_hold"):
            jsonl_io.import_lines(dst, [json.dumps(bad_rec)])
    finally:
        src.close()
        dst.close()


def test_store_team_scope_gating_narrowing_and_write_check(
    tmp_data: Path, disabled_embeddings: EmbeddingService
) -> None:
    """DB with only shared + team rows must still enable ScopeRule gating and enforce teams."""
    st = MemoryStore(tmp_data / "team_gate.db", disabled_embeddings)
    try:
        st.remember("Shared hallway notice", "fact", "pike")
        t1 = st.remember_detailed(
            "Alpha team secret runbook",
            "fact",
            "pike",
            write_scope=WriteScope("team", "alpha"),
        )
        assert st._has_scoped_rows() is True
        # Without team call scope, shared recall must NOT leak team 'alpha' rows.
        assert all(r["id"] != t1["id"] for r in st.recall("runbook", viewer="pike"))
        # Writing the same text into team 'alpha' deduplicates via _narrowed_to.
        t_dup = st.remember_detailed(
            "Alpha team secret runbook",
            "fact",
            "pike",
            write_scope=WriteScope("team", "alpha"),
        )
        assert t_dup["duplicate"] is True and t_dup["id"] == t1["id"]
    finally:
        st.close()

