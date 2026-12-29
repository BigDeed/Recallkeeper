"""Regression tests for Wave 1 lifecycle-maint fixes (LM-1..LM-5)."""

from __future__ import annotations

import os
import threading
import time
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import patch

import pytest

from recallkeeper_mcp import audit as audit_mod
from recallkeeper_mcp.autoclose import auto_close_cards
from recallkeeper_mcp.client_policy import FLEET_DEFAULT, ClientPolicy, install_policies
from recallkeeper_mcp.embeddings import EmbeddingService
from recallkeeper_mcp.ingest import ingest_inbox, parse_jsonl
from recallkeeper_mcp.jsonl_io import export_lines, import_lines
from recallkeeper_mcp.owner_updates import apply_owner_updates
from recallkeeper_mcp.scheduler import Scheduler
from recallkeeper_mcp.store import MemoryStore
from recallkeeper_mcp.summaries import repair, run_summaries

EMB = EmbeddingService(model_name="unused", enabled=False)
RESTRICTED = ClientPolicy(
    client_id="abacus-tok",
    allowed_bots=frozenset({"abacus"}),
    owner_words=False,
    sensitivity_read=frozenset(),
    write=True,
    tools_denied=frozenset(),
)


@pytest.fixture
def policies():
    install_policies({"fleet": FLEET_DEFAULT, "abacus-tok": RESTRICTED})
    yield
    install_policies({"fleet": FLEET_DEFAULT})


def _make_store(path: Path) -> MemoryStore:
    return MemoryStore(path, EMB, allow_create=True)


def _build_two_gen_summaries(store: MemoryStore) -> tuple[list[str], str, str]:
    store.add_entity("Bluegill", "org")
    base = date(2025, 1, 1)
    mids = []
    for i in range(5):
        d = (base + timedelta(days=i * 10)).isoformat() + "T12:00:00+00:00"
        mids.append(
            store.remember(
                f"Bluegill pool service bill {i + 1} was ${100 + i} on account alpha.",
                "fact",
                "abacus",
                created_at=d,
                entities=["bluegill"],
            )
        )
    run_summaries(store, date(2025, 6, 1), now="2025-06-01T02:00:00+00:00")
    s1_id = store._conn.execute(
        "SELECT id FROM memories WHERE source_bot = 'system' AND tags LIKE '%summary%'"
    ).fetchone()["id"]
    for i in range(5, 7):
        d = (base + timedelta(days=i * 10)).isoformat() + "T12:00:00+00:00"
        mids.append(
            store.remember(
                f"Bluegill pool service bill {i + 1} was ${100 + i} on account alpha.",
                "fact",
                "abacus",
                created_at=d,
                entities=["bluegill"],
            )
        )
    run_summaries(store, date(2025, 7, 1), now="2025-07-01T02:00:00+00:00")
    s2_id = store._conn.execute(
        "SELECT superseded_by FROM memories WHERE id = ?", (s1_id,)
    ).fetchone()[0]
    return mids, s1_id, s2_id


# ------------------------------------------------------------------ LM-1


def test_lm1_set_sensitivity_raises_superseded_summary(tmp_path: Path, policies) -> None:
    s = _make_store(tmp_path / "lm1.db")
    try:
        mids, s1_id, s2_id = _build_two_gen_summaries(s)
        s.set_sensitivity(mids[0], "medical", as_bot="robin", reason="private")
        s1_sens = s._conn.execute("SELECT sensitivity FROM memories WHERE id = ?", (s1_id,)).fetchone()[0]
        s2_sens = s._conn.execute("SELECT sensitivity FROM memories WHERE id = ?", (s2_id,)).fetchone()[0]
        assert s1_sens == "medical"
        assert s2_sens == "medical"
        recalled = s.recall(
            "Bluegill pool service bill 1",
            include_superseded=True,
            viewer="abacus",
            client_id="abacus-tok",
        )
        assert not any(r["id"] in (s1_id, s2_id) for r in recalled)
        with pytest.raises(ValueError, match="Memory not found"):
            s.history(s1_id, viewer="abacus", client_id="abacus-tok")
    finally:
        s.close()


def test_lm1_repair_raises_superseded_summary_changed_out_of_band(tmp_path: Path) -> None:
    s = _make_store(tmp_path / "lm1_oob.db")
    try:
        mids, s1_id, s2_id = _build_two_gen_summaries(s)
        s._conn.execute("UPDATE memories SET sensitivity = 'id' WHERE id = ?", (mids[0],))
        s._conn.commit()
        repair(s, "2025-07-02T02:00:00+00:00")
        assert s._conn.execute("SELECT sensitivity FROM memories WHERE id = ?", (s1_id,)).fetchone()[0] == "id"
        assert s._conn.execute("SELECT sensitivity FROM memories WHERE id = ?", (s2_id,)).fetchone()[0] == "id"
    finally:
        s.close()


def test_lm1_no_overraise_when_s1_receipt_excludes_private_row(tmp_path: Path) -> None:
    s = _make_store(tmp_path / "lm1_exact.db")
    try:
        mids, s1_id, s2_id = _build_two_gen_summaries(s)
        # mids[4] was NOT folded in S1 (it was the newest row at gen 1), only in S2.
        s.set_sensitivity(mids[4], "medical", as_bot="robin", reason="only in s2")
        assert s._conn.execute("SELECT sensitivity FROM memories WHERE id = ?", (s1_id,)).fetchone()[0] == "normal"
        assert s._conn.execute("SELECT sensitivity FROM memories WHERE id = ?", (s2_id,)).fetchone()[0] == "medical"
    finally:
        s.close()


def test_lm1_fallback_chain_without_receipt_and_after_s2_unfold(tmp_path: Path) -> None:
    s = _make_store(tmp_path / "lm1_chain.db")
    try:
        mids, s1_id, s2_id = _build_two_gen_summaries(s)
        # Remove S1's receipt to test conservative superseded_by fallback.
        s._conn.execute("DELETE FROM auto_changes WHERE kind = 'summary_built'")
        s._conn.commit()
        s.set_sensitivity(mids[0], "medical", as_bot="robin", reason="private")
        assert s._conn.execute("SELECT sensitivity FROM memories WHERE id = ?", (s1_id,)).fetchone()[0] == "medical"
        assert s._conn.execute("SELECT sensitivity FROM memories WHERE id = ?", (s2_id,)).fetchone()[0] == "medical"
    finally:
        s.close()

    s2 = _make_store(tmp_path / "lm1_after_forget.db")
    try:
        mids, s1_id, s2_id = _build_two_gen_summaries(s2)
        s2.forget(s2_id, "retired", "robin")
        assert s2._conn.execute("SELECT hidden_by FROM memories WHERE id = ?", (mids[0],)).fetchone()[0] is None
        s2.set_sensitivity(mids[0], "medical", as_bot="robin", reason="late private")
        assert s2._conn.execute("SELECT sensitivity FROM memories WHERE id = ?", (s1_id,)).fetchone()[0] == "medical"
        assert s2._conn.execute("SELECT sensitivity FROM memories WHERE id = ?", (s2_id,)).fetchone()[0] == "medical"
    finally:
        s2.close()


# ------------------------------------------------------------------ LM-2


def test_lm2_update_entity_and_collisions_hide_unreadable_entities(tmp_path: Path, policies) -> None:
    s = _make_store(tmp_path / "lm2.db")
    try:
        s.add_entity("SecretClinic", "org", aliases=["SC"], description="Private oncology center")
        s.remember("Robin visited SecretClinic for chemotherapy diagnosis", "fact", "juno", entities=["secretclinic"])
        s.add_entity("PublicThing", "thing", description="Visible")
        s.remember("PublicThing sits on the porch", "fact", "abacus", entities=["publicthing"])

        with pytest.raises(ValueError, match="Unknown entity 'secretclinic'") as exc_read:
            s.update_entity("secretclinic", dry_run=True, viewer="abacus", client_id="abacus-tok")
        assert "secretclinic" not in str(exc_read.value).split("Valid entities:")[1]
        assert "Private oncology" not in str(exc_read.value)

        with pytest.raises(ValueError, match="Unknown entity 'secretclinic'"):
            s.update_entity("secretclinic", description="OVERWRITTEN", viewer="abacus", client_id="abacus-tok")
        desc = [e["description"] for e in s.list_entities(viewer="robin", client_id="fleet") if e["id"] == "secretclinic"][0]
        assert desc == "Private oncology center"

        with pytest.raises(ValueError, match="Entity name is unavailable") as exc_add:
            s.add_entity("SecretClinic", "org", viewer="abacus", client_id="abacus-tok")
        assert "secretclinic" not in str(exc_add.value).lower()

        with pytest.raises(ValueError, match="Alias 'SC' is unavailable") as exc_alias:
            s.update_entity("publicthing", add_aliases=["SC"], viewer="abacus", client_id="abacus-tok")
        assert "secretclinic" not in str(exc_alias.value).lower()
        assert "SecretClinic" not in str(exc_alias.value)

        # Fleet keeps original detailed collision messages and full entity access.
        with pytest.raises(ValueError, match="already exists: secretclinic"):
            s.add_entity("SecretClinic", "org", viewer="robin", client_id="fleet")
        with pytest.raises(ValueError, match="already belongs to entity 'secretclinic'"):
            s.update_entity("publicthing", add_aliases=["SC"], viewer="robin", client_id="fleet")
        assert s.update_entity("publicthing", description="Updated", viewer="abacus", client_id="abacus-tok")["description"] == "Updated"
    finally:
        s.close()


# ------------------------------------------------------------------ LM-3


def test_lm3_scheduler_and_maintenance_scans_hold_locks(tmp_path: Path) -> None:
    s = _make_store(tmp_path / "lm3.db")
    try:
        s.remember("Initial fact", "fact", "abacus")
        sched = Scheduler(store=s, data_dir=tmp_path)
        owners: list[int | None] = []
        orig_scan = audit_mod.scan_conflicts

        def spy_scan(store, *args, **kwargs):
            owners.append(store._write_owner)
            return orig_scan(store, *args, **kwargs)

        with patch("recallkeeper_mcp.audit.scan_conflicts", side_effect=spy_scan):
            sched._run_audit()
            sched._run_upkeep()

        assert len(owners) == 2
        assert all(owner == threading.get_ident() for owner in owners)
        last_trigger = s._conn.execute(
            "SELECT trigger FROM audit_runs ORDER BY id DESC LIMIT 1"
        ).fetchone()[0]
        assert last_trigger == "timer"

        # Concurrent writer holding uncommitted row on _primary_conn must not be visible
        # to dry-run scans (which use _read_scope()) or live apply_owner_updates (waits on lock).
        entered = threading.Event()
        proceed = threading.Event()
        saw: dict[str, bool] = {}

        def writer() -> None:
            try:
                with s._write_transaction():
                    s._conn.execute(
                        "INSERT INTO memories (id,content,kind,source_bot,tags,content_hash,created_at,provenance,note,sensitivity,scope) "
                        "VALUES ('u1','UNCOMMITTED','rule','abacus','[]','u1h','2026-01-01T00:00:00+00:00','owner_words',0,'normal','shared')"
                    )
                    entered.set()
                    proceed.wait(timeout=5)
                    raise RuntimeError("rollback")
            except RuntimeError:
                pass

        tw = threading.Thread(target=writer)
        tw.start()
        assert entered.wait(timeout=5)
        done = threading.Event()
        to: threading.Thread | None = None
        try:
            orig_active = audit_mod._active_rows

            def check_active(st):
                rows = orig_active(st)
                saw["dry_run_saw_u1"] = any(r["id"] == "u1" for r in rows)
                return rows

            with patch("recallkeeper_mcp.audit._active_rows", side_effect=check_active):
                apply_owner_updates(s, dry_run=True)
            assert saw["dry_run_saw_u1"] is False

            # Live auto_close dry_run uses pooled reader safely during open writer tx.
            ac = auto_close_cards(s, date(2026, 12, 29), dry_run=True)
            assert ac["dry_run"] is True

            # Live apply_owner_updates runs scan_conflicts via _read_scope() (never seeing
            # uncommitted u1 and never touching _primary_conn unlocked), and blocks on
            # _write_transaction() if there is work to apply.
            live_saw: dict[str, bool] = {}

            def check_active_live(st):
                live_saw["unlocked_primary"] = (
                    st._write_owner is None
                    and getattr(st._read_tls, "conn", None) is None
                    and st._conn is st._primary_conn
                )
                rows = orig_active(st)
                live_saw["saw_u1"] = any(r["id"] == "u1" for r in rows)
                return rows

            with patch("recallkeeper_mcp.audit._active_rows", side_effect=check_active_live):
                apply_owner_updates(s, dry_run=False)
            assert live_saw == {"unlocked_primary": False, "saw_u1": False}

            # Live scheduler._run_audit blocks until writer releases _write_lock.
            def run_sched_audit() -> None:
                sched._run_audit()
                done.set()

            to = threading.Thread(target=run_sched_audit)
            to.start()
            time.sleep(0.1)
            assert not done.is_set()
        finally:
            proceed.set()
            tw.join(timeout=5)
            if to is not None:
                to.join(timeout=5)
        assert done.is_set()
    finally:
        s.close()


# ------------------------------------------------------------------ LM-4


@pytest.mark.skipif(not hasattr(os, "symlink"), reason="symlinks unavailable")
def test_lm4_ingest_inbox_rejects_symlinks(tmp_path: Path) -> None:
    s = _make_store(tmp_path / "lm4.db")
    try:
        outside = tmp_path / "outside.md"
        outside.write_text("- Robin decided secret codename is Orchid.\n", encoding="utf-8")
        inbox = tmp_path / "inbox"
        inbox.mkdir()
        link = inbox / "abacus__linked.md"
        try:
            os.symlink(outside, link)
        except OSError:
            pytest.skip("symlinks unavailable on this system")
        regular = inbox / "abacus__ok.md"
        regular.write_text("- Robin decided porch light stays warm white.\n", encoding="utf-8")

        res = ingest_inbox(s, inbox)
        assert res["files"] == 1
        assert res["imported"] == 1
        assert res["errors"] == 1
        assert link.is_symlink()
        assert any(d["file"] == "abacus__linked.md" and "symlink" in d["error"] for d in res["details"])
        assert s.recall("Orchid", viewer="robin", client_id="fleet") == []
        assert len(s.recall("porch light", viewer="robin", client_id="fleet")) == 1
    finally:
        s.close()


# ------------------------------------------------------------------ LM-5 (jsonl_io & ingest)


def test_lm5_jsonl_preserves_u2028_and_u2029(tmp_path: Path) -> None:
    s1 = _make_store(tmp_path / "s1.db")
    s2 = _make_store(tmp_path / "s2.db")
    try:
        text = "Line one\u2028Line two\u2029Line three"
        s1.remember(text, "fact", "abacus")
        lines = export_lines(s1)
        assert len(lines) == 1
        assert "\u2028" not in lines[0] and "\u2029" not in lines[0]
        # Even a caller using .splitlines() round-trips cleanly.
        cli_lines = ("\n".join(lines) + "\n").splitlines()
        assert len(cli_lines) == 1
        res = import_lines(s2, cli_lines)
        assert res.imported == 1
        got = s2._conn.execute("SELECT content FROM memories").fetchone()[0]
        assert got == text

        # ingest.parse_jsonl handles raw U+2028, U+2029, U+0085 and CRLF.
        raw = (
            '{"content":"a\u2028b\u2029c\u0085d","source_ref":"r1","source_bot":"abacus"}\r\n'
            '{"content":"second line","source_ref":"r2","source_bot":"abacus"}\r\n'
        )
        parsed = parse_jsonl(raw)
        assert len(parsed) == 2
        assert parsed[0]["content"] == "a\u2028b\u2029c\u0085d"

        inbox = tmp_path / "inbox"
        inbox.mkdir()
        (inbox / "abacus__sep.jsonl").write_text(raw, encoding="utf-8")
        in_res = ingest_inbox(s2, inbox)
        assert in_res["imported"] == 2 and in_res["errors"] == 0
    finally:
        s1.close()
        s2.close()


# ------------------------------------------------------------------ LM-6


def test_lm6_stats_entities_count_is_scoped(tmp_path: Path, policies) -> None:
    s = _make_store(tmp_path / "lm6.db")
    try:
        s.add_entity("SecretClinic", "org", description="Oncology")
        s.remember("Robin visited SecretClinic for chemotherapy diagnosis", "fact", "juno", entities=["secretclinic"])
        s.add_entity("PublicBench", "thing", description="Park bench")
        s.remember("PublicBench is painted green", "fact", "abacus", entities=["publicbench"])

        restricted_ents = s.list_entities(viewer="abacus", client_id="abacus-tok")
        restricted_stats = s.stats(viewer="abacus", client_id="abacus-tok")
        fleet_stats = s.stats(viewer="robin", client_id="fleet")
        assert restricted_stats["entities"] == len(restricted_ents) == 1
        assert fleet_stats["entities"] > restricted_stats["entities"]
    finally:
        s.close()


# ------------------------------------------------------------------ LM-7


def test_lm7_scheduler_backup_atomic_0600_and_cleans_up_failure(tmp_path: Path) -> None:
    import sqlite3
    import stat

    s = _make_store(tmp_path / "lm7.db")
    try:
        s.remember("Backup me", "fact", "abacus")
        sched = Scheduler(store=s, data_dir=tmp_path)
        orig_connect = sqlite3.connect
        modes_during: list[int] = []

        def spy_connect(target, *args, **kwargs):
            conn = orig_connect(target, *args, **kwargs)
            if ".recallkeeper-backup-" in str(target):
                modes_during.append(stat.S_IMODE(os.stat(target).st_mode))
            return conn

        orig_umask = os.umask(0o022)
        try:
            with patch("sqlite3.connect", side_effect=spy_connect):
                p1 = Path(sched._run_backup())
        finally:
            os.umask(orig_umask)
        assert p1.exists()
        if os.name != "nt":
            assert modes_during == [0o600]
            assert stat.S_IMODE(p1.stat().st_mode) == 0o600

        # Simulate backup failure: temp file removed, no corrupt backup blocks retry.
        p1.unlink()

        class FailingConn:
            def __init__(self, real):
                self._r = real

            def backup(self, dst):
                dst.execute("CREATE TABLE partial (x)")
                dst.commit()
                raise sqlite3.OperationalError("database is locked")

            def close(self):
                self._r.close()

            def __getattr__(self, name):
                return getattr(self._r, name)

        def fail_connect(target, *args, **kwargs):
            conn = orig_connect(target, *args, **kwargs)
            if str(target) == str(s.db_path):
                return FailingConn(conn)
            return conn

        with patch("sqlite3.connect", side_effect=fail_connect):
            with pytest.raises(sqlite3.OperationalError, match="locked"):
                sched._run_backup()

        bdir = tmp_path / "backups"
        assert list(bdir.glob("recallkeeper-*.db")) == []
        assert list(bdir.glob(".recallkeeper-backup-*.tmp")) == []

        p2 = Path(sched._run_backup())
        assert p2.exists()
        con = sqlite3.connect(p2)
        try:
            assert con.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        finally:
            con.close()
    finally:
        s.close()


# ------------------------------------------------------------------ LM-8


def test_lm8_jsonl_fidelity_scope_validation_and_embed_outside_tx(tmp_path: Path) -> None:
    from recallkeeper_mcp.jsonl_io import ImportFormatError, import_record

    s1 = _make_store(tmp_path / "s1.db")
    s2 = _make_store(tmp_path / "s2.db")
    s3 = _make_store(tmp_path / "s3.db")
    try:
        s1.add_entity("AutoEnt", "thing")
        s1.add_entity("OrphanEnt", "thing", description="no links")
        with s1._write_transaction():
            s1._conn.execute("UPDATE entities SET source = 'auto' WHERE id = 'autoent'")
            s1._conn.execute("UPDATE entities SET source = 'auto' WHERE id = 'orphanent'")

        # Zero-memory store still exports orphan entities.
        orphan_only_lines = export_lines(s1)
        assert len(orphan_only_lines) == 1
        import_lines(s3, orphan_only_lines)
        row_o = s3._conn.execute("SELECT source, description FROM entities WHERE id = 'orphanent'").fetchone()
        assert row_o is not None and tuple(row_o) == ("auto", "no links")

        # Store with memory + linked auto entity + orphan entity round-trips both.
        s1.remember("Fact about AutoEnt", "fact", "abacus", entities=["autoent"])
        lines = export_lines(s1)
        assert len(lines) == 1
        import_lines(s2, lines)
        assert s2._conn.execute("SELECT source FROM entities WHERE id = 'autoent'").fetchone()[0] == "auto"
        assert s2._conn.execute("SELECT source FROM entities WHERE id = 'orphanent'").fetchone()[0] == "auto"

        # Invalid scope, missing project scope_key, and bad expires_at fail validation.
        for bad_fields in (
            {"scope": "bogus", "scope_key": None},
            {"scope": "project", "scope_key": None},
            {"scope": "shared", "scope_key": "stray"},
            {"scope": "shared", "scope_key": None, "expires_at": "not-a-date"},
        ):
            bad_line = (
                '{"export_version":2,"id":"bad-1","content":"x","kind":"fact","source_bot":"abacus",'
                '"created_at":"2026-01-01T00:00:00+00:00","tags":[],"note":0,'
                '"provenance":"bot_inferred","sensitivity":"normal","entities":[],'
                + ",".join(f'"{k}":{__import__("json").dumps(v)}' for k, v in bad_fields.items())
                + "}"
            )
            with pytest.raises(ImportFormatError):
                import_lines(s2, [bad_line])

        # embed_one runs before BEGIN IMMEDIATE (_tx_depth == 0).
        depths: list[int] = []

        class SpyEmb:
            model_name = "spy"
            enabled = True

            def embed_one(self, text: str):
                depths.append(s2._tx_depth)
                return None

        s2.embeddings = SpyEmb()
        v2_line = (
            '{"export_version":2,"id":"emb-tx-1","content":"Embed outside tx","kind":"fact",'
            '"source_bot":"abacus","created_at":"2026-01-01T00:00:00+00:00","tags":[],"note":0,'
            '"provenance":"bot_inferred","sensitivity":"normal","entities":[]}'
        )
        import_lines(s2, [v2_line])
        assert depths == [0]

        # Legacy import_record validates fields before write.
        with pytest.raises(ImportFormatError):
            import_record(s2, {"content": "hello", "source_bot": "abacus", "kind": "bogus"})
    finally:
        s1.close()
        s2.close()
        s3.close()


# ------------------------------------------------------------------ LM-9


def test_lm9_summaries_dry_run_matches_live_quiet_and_unsafe(tmp_path: Path) -> None:
    s = _make_store(tmp_path / "lm9a.db")
    s2 = _make_store(tmp_path / "lm9b.db")
    try:
        s.add_entity("Bluegill", "org")
        base = date(2025, 1, 1)
        for i in range(5):
            d = (base + timedelta(days=i * 10)).isoformat() + "T12:00:00+00:00"
            s.remember(
                f"Bluegill pool service bill {i + 1} was ${100 + i} on account alpha.",
                "fact",
                "abacus",
                created_at=d,
                entities=["bluegill"],
            )
        live1 = run_summaries(s, date(2025, 4, 20), now="2025-04-20T02:00:00+00:00")
        assert live1["too_few"] == 1
        prev = run_summaries(s, date(2025, 6, 1), now="2025-06-01T02:00:00+00:00", dry_run=True)
        live2 = run_summaries(s, date(2025, 6, 1), now="2025-06-01T02:00:00+00:00", dry_run=False)
        assert prev["quiet"] == 1 and live2["quiet"] == 1
        assert prev["would_build"] == live2["built"] == 0

        # Manually lowered sensitive rows fail classify() == 'normal' in both preview and live.
        s2.add_entity("ClinicCo", "org")
        for i in range(5):
            d = (base + timedelta(days=i * 10)).isoformat() + "T12:00:00+00:00"
            mid = s2.remember(
                f"ClinicCo checkup visit bill {i + 1} was ${100 + i} on account beta.",
                "fact",
                "robin",
                created_at=d,
                entities=["clinicco"],
            )
            s2.set_sensitivity(mid, "normal", as_bot="robin", reason="lowered")
        prev2 = run_summaries(s2, date(2025, 6, 1), now="2025-06-01T02:00:00+00:00", dry_run=True)
        live2b = run_summaries(s2, date(2025, 6, 1), now="2025-06-01T02:00:00+00:00", dry_run=False)
        assert prev2["would_build"] == 0 and prev2["unsafe"] == 1
        assert live2b["built"] == 0 and live2b["unsafe"] == 1
    finally:
        s.close()
        s2.close()


# ------------------------------------------------------------------ LM-10 + VC-1


def test_lm10_chained_undo_refused_and_vc1_scan_uses_read_scope(tmp_path: Path) -> None:
    import numpy as np

    from recallkeeper_mcp.receipts import list_receipts, undo
    from recallkeeper_mcp.scopes import WriteScope

    class ConstEmb:
        model_name = "const"
        enabled = True

        def embed_one(self, text: str):
            return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)

        def embed(self, texts: list[str]):
            return [self.embed_one(t) for t in texts]

    s = MemoryStore(tmp_path / "lm10.db", ConstEmb(), allow_create=True)
    try:
        # Chained goal_superseded: undoing G1->G2 while G2->G3 is active must fail.
        proj = WriteScope("project", "alpha")
        g1 = s.remember("Goal 1: ship v1", "fact", "abacus", tags=["goal"], write_scope=proj)
        s.remember("Goal 2: ship v2", "fact", "abacus", tags=["goal"], write_scope=proj)
        s.remember("Goal 3: ship v3", "fact", "abacus", tags=["goal"], write_scope=proj)
        g_recs = list_receipts(s, kind="goal_superseded")["receipts"]
        r1 = [r for r in g_recs if r["ref"]["old_id"] == g1][0]
        with pytest.raises(ValueError, match="newer project goal"):
            with s._write_transaction():
                undo(s, r1["ref"]["receipt_id"], by="fleet", client_id="fleet", viewer="robin")

        # Chained owner_update: undoing O1->O2 while O2->O3 is active must fail;
        # also VC-1: scan_conflicts inside apply_for_new_row uses _read_scope (not unlocked primary).
        used_primary_unlocked: list[bool] = []
        orig_scan = audit_mod.scan_conflicts

        def spy_scan(st, *args, **kwargs):
            on_primary_unlocked = (
                st._write_owner is None
                and getattr(st._read_tls, "conn", None) is None
                and st._conn is st._primary_conn
            )
            used_primary_unlocked.append(on_primary_unlocked)
            return orig_scan(st, *args, **kwargs)

        with patch("recallkeeper_mcp.audit.scan_conflicts", side_effect=spy_scan):
            o1 = s.remember(
                "Budget cap for house bills is $100", "rule", "robin",
                subject="cap", provenance="owner_words", source_ref="c1",
                created_at="2026-01-01T10:00:00+00:00",
            )
            s.remember(
                "Budget cap for house bills is $200", "rule", "robin",
                subject="cap", provenance="owner_words", source_ref="c2",
                created_at="2026-01-02T10:00:00+00:00",
            )
            s.remember(
                "Budget cap for house bills is $300", "rule", "robin",
                subject="cap", provenance="owner_words", source_ref="c3",
                created_at="2026-01-03T10:00:00+00:00",
            )
        assert used_primary_unlocked and not any(used_primary_unlocked)

        ou_recs = list_receipts(s, kind="owner_update")["receipts"]
        ou1 = [r for r in ou_recs if r["ref"]["old_id"] == o1][0]
        with pytest.raises(ValueError, match="newer memory"):
            with s._write_transaction():
                undo(s, ou1["ref"]["receipt_id"], by="fleet", client_id="fleet", viewer="robin")
    finally:
        s.close()


# ------------------------------------------------------------------ LM-11


def test_lm11_restricted_token_cannot_retire_owner_words_rule_via_card(tmp_path: Path, policies) -> None:
    import numpy as np

    from recallkeeper_mcp.cards import review_cards

    class ConstEmb:
        model_name = "const"
        enabled = True

        def embed_one(self, text: str):
            return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)

        def embed(self, texts: list[str]):
            return [self.embed_one(t) for t in texts]

    s = MemoryStore(tmp_path / "lm11.db", ConstEmb(), allow_create=True)
    try:
        r_own = s.remember(
            "Budget cap for house bills is $100", "rule", "robin",
            subject="cap", provenance="owner_words", source_ref="c1",
            created_at="2026-01-01T10:00:00+00:00",
        )
        r_bot = s.remember(
            "Budget cap for house bills is $900", "fact", "abacus",
            subject="cap", provenance="bot_inferred",
            created_at="2026-01-02T10:00:00+00:00",
        )
        s.run_audit()
        card = review_cards(s, viewer="abacus", client_id="abacus-tok")["cards"][0]
        cid = card["card_id"]

        # Retiring the owner_words rule via pick_2 is refused for restricted client.
        with pytest.raises(ValueError, match="owner's own words|own words"):
            s.answer_card(cid, "pick_2", "abacus", client_id="abacus-tok")
        assert s._conn.execute("SELECT superseded_by FROM memories WHERE id = ?", (r_own,)).fetchone()[0] is None

        # Keeping the owner_words rule and retiring the bot note via pick_1 IS allowed.
        ans = s.answer_card(cid, "pick_1", "abacus", client_id="abacus-tok")
        assert ans["memories_replaced"] == 1
        assert s._conn.execute("SELECT superseded_by FROM memories WHERE id = ?", (r_bot,)).fetchone()[0] == r_own
    finally:
        s.close()


# ------------------------------------------------------------------ LM-12


def test_lm12_ingest_chunked_rejected_validation_folded_and_redaction(tmp_path: Path) -> None:
    import json

    from recallkeeper_mcp.ingest import ingest_file, ingest_items

    s = _make_store(tmp_path / "lm12.db")
    try:
        mid = s.remember("Water bill is $99", "fact", "robin", provenance="owner_words", source_ref="c1")
        s.forget(mid, "wrong", "robin", rejected=True)
        f = tmp_path / "rej.jsonl"
        f.write_text(
            json.dumps({"content": "The water bill came to $99", "source_ref": "r1", "source_bot": "abacus"}) + "\n",
            encoding="utf-8",
        )
        r_file = ingest_file(s, f)
        assert r_file["rejected"] == 1
        assert r_file["results"][0]["outcome"] == "rejected"

        # Invalid event_date, unknown entity, and malformed tags fail in dry_run too.
        bad_date = [{"content": "Fact A", "source_ref": "r2", "source_bot": "abacus", "event_date": "not-a-date"}]
        bad_ent = [{"content": "Fact B", "source_ref": "r3", "source_bot": "abacus", "entities": ["no-such-ent"]}]
        bad_tags = [{"content": "Fact C", "source_ref": "r4", "source_bot": "abacus", "tags": [123]}]
        assert ingest_items(s, bad_date, dry_run=True)["results"][0]["outcome"] == "error"
        assert ingest_items(s, bad_ent, dry_run=True)["results"][0]["outcome"] == "error"
        assert ingest_items(s, bad_tags, dry_run=True)["results"][0]["outcome"] == "error"

        # Secret-like source_ref is redacted in error payload.
        secret_ref = "sk-1234567890abcdefghijklmnop1234567890"
        r_sec = ingest_items(s, [{"content": "ok note", "source_ref": secret_ref, "source_bot": "abacus"}])
        assert r_sec["results"][0]["outcome"] == "error"
        assert r_sec["results"][0]["source_ref"] == "<redacted>"
        assert "sk-123456" not in json.dumps(r_sec)

        # Re-ingesting a folded active memory returns duplicate instead of inserting another copy.
        s.add_entity("Bluegill", "org")
        base = date(2025, 1, 1)
        for i in range(5):
            d = (base + timedelta(days=i * 10)).isoformat() + "T12:00:00+00:00"
            s.remember(
                f"Bluegill pool service bill {i + 1} was ${100 + i} on account alpha.",
                "fact",
                "abacus",
                created_at=d,
                entities=["bluegill"],
            )
        run_summaries(s, date(2025, 6, 1), now="2025-06-01T02:00:00+00:00")
        r_fold = ingest_items(
            s,
            [{"content": "Bluegill pool service bill 1 was $100 on account alpha.", "source_ref": "new-ref", "source_bot": "abacus"}],
        )
        assert r_fold["results"][0]["outcome"] == "duplicate"
    finally:
        s.close()


# ------------------------------------------------------------------ LM-13


def test_lm13_undo_summary_after_forget_refused_and_owner_effort_counts_goal(tmp_path: Path) -> None:
    from recallkeeper_mcp.receipts import list_receipts, undo
    from recallkeeper_mcp.scopes import WriteScope

    s = _make_store(tmp_path / "lm13.db")
    try:
        s.add_entity("Bluegill", "org")
        base = date(2025, 1, 1)
        for i in range(5):
            d = (base + timedelta(days=i * 10)).isoformat() + "T12:00:00+00:00"
            s.remember(
                f"Bluegill pool service bill {i + 1} was ${100 + i} on account alpha.",
                "fact",
                "abacus",
                created_at=d,
                entities=["bluegill"],
            )
        run_summaries(s, date(2025, 6, 1), now="2025-06-01T02:00:00+00:00")
        s1_id = s._conn.execute(
            "SELECT id FROM memories WHERE source_bot = 'system' AND tags LIKE '%summary%'"
        ).fetchone()["id"]
        rec_built = list_receipts(s, kind="summary_built")["receipts"][0]
        s.forget(s1_id, "retired manually", "robin")
        with pytest.raises(ValueError, match="already undone or retired"):
            with s._write_transaction():
                undo(s, rec_built["ref"]["receipt_id"], by="fleet", client_id="fleet", viewer="robin")
        st_row = s._conn.execute(
            "SELECT disabled FROM summary_state WHERE scope = ?", (rec_built["ref"]["scope"],)
        ).fetchone()
        assert st_row is None or st_row[0] == 0

        # goal_superseded is counted in owner_effort.automatic_changes_7d.
        proj = WriteScope("project", "alpha")
        s.remember("Goal 1: ship v1", "fact", "abacus", tags=["goal"], write_scope=proj)
        s.remember("Goal 2: ship v2", "fact", "abacus", tags=["goal"], write_scope=proj)
        assert s.stats()["owner_effort"]["automatic_changes_7d"] >= 1
    finally:
        s.close()
