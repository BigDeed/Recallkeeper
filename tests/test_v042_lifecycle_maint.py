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

            # Live apply_owner_updates blocks until writer releases _write_lock.
            def run_live_ou() -> None:
                apply_owner_updates(s, dry_run=False)
                done.set()

            to = threading.Thread(target=run_live_ou)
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
        os.symlink(outside, link)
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
