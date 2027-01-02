"""Wave 4B: Transparent AES-256-GCM encryption at rest, key rotation, and PG parity tests."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from recallkeeper_mcp.crypto_at_rest import (
    Keyring,
    add_rotation_key,
    decrypt_content,
    generate_key_file,
    is_encrypted,
    load_keyring,
)
from recallkeeper_mcp.embeddings import EmbeddingService
from recallkeeper_mcp.postgres_backend import PostgresMemoryStore
from recallkeeper_mcp.scopes import WriteScope, call_scope
from recallkeeper_mcp.store import MemoryStore
from recallkeeper_mcp.store_maintenance import rotate_encryption_key
from recallkeeper_mcp.vault_sync import export_vault


class _FakeEmb(EmbeddingService):
    def embed_one(self, text: str) -> Any:
        # Deterministic 3-dim embedding derived from text length and character sum.
        s = float(sum(ord(c) for c in text) % 97 + 1)
        return np.array([float(max(1, len(text))), s, 1.0], dtype=np.float32)

    def embed(self, texts: list[str]) -> list[Any]:
        return [self.embed_one(t) for t in texts]


def _make_sqlite(db_path: Path, *, enabled: bool = True) -> MemoryStore:
    emb = (
        _FakeEmb(model_name="fake3", enabled=True, _model=object(), provider="fastembed")
        if enabled
        else EmbeddingService(model_name="unused", enabled=False)
    )
    return MemoryStore(db_path=db_path, embeddings=emb)


def test_sqlite_encrypt_on_write_zero_plaintext_on_disk_and_all_read_paths(
    tmp_path: Path, monkeypatch: Any
) -> None:
    key_file = tmp_path / "rk.key"
    generate_key_file(key_file, kid="k1")
    monkeypatch.setenv("RECALLKEEPER_ENCRYPTION_KEY_FILE", str(key_file))
    monkeypatch.delenv("RECALLKEEPER_ENCRYPT_SENSITIVITY", raising=False)

    db_path = tmp_path / "recallkeeper.db"
    marker = "CONFIDENTIAL_DIAGNOSIS_MARKER"
    store = _make_sqlite(db_path, enabled=True)
    try:
        mid = store.remember(
            f"Patient note: {marker} requires follow-up.",
            "note",
            "robin",
            subject="diagnosis",
            tags=["medical", "current-state"],
            write_scope=WriteScope("project", "alpha"),
        )
        # Raw stored SQLite row and FTS table must contain ciphertext only.
        raw_row = store._conn.execute("SELECT content FROM memories WHERE id = ?", (mid,)).fetchone()
        assert raw_row is not None and is_encrypted(str(raw_row["content"]))
        assert marker not in str(raw_row["content"])
        fts_rows = store._conn.execute(
            "SELECT content FROM memories_fts WHERE content LIKE ?", (f"%{marker}%",)
        ).fetchall()
        assert fts_rows == []

        store.checkpoint("TRUNCATE")
        for suffix in ("", "-wal"):
            p = Path(str(db_path) + suffix)
            if p.exists():
                assert marker.encode("utf-8") not in p.read_bytes()

        # Vector/hybrid recall decrypts transparently.
        with call_scope(project="alpha"):
            hits = store.recall(marker, viewer="robin", client_id="fleet")
            assert len(hits) == 1 and hits[0]["id"] == mid and marker in hits[0]["content"]

            # ask() decrypts transparently.
            ans = store.ask(marker, viewer="robin", client_id="fleet")
            assert ans["current"] is not None and marker in ans["current"]["text"]

        # export_jsonl() emits decrypted content.
        exported = store.export_jsonl()
        mem_recs = [json.loads(line) for line in exported if json.loads(line).get("id") == mid]
        assert len(mem_recs) == 1 and marker in mem_recs[0]["content"]

        # export_vault(..., include_sensitive=True) writes decrypted markdown.
        vault_dir = tmp_path / "vault"
        v_res = export_vault(
            store, vault_dir, project="alpha", source_bot="robin", include_sensitive=True
        )
        assert v_res["files_written"] == 1
        md_all = "\n".join(p.read_text(encoding="utf-8") for p in vault_dir.rglob("*.md"))
        assert marker in md_all
    finally:
        store.close()

    # Embeddings-disabled keyword-only recall fallback decrypts in memory and matches.
    store_kw = _make_sqlite(db_path, enabled=False)
    try:
        with call_scope(project="alpha"):
            kw_hits = store_kw.recall(marker, viewer="robin", client_id="fleet")
        assert len(kw_hits) == 1 and kw_hits[0]["id"] == mid and marker in kw_hits[0]["content"]
    finally:
        store_kw.close()


def test_sqlite_set_sensitivity_reencrypts_and_scrubs_fts_and_disk(
    tmp_path: Path, monkeypatch: Any
) -> None:
    key_file = tmp_path / "rk.key"
    generate_key_file(key_file, kid="k1")
    monkeypatch.setenv("RECALLKEEPER_ENCRYPTION_KEY_FILE", str(key_file))
    monkeypatch.delenv("RECALLKEEPER_ENCRYPT_SENSITIVITY", raising=False)

    db_path = tmp_path / "recallkeeper.db"
    marker = "TRANSITION_SECRET_MARKER"
    store = _make_sqlite(db_path, enabled=True)
    try:
        mid = store.remember(
            f"Project alpha launch note: {marker}.",
            "note",
            "robin",
            tags=["goal"],
            write_scope=WriteScope("project", "alpha"),
        )
        # Normal tier stays plaintext by default.
        raw_before = store._conn.execute("SELECT content FROM memories WHERE id = ?", (mid,)).fetchone()
        assert raw_before is not None and not is_encrypted(str(raw_before["content"]))

        # Promote to medical -> re-encrypted in place, FTS scrubbed, readable via bubble/recall.
        store.set_sensitivity(mid, "medical", as_bot="robin", client_id="fleet")
        raw_after = store._conn.execute("SELECT content FROM memories WHERE id = ?", (mid,)).fetchone()
        assert raw_after is not None and is_encrypted(str(raw_after["content"]))
        assert marker not in str(raw_after["content"])
        fts_hits = store._conn.execute(
            "SELECT content FROM memories_fts WHERE content LIKE ?", (f"%{marker}%",)
        ).fetchall()
        assert fts_hits == []

        store._conn.execute("VACUUM")
        store.checkpoint("TRUNCATE")
        for suffix in ("", "-wal"):
            p = Path(str(db_path) + suffix)
            if p.exists():
                assert marker.encode("utf-8") not in p.read_bytes()

        # Recall decrypts transparently.
        with call_scope(project="alpha"):
            hits = store.recall(marker, viewer="robin", client_id="fleet")
        assert len(hits) == 1 and marker in hits[0]["content"]

        # Downgrade back to normal -> decrypted plaintext restored.
        store.set_sensitivity(mid, "normal", as_bot="robin", client_id="fleet")
        raw_down = store._conn.execute("SELECT content FROM memories WHERE id = ?", (mid,)).fetchone()
        assert raw_down is not None and not is_encrypted(str(raw_down["content"]))
        assert marker in str(raw_down["content"])

        # bubble() also decrypts encrypted normal rows when ENCRYPT_SENSITIVITY=all.
        monkeypatch.setenv("RECALLKEEPER_ENCRYPT_SENSITIVITY", "all")
        mid2 = store.remember(
            "Encrypted bubble goal text.",
            "note",
            "robin",
            tags=["goal"],
            write_scope=WriteScope("project", "alpha"),
        )
        raw2 = store._conn.execute("SELECT content FROM memories WHERE id = ?", (mid2,)).fetchone()
        assert raw2 is not None and is_encrypted(str(raw2["content"]))
        bub = store.bubble(project="alpha", topic="", viewer="robin", client_id="fleet")
        assert any("Encrypted bubble goal text." in i["text"] for i in bub["details"])
    finally:
        store.close()


def test_sqlite_key_rotation_drops_old_key(tmp_path: Path, monkeypatch: Any) -> None:
    key_file = tmp_path / "rk.key"
    generate_key_file(key_file, kid="k1")
    monkeypatch.setenv("RECALLKEEPER_ENCRYPTION_KEY_FILE", str(key_file))
    monkeypatch.delenv("RECALLKEEPER_ENCRYPT_SENSITIVITY", raising=False)

    db_path = tmp_path / "recallkeeper.db"
    store = _make_sqlite(db_path, enabled=False)
    try:
        m_med = store.remember(
            "Sensitive medical record omega.",
            "note",
            "robin",
            tags=["medical"],
        )
        m_norm = store.remember(
            "Plain normal record beta.",
            "note",
            "robin",
        )
        old_ring, new_ring = add_rotation_key(key_file, new_kid="k2")
        stats = rotate_encryption_key(store, old_keyring=old_ring, new_keyring=new_ring)
        assert stats["rotated"] == 1
        assert stats["encrypted_new"] == 0
        assert stats["skipped_unencrypted"] == 1
        assert stats["total_checked"] == 2

        # Replace keyring with k2 ONLY (dropping k1) and verify decryption still works.
        k2_only = Keyring(active_kid="k2", keys={"k2": new_ring.keys["k2"]})
        raw_med = store._conn.execute("SELECT content FROM memories WHERE id = ?", (m_med,)).fetchone()
        assert raw_med is not None
        assert str(raw_med["content"]).startswith("rkenc:v1:k2:")
        assert decrypt_content(str(raw_med["content"]), memory_id=m_med, keyring=k2_only) == "Sensitive medical record omega."
        raw_norm = store._conn.execute("SELECT content FROM memories WHERE id = ?", (m_norm,)).fetchone()
        assert raw_norm is not None and not is_encrypted(str(raw_norm["content"]))

        # Switching policy to ENCRYPT_SENSITIVITY=all encrypts previously plaintext rows on rotation.
        monkeypatch.setenv("RECALLKEEPER_ENCRYPT_SENSITIVITY", "all")
        stats2 = rotate_encryption_key(store, old_keyring=k2_only, new_keyring=k2_only)
        assert stats2["rotated"] == 0
        assert stats2["encrypted_new"] == 1
        assert stats2["skipped_unencrypted"] == 0
        raw_norm2 = store._conn.execute("SELECT content FROM memories WHERE id = ?", (m_norm,)).fetchone()
        assert raw_norm2 is not None and str(raw_norm2["content"]).startswith("rkenc:v1:k2:")
    finally:
        store.close()


def test_sqlite_feedback_receipts_review_cards_moved_to_maintenance_mixin(
    tmp_path: Path,
) -> None:
    store = _make_sqlite(tmp_path / "recallkeeper.db", enabled=False)
    try:
        assert store.feedback(rating="right", about="recall", viewer="robin") == {"ok": True}
        assert store.receipts(viewer="robin")["total"] == 0
        assert store.review_cards(viewer="robin")["cards"] == []
    finally:
        store.close()


def test_sqlite_unencrypted_noop_when_key_unset(tmp_path: Path, monkeypatch: Any) -> None:
    monkeypatch.delenv("RECALLKEEPER_ENCRYPTION_KEY_FILE", raising=False)
    assert load_keyring() is None
    store = _make_sqlite(tmp_path / "recallkeeper.db", enabled=False)
    try:
        mid = store.remember("Plain medical note.", "note", "robin", tags=["medical"])
        raw = store._conn.execute("SELECT content FROM memories WHERE id = ?", (mid,)).fetchone()
        assert isinstance(raw, sqlite3.Row) and not is_encrypted(str(raw["content"]))
    finally:
        store.close()


@dataclass
class _PgEncState:
    memories: dict[str, dict[str, Any]] = field(default_factory=dict)
    queries: list[str] = field(default_factory=list)


class _PgEncCursor:
    def __init__(self, state: _PgEncState) -> None:
        self._s = state
        self._rows: list[dict[str, Any]] = []
        self.rowcount = 0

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
        if norm.startswith("SELECT m.* FROM memories m WHERE m.content_hash"):
            self._rows = []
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
            self._rows = [dict(r)] if r is not None and r.get("forgotten_at") is None else []
            return
        if norm.startswith("SELECT id, content, sensitivity FROM memories"):
            self._rows = [
                {"id": r["id"], "content": r["content"], "sensitivity": r.get("sensitivity", "normal")}
                for r in self._s.memories.values()
            ]
            return
        if norm.startswith("SELECT * FROM memories ORDER BY"):
            self._rows = [dict(r) for r in self._s.memories.values()]
            return
        if norm.startswith("SELECT me.source, me.created_at AS link_created_at, e.*"):
            self._rows = []
            return
        if norm.startswith("SELECT * FROM entity_relations ORDER BY"):
            self._rows = []
            return
        if norm.startswith("UPDATE memories SET sensitivity = %s, sensitivity_source = %s, content = %s WHERE id = %s"):
            sens, src, content, mid = plist
            r = self._s.memories.get(str(mid))
            if r is not None:
                r["sensitivity"] = sens
                r["sensitivity_source"] = src
                r["content"] = content
                self.rowcount = 1
            self._rows = []
            return
        if norm.startswith("UPDATE memories SET content = %s WHERE id = %s"):
            content, mid = plist
            r = self._s.memories.get(str(mid))
            if r is not None:
                r["content"] = content
                self.rowcount = 1
            self._rows = []
            return
        if "plainto_tsquery" in norm:
            q = str(plist[0]).lower()
            self._rows = [
                {**r, "rank": 0.4}
                for r in self._s.memories.values()
                if r.get("forgotten_at") is None and q in str(r.get("content") or "").lower()
            ]
            return
        if "m.content LIKE %s" in norm:
            self._rows = [
                dict(r)
                for r in self._s.memories.values()
                if r.get("forgotten_at") is None and is_encrypted(str(r.get("content") or ""))
            ]
            return
        if norm.startswith("SELECT m.* FROM memories m WHERE "):
            self._rows = [
                dict(r)
                for r in self._s.memories.values()
                if r.get("forgotten_at") is None and r.get("hidden_by") is None
            ]
            return
        raise AssertionError(f"Unexpected SQL: {norm}")

    def fetchone(self) -> dict[str, Any] | None:
        return self._rows[0] if self._rows else None

    def fetchall(self) -> list[dict[str, Any]]:
        return list(self._rows)


class _PgEncConn:
    def __init__(self, state: _PgEncState) -> None:
        self._s = state

    def cursor(self) -> _PgEncCursor:
        return _PgEncCursor(self._s)

    def commit(self) -> None:
        return None

    def rollback(self) -> None:
        return None

    def close(self) -> None:
        return None


def test_postgres_encryption_recall_set_sensitivity_export_and_rotation(
    tmp_path: Path, monkeypatch: Any
) -> None:
    key_file = tmp_path / "rk.key"
    generate_key_file(key_file, kid="k1")
    monkeypatch.setenv("RECALLKEEPER_ENCRYPTION_KEY_FILE", str(key_file))
    monkeypatch.delenv("RECALLKEEPER_ENCRYPT_SENSITIVITY", raising=False)

    state = _PgEncState()
    pg = PostgresMemoryStore(
        "postgresql://u@localhost/rk",
        EmbeddingService(model_name="unused", enabled=False),
        connect_fn=lambda _u: _PgEncConn(state),
        init_schema=True,
        vector_dim=3,
    )
    try:
        marker = "PG_CONFIDENTIAL_MARKER"
        m1 = pg.remember_detailed(
            f"Medical record: {marker}.",
            "note",
            "robin",
            tags=["medical"],
        )
        assert is_encrypted(str(state.memories[m1["id"]]["content"]))
        assert marker not in str(state.memories[m1["id"]]["content"])

        hits = pg.recall(marker, viewer="robin", client_id="fleet")
        assert len(hits) == 1 and marker in hits[0]["content"]

        exported = [json.loads(line) for line in pg.export_jsonl()]
        assert len(exported) == 1 and marker in exported[0]["content"]

        # Normal -> medical encrypts in place; medical -> normal decrypts in place.
        m2 = pg.remember_detailed("Plain pg transition.", "note", "robin")
        assert not is_encrypted(str(state.memories[m2["id"]]["content"]))
        pg.set_sensitivity(m2["id"], "medical", as_bot="robin", client_id="fleet")
        assert is_encrypted(str(state.memories[m2["id"]]["content"]))
        pg.set_sensitivity(m2["id"], "normal", as_bot="robin", client_id="fleet")
        assert state.memories[m2["id"]]["content"] == "Plain pg transition."

        # Key rotation via shared store_maintenance.rotate_encryption_key delegates to PG.
        old_ring, new_ring = add_rotation_key(key_file, new_kid="k2")
        stats = rotate_encryption_key(pg, old_keyring=old_ring, new_keyring=new_ring)
        assert stats == {
            "rotated": 1,
            "encrypted_new": 0,
            "skipped_unencrypted": 1,
            "total_checked": 2,
        }
        assert str(state.memories[m1["id"]]["content"]).startswith("rkenc:v1:k2:")
        k2_only = Keyring(active_kid="k2", keys={"k2": new_ring.keys["k2"]})
        assert (
            decrypt_content(
                str(state.memories[m1["id"]]["content"]), memory_id=m1["id"], keyring=k2_only
            )
            == f"Medical record: {marker}."
        )
    finally:
        pg.close()


def test_sqlite_review_cards_brief_ask_related_and_audit_decrypt_content(
    tmp_path: Path, monkeypatch: Any
) -> None:
    key_file = tmp_path / "rk.key"
    generate_key_file(key_file, kid="k1")
    monkeypatch.setenv("RECALLKEEPER_ENCRYPTION_KEY_FILE", str(key_file))
    monkeypatch.setenv("RECALLKEEPER_ENCRYPT_SENSITIVITY", "all")

    store = _make_sqlite(tmp_path / "recallkeeper.db", enabled=True)
    try:
        ent = store.add_entity("CedarSvc", "thing")["id"]
        m_rule = store.remember(
            "CedarSvc timeout rule: 30 seconds.",
            "rule",
            "robin",
            provenance="owner_words",
            subject="timeout",
            entities=[ent],
        )
        m1 = store.remember(
            "CedarSvc dose is 10mg.",
            "note",
            "robin",
            subject="dosage",
            tags=["medical"],
            entities=[ent],
            created_at="2026-01-01T00:00:00+00:00",
        )
        m2 = store.remember(
            "CedarSvc dose is 20mg.",
            "note",
            "robin",
            subject="dosage",
            tags=["medical"],
            entities=[ent],
            created_at="2026-01-02T00:00:00+00:00",
        )
        m_rel = store.remember(
            "CedarSvc deploys on Tuesdays.",
            "note",
            "robin",
            subject="schedule",
            entities=[ent],
            created_at="2026-01-03T00:00:00+00:00",
        )
        assert all(
            is_encrypted(
                str(store._conn.execute("SELECT content FROM memories WHERE id = ?", (mid,)).fetchone()["content"])
            )
            for mid in (m_rule, m1, m2, m_rel)
        )

        # brief() decrypts rules, recent, and text.
        br = store.brief(viewer="robin", client_id="fleet")
        assert "rkenc:v1:" not in br["text"]
        assert br["rules"] is not None and any("30 seconds" in r["text"] for r in br["rules"])
        assert all("rkenc:v1:" not in r["text"] for r in br["rules"])
        assert br["recent"] is not None and all("rkenc:v1:" not in r["text"] for r in br["recent"])

        # ask()["related"] decrypts directly-queried SQLite rows.
        ans = store.ask("What is the CedarSvc dose?", viewer="robin", client_id="fleet")
        assert ans["related"]
        assert all("rkenc:v1:" not in r["text"] for r in ans["related"])

        # audit detects conflict across encrypted shared rows and review_queue/review_cards decrypt.
        store.remember(
            "Shared dosage is 15mg.",
            "note",
            "robin",
            subject="dosage",
            entities=[ent],
            created_at="2026-01-04T00:00:00+00:00",
        )
        store.remember(
            "Shared dosage is 25mg.",
            "note",
            "robin",
            subject="dosage",
            entities=[ent],
            created_at="2026-01-05T00:00:00+00:00",
        )
        audit_res = store.run_audit(trigger="manual", viewer="robin", client_id="fleet")
        assert audit_res["found"] >= 1
        rq = store.review_queue(viewer="robin", client_id="fleet")
        assert rq["items"]
        for item in rq["items"]:
            for mem in item["memories"]:
                assert "rkenc:v1:" not in mem["snippet"]
        cards = store.review_cards(viewer="robin", client_id="fleet")
        assert cards["cards"]
        for card in cards["cards"]:
            for ans_item in card["answers"]:
                assert "rkenc:v1:" not in ans_item["text"]
    finally:
        store.close()


def test_sqlite_summaries_and_owner_updates_decrypt_content(
    tmp_path: Path, monkeypatch: Any
) -> None:
    from recallkeeper_mcp.owner_updates import apply_owner_updates
    from recallkeeper_mcp.summaries import _candidates, _project_candidates

    key_file = tmp_path / "rk.key"
    generate_key_file(key_file, kid="k1")
    monkeypatch.setenv("RECALLKEEPER_ENCRYPTION_KEY_FILE", str(key_file))
    monkeypatch.setenv("RECALLKEEPER_ENCRYPT_SENSITIVITY", "all")

    store = _make_sqlite(tmp_path / "recallkeeper.db", enabled=True)
    try:
        m_shared = store.remember(
            "Shared invoice amount is $10.",
            "note",
            "robin",
            subject="invoice",
        )
        m_proj = store.remember(
            "Project alpha invoice amount is $20.",
            "note",
            "robin",
            subject="invoice",
            write_scope=WriteScope("project", "alpha"),
        )
        assert is_encrypted(
            str(store._conn.execute("SELECT content FROM memories WHERE id = ?", (m_shared,)).fetchone()["content"])
        )
        assert is_encrypted(
            str(store._conn.execute("SELECT content FROM memories WHERE id = ?", (m_proj,)).fetchone()["content"])
        )
        cands = _candidates(store)
        assert any("Shared invoice amount is $10." in c["content"] for c in cands)
        assert all("rkenc:v1:" not in c["content"] for c in cands)
        proj_cands = _project_candidates(store)
        assert any("Project alpha invoice amount is $20." in c["content"] for c in proj_cands["alpha"])
        assert all("rkenc:v1:" not in c["content"] for c in proj_cands["alpha"])

        # owner_updates replaces an encrypted older owner rule with a newer encrypted owner rule.
        ent = store.add_entity("PolicySvc", "thing")["id"]
        old_rule = store.remember(
            "PolicySvc monthly fee is $15.",
            "rule",
            "robin",
            provenance="owner_words",
            subject="fee",
            entities=[ent],
            created_at="2026-01-01T00:00:00+00:00",
        )
        new_rule = store.remember(
            "PolicySvc monthly fee is $30.",
            "rule",
            "robin",
            provenance="owner_words",
            subject="fee",
            entities=[ent],
            created_at="2026-01-05T00:00:00+00:00",
        )
        apply_owner_updates(store, now="2026-01-06T00:00:00+00:00")
        old_row = store._conn.execute(
            "SELECT superseded_by FROM memories WHERE id = ?", (old_rule,)
        ).fetchone()
        assert old_row is not None and old_row["superseded_by"] == new_rule
    finally:
        store.close()
