from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from recallkeeper_mcp import cli
from recallkeeper_mcp.embeddings import EmbeddingService
from recallkeeper_mcp.store import MemoryStore


def _chain(store: MemoryStore, n: int) -> list[str]:
    ids = [store.remember(f"Chain version {i} of the plan", "fact", "juno") for i in range(n)]
    for old, new in zip(ids, ids[1:]):
        store._conn.execute("UPDATE memories SET superseded_by = ? WHERE id = ?", (new, old))
    store._conn.commit()
    return ids


def _sup(store: MemoryStore, mid: str) -> str | None:
    return store._conn.execute("SELECT superseded_by FROM memories WHERE id = ?", (mid,)).fetchone()[0]


def test_purge_head_revives_predecessor(store: MemoryStore) -> None:
    a, b = _chain(store, 2)
    res = store.hard_purge_detailed(b)
    assert res["purged"] is True and res["revived"] == [a]
    assert _sup(store, a) is None
    assert store.hard_purge(b) is False


def test_purge_middle_splices(store: MemoryStore) -> None:
    a, b, c = _chain(store, 3)
    res = store.hard_purge_detailed(b)
    assert res["revived"] == [] and res["relinked"] == [a]
    assert _sup(store, a) == c
    assert [h["id"] for h in store.history(a)] == [a, c]


def test_cli_purge_lists_revived(
    monkeypatch: pytest.MonkeyPatch, tmp_data: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(
        EmbeddingService, "create", classmethod(lambda cls: cls(model_name="x", enabled=False, _model=None))
    )
    st = MemoryStore(tmp_data / "recallkeeper.db", EmbeddingService(model_name="x", enabled=False))
    a, b = _chain(st, 2)
    st.close()
    monkeypatch.setattr(sys, "argv", ["recallkeeper", "purge", b])
    try:
        cli.main()
    except SystemExit as e:
        assert not e.code
    out = capfd.readouterr().out
    assert a in out and "Chain version" not in out


def _flag_setup(store: MemoryStore, n: int = 9) -> tuple[str, int]:
    out = store.ingest(
        [{"content": f"Jonah pediatrician form {n} due 2020-01-01", "source_ref": f"j:{n}", "source_bot": "juno"}]
    )
    mid = out["results"][0]["id"]
    store.run_audit()
    items = store.review_queue(status="all", include_info=True, viewer="robin")["items"]
    flag = [f for f in items if f["memory_ids"] == [mid]]
    assert flag
    return mid, flag[0]["id"]


def test_flags_removed_and_orphan_flag_hidden(store: MemoryStore) -> None:
    mid, rid = _flag_setup(store)
    assert store.hard_purge(mid) is True
    assert store._conn.execute("SELECT COUNT(*) FROM pending_review WHERE id = ?", (rid,)).fetchone()[0] == 0
    # An orphan flag (row deleted without cleanup) stays hidden from non-privileged viewers.
    mid2, rid2 = _flag_setup(store, 10)
    store._conn.execute("DELETE FROM memories WHERE id = ?", (mid2,))
    store._conn.commit()
    for kwargs in ({}, {"viewer": "amos"}, {"viewer": "claude-code", "client_id": "claude-code"}):
        q = store.review_queue(status="all", include_info=True, **kwargs)
        assert rid2 not in [f["id"] for f in q["items"]]
    q = store.review_queue(status="all", include_info=True, viewer="robin")
    assert rid2 in [f["id"] for f in q["items"]]


def test_resend_after_purge_is_already_ingested(store: MemoryStore) -> None:
    item = {"content": "Abacus says the HOA is paid monthly", "source_ref": "j:77", "source_bot": "abacus"}
    mid = store.ingest([item])["results"][0]["id"]
    assert store.hard_purge(mid) is True
    row = store._conn.execute("SELECT memory_id FROM ingest_log WHERE source_ref = 'j:77'").fetchone()
    assert row is not None and row[0] is None
    for client_id in ("fleet", "claude-code"):
        res = store.ingest([dict(item)], client_id=client_id)
        assert res["results"][0]["outcome"] == "already_ingested"
        assert res["imported"] == 0
    assert store._conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0] == 0


def test_marker_gone_from_db_file_after_purge(tmp_data: Path) -> None:
    db = tmp_data / "scrub.db"
    st = MemoryStore(db, EmbeddingService(model_name="x", enabled=False))
    marker = "zqxjvkmarkerpurgeunique"
    keep = st.remember("Ordinary keeper row about gardening", "fact", "juno")
    gone = st.remember(f"Secret note {marker} to be destroyed", "fact", "juno", subject=marker)
    for i in range(30):
        st.remember(f"Filler row number {i} about weather", "fact", "juno")
    st.checkpoint("TRUNCATE")
    assert marker.encode() in db.read_bytes()
    assert st.hard_purge(gone) is True
    st.checkpoint("TRUNCATE")
    data = db.read_bytes()
    wal = Path(f"{db}-wal")
    if wal.exists():
        data += wal.read_bytes()
    assert marker.encode() not in data
    assert st._conn.execute("SELECT id FROM memories WHERE id = ?", (keep,)).fetchone()
    st.close()


def test_history_covers_branches_from_any_node(store: MemoryStore) -> None:
    b = store.remember("Branch b text", "fact", "juno", created_at="2020-01-01T00:00:00+00:00")
    c = store.remember("Branch c text", "fact", "juno", created_at="2020-01-02T00:00:00+00:00")
    x = store.remember("Head x text", "fact", "juno", created_at="2020-01-03T00:00:00+00:00")
    for old in (b, c):
        store._conn.execute("UPDATE memories SET superseded_by = ? WHERE id = ?", (x, old))
    store._conn.commit()
    for start in (b, c, x):
        assert [h["id"] for h in store.history(start)] == [b, c, x]
    items = {h["id"]: h for h in store.history(b)}
    assert items[b]["superseded_by"] == x and items[x]["superseded_by"] is None


def test_linear_history_order_unchanged(store: MemoryStore) -> None:
    ids = _chain(store, 4)
    for start in ids:
        assert [h["id"] for h in store.history(start)] == ids


def test_hidden_successor_id_not_leaked(store: MemoryStore) -> None:
    old = store.remember("Public plan v1", "fact", "juno")
    new = store.remember("Jonah pediatrician plan v2", "fact", "juno")
    store._conn.execute("UPDATE memories SET superseded_by = ? WHERE id = ?", (new, old))
    store._conn.commit()
    hist = store.history(old)
    assert [h["id"] for h in hist] == [old] and hist[0]["superseded_by"] is None
    assert new not in json.dumps(hist)
    full = store.history(old, viewer="juno")
    assert full[0]["superseded_by"] == new
