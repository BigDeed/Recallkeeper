from __future__ import annotations

import pytest

from recallkeeper_mcp.secrets_guard import SecretFound
from recallkeeper_mcp.store import MemoryStore


def test_add_entity_rejects_secret_alias(store: MemoryStore) -> None:
    with pytest.raises(SecretFound):
        store.add_entity(
            "Test Vendor",
            aliases=["sk-live-abcdefghijklmnopqrstuvwxyz12"],
        )


def test_update_entity_rejects_secret_description(store: MemoryStore) -> None:
    out = store.add_entity("Safe Place", aliases=["safe-place"])
    with pytest.raises(SecretFound):
        store.update_entity(out["id"], description="password is hunter2longenough")


def test_resolve_review_rejects_secret_note(store: MemoryStore) -> None:
    store._conn.execute(
        "INSERT INTO pending_review (fingerprint, flag_type, severity, memory_ids, summary, "
        "detail, status, created_at, last_seen_at) "
        "VALUES ('fp-test', 'stale_event', 'low', '[]', 'test', '{}', 'pending', "
        "'2026-01-01T00:00:00+00:00', '2026-01-01T00:00:00+00:00')"
    )
    store._conn.commit()
    review_id = store._conn.execute("SELECT id FROM pending_review LIMIT 1").fetchone()[0]
    with pytest.raises(SecretFound):
        store.resolve_review(
            review_id,
            "dismissed",
            note="api key is sk-live-abcdefghijklmnopqrstuvwxyz12",
            resolved_by="robin",
        )