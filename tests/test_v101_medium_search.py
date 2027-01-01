"""Regression tests for v1.0.1 Wave 2 Medium search, entity, and series fixes (M25, M26, M27)."""

from __future__ import annotations

import dataclasses
import time
from pathlib import Path

import numpy as np
import pytest

from recallkeeper_mcp import ask, series
from recallkeeper_mcp.client_policy import FLEET_DEFAULT, install_policies
from recallkeeper_mcp.store import MemoryStore


class _StatusFakeEmb:
    enabled = True
    model_name = "fake-status"
    dimension = 4

    def embed(self, texts: list[str]) -> np.ndarray:
        out = []
        for t in texts:
            if "green" in t:
                v = np.array([0.74, 0.6726, 0.0, 0.0], dtype=np.float32)
            elif "report" in t:
                v = np.array([0.40, 0.9165, 0.0, 0.0], dtype=np.float32)
            else:
                v = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
            v /= np.linalg.norm(v)
            out.append(v)
        return np.array(out, dtype=np.float32)

    def embed_one(self, text: str) -> np.ndarray:
        return self.embed([text])[0]


def test_m25_ask_pass2_uses_df_filtered_real_keywords(tmp_path: Path) -> None:
    st = MemoryStore(tmp_path / "m25.db", _StatusFakeEmb())
    try:
        ent = st.add_entity("Acme Widget", "thing", aliases=["gadget"])
        for i in range(12):
            st.remember(
                f"Daily status report number {i}",
                kind="fact",
                source_bot="robin",
                subject=f"rep{i}",
            )
        tgt = st.remember(
            "Widget status is green",
            kind="fact",
            source_bot="robin",
            subject="widget-sub",
            entities=[ent["id"]],
        )
        p1_hits = st.recall("status", limit=20, viewer="robin")
        r_p1 = next(r for r in p1_hits if r["id"] == tgt)
        assert r_p1["matched_by"] == "semantic"
        assert ask._confidence(st, r_p1, False)[0] == "fairly sure"

        p2_hits = st._ask_pass2_candidates(
            "status",
            [{"id": "dummy", "content": "x", "subject": "widget-sub", "entities": []}],
            entity=None,
            limit=5,
            pool=15,
            span=None,
            viewer="robin",
            client_id="fleet",
        )
        r_p2 = next(r for r in p2_hits if r["id"] == tgt)
        assert r_p2["matched_by"] == "semantic"
        assert ask._confidence(st, r_p2, False)[0] == "fairly sure"
    finally:
        st.close()


def test_m26_update_entity_rejects_name_collision_and_masks_hidden_id(store: MemoryStore) -> None:
    sec_ent = store.add_entity("Secret Clinic", "org")
    store.remember(
        "Visit at Secret Clinic",
        kind="fact",
        source_bot="robin",
        sensitivity="medical",
        entities=[sec_ent["id"]],
    )
    pub_ent = store.add_entity("Public Shop", "org")
    store.remember(
        "Bought coffee at Public Shop",
        kind="fact",
        source_bot="robin",
        entities=[pub_ent["id"]],
    )
    install_policies(
        {
            "fleet": FLEET_DEFAULT,
            "restricted": dataclasses.replace(
                FLEET_DEFAULT,
                client_id="restricted",
                allowed_bots=frozenset({"otto"}),
                owner_words=False,
                sensitivity_read=frozenset(),
                teams=frozenset(),
            ),
        }
    )

    # Restricted caller cannot rename onto a hidden entity's name and learns no entity ID.
    with pytest.raises(ValueError) as hidden_err:
        store.update_entity(
            pub_ent["id"], name="Secret Clinic", viewer="otto", client_id="restricted"
        )
    assert "unavailable" in str(hidden_err.value).lower()
    assert "secret-clinic" not in str(hidden_err.value)

    # Privileged caller sees the colliding visible entity ID.
    with pytest.raises(ValueError) as vis_err:
        store.update_entity(pub_ent["id"], name="Secret Clinic", viewer="robin", client_id="fleet")
    assert "secret-clinic" in str(vis_err.value)

    # Renaming an entity to a casing variant of its own name remains allowed.
    same = store.update_entity(
        pub_ent["id"], name="public shop", viewer="otto", client_id="restricted"
    )
    assert same["id"] == pub_ent["id"]
    assert same["name"] == "public shop"


def test_m27_series_value_labels_bounded_prefix_scan() -> None:
    text = ("hello world " * 4000) + ("$1 " * 400)
    t0 = time.perf_counter()
    labels = series.value_labels(text)
    elapsed = time.perf_counter() - t0
    assert len(labels) == 400
    assert elapsed < 0.25

    sample = "Water bill total $82 and electric bill total $140"
    sample_labels = series.value_labels(sample)
    assert sample_labels == [
        ("money", "$82", frozenset({"bill", "total"})),
        ("money", "$140", frozenset({"bill", "total"})),
    ]
