"""The visibility rule is decided in exactly one place.

It used to exist three times in `store.py` — a SQL fragment, a per-row check, and a report
variant — and that triplication is how the entity-metadata leak happened: one copy scoped the
count while another let the name and description through.

These tests pin the property that makes the extraction worth having: the SQL and the per-row
check can never disagree, because both come from one `VisibilityScope`.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from recallkeeper_mcp.client_policy import FLEET_DEFAULT, ClientPolicy, install_policies
from recallkeeper_mcp.embeddings import EmbeddingService
from recallkeeper_mcp.store import MemoryStore
from recallkeeper_mcp.visibility import report_scope_for, scope_for

NO_EMB = EmbeddingService(model_name="off", enabled=False, _model=None)


@pytest.fixture
def store(tmp_path: Path):
    install_policies(
        {
            "fleet": FLEET_DEFAULT,
            "pike": ClientPolicy(
                "pike", frozenset({"pike"}), False, frozenset(), True, frozenset()
            ),
            "medcooper": ClientPolicy(
                "medcooper", frozenset({"pike"}), False, frozenset({"medical"}), True, frozenset()
            ),
        }
    )
    mem = MemoryStore(tmp_path / "vis.db", NO_EMB)
    yield mem
    mem.close()


@pytest.fixture
def rows(store: MemoryStore) -> dict[str, str]:
    return {
        "plain": store.remember("plain note about lunch", "fact", "pike"),
        "own_med": store.remember(
            "medical: penicillin allergy", "fact", "pike", sensitivity="medical"
        ),
        "other_med": store.remember(
            "medical by juno about jonah", "fact", "juno", sensitivity="medical"
        ),
    }


def _ids_via_sql(store: MemoryStore, viewer, client_id) -> set[str]:
    clause, params = store._visible_clause(viewer, client_id)
    rows = store._conn.execute(f"SELECT m.id FROM memories m WHERE 1=1{clause}", params).fetchall()
    return {r[0] for r in rows}


# The behaviour of the original three-copy implementation, captured before the extraction.
BASE = [
    (("pike", "fleet"), {"plain", "own_med"}),
    (("juno", "fleet"), {"plain", "own_med", "other_med"}),
    ((None, "fleet"), {"plain"}),
    (("pike", "pike"), {"plain", "own_med"}),
    (("pike", "medcooper"), {"plain", "own_med", "other_med"}),
    ((None, "pike"), {"plain"}),
]


@pytest.mark.parametrize(("viewer", "client_id"), [c for c, _ in BASE])
def test_sql_matches_the_captured_baseline(
    store: MemoryStore, rows: dict[str, str], viewer, client_id
) -> None:
    expected = dict(BASE)[(viewer, client_id)]
    got = {k for k, v in rows.items() if v in _ids_via_sql(store, viewer, client_id)}
    assert got == expected


@pytest.mark.parametrize(("viewer", "client_id"), [c for c, _ in BASE])
def test_row_check_agrees_with_sql_everywhere(
    store: MemoryStore, viewer, client_id
) -> None:
    """The two expressions of the rule can never disagree, because there is one rule."""
    sql_ids = _ids_via_sql(store, viewer, client_id)
    for row in store._conn.execute("SELECT * FROM memories"):
        assert store._can_view(row, viewer, client_id) == (row["id"] in sql_ids), (
            viewer,
            client_id,
            row["id"],
        )


def test_a_privileged_viewer_gets_no_filter_at_all() -> None:
    """Nothing hidden means no clause, so a privileged caller pays nothing."""
    scope = scope_for("juno", "fleet")
    assert scope.sees_everything
    assert scope.sql_fragment() == ("", [])


def test_an_anonymous_viewer_sees_only_normal() -> None:
    scope = scope_for(None, "fleet")
    assert scope.restricted
    clause, params = scope.sql_fragment()
    assert params == ["normal"]
    assert "sensitivity IN (?)" in clause


@pytest.fixture
def policies():
    install_policies(
        {
            "fleet": FLEET_DEFAULT,
            "pike": ClientPolicy(
                "pike", frozenset({"pike"}), False, frozenset(), True, frozenset()
            ),
            "medcooper": ClientPolicy(
                "medcooper", frozenset({"pike"}), False, frozenset({"medical"}), True, frozenset()
            ),
        }
    )


def test_authors_can_read_their_own_restricted_rows(policies) -> None:
    scope = scope_for("pike", "pike")
    assert scope.allows("medical", "pike")     # wrote it
    assert not scope.allows("medical", "juno")    # someone else's


def test_a_client_cleared_for_a_class_can_read_it(policies) -> None:
    scope = scope_for("pike", "medcooper")
    assert scope.allows("medical", "juno")
    assert not scope.allows("id", "juno")


def test_reports_stay_unfiltered_for_fleet_only(policies) -> None:
    """`/health` and `stats` report whole-database figures for the owner; reads never do."""
    assert report_scope_for("pike", "fleet").sees_everything
    assert not report_scope_for("pike", "pike").sees_everything


def test_an_unknown_as_bot_is_refused() -> None:
    """Unknown ids are rejected by the bot registry, so a malformed one never reaches the rule."""
    with pytest.raises(ValueError, match="Unknown as_bot"):
        scope_for("Not A Slug!", "fleet")


def test_legacy_author_slug_is_still_matched() -> None:
    """Rows written as "neuralink" stay readable by the same bot now called recallkeeper."""
    # recallkeeper is a privileged viewer, so it sees everything and needs no author list.
    assert scope_for("recallkeeper", "fleet").sees_everything
    # A non-privileged bot still matches rows stored under its pre-rename slug.
    from recallkeeper_mcp.bots import author_match_slugs

    assert author_match_slugs("recallkeeper") == ["recallkeeper", "neuralink"]


def test_store_does_not_re_implement_the_rule() -> None:
    """A guard against the triplication coming back: store.py must delegate."""
    import inspect

    from recallkeeper_mcp import store as store_module

    for name in ("_visible_clause", "_can_view", "_report_clause"):
        src = inspect.getsource(getattr(store_module.MemoryStore, name))
        assert "scope_for" in src or "report_scope_for" in src, name
        # None of them may build the rule by hand any more.
        assert "sensitivity = 'normal'" not in src, name
