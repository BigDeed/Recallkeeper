"""Regression tests for v1.0.0 Wave 1B search, profile, scope, and secrets fixes."""

from __future__ import annotations

import dataclasses
import threading
import tomllib
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import pytest

from recallkeeper_mcp import (
    ask,
    audit,
    bots,
    entity_learning,
    provenance,
    sensitivity,
    site_profile,
    visibility,
)
from recallkeeper_mcp.client_policy import FLEET_DEFAULT, ClientPolicy, install_policies
from recallkeeper_mcp.embeddings import pack_vector
from recallkeeper_mcp.scopes import ScopeError, ScopeRule, WriteScope, call_scope, resolve_write_scope
from recallkeeper_mcp.secrets_guard import find_secret
from recallkeeper_mcp.site_profile import (
    ProfileError,
    load_profile,
    parse_profile,
    reload_profile,
    write_profile,
)
from recallkeeper_mcp.store import MemoryStore


@pytest.fixture
def restore_profile() -> object:
    original = site_profile.PROFILE.path
    assert original is not None
    try:
        yield original
    finally:
        reload_profile(original, force=True)


def _policy(
    client_id: str,
    *,
    projects: frozenset[str] | None = None,
    teams: frozenset[str] | None = None,
    sens: frozenset[str] = frozenset(),
) -> ClientPolicy:
    return dataclasses.replace(
        FLEET_DEFAULT,
        client_id=client_id,
        allowed_bots=frozenset({"otto"}),
        owner_words=False,
        sensitivity_read=sens,
        projects=projects,
        teams=teams,
    )


def test_aud_h01_hot_reload_updates_visibility_sensitivity_provenance_audit_ask_and_history(
    store: MemoryStore, tmp_path: Path, restore_profile: Path
) -> None:
    del restore_profile
    # Store a medical row and a history chain while fixture profile is active (juno privileged).
    med = store.remember(
        "Routine allergy checkup next Tuesday",
        kind="fact",
        source_bot="robin",
        sensitivity="medical",
    )
    first = store.remember("Gate code reminder v1", kind="fact", source_bot="robin")
    second = store.supersede(first, "Gate code reminder v2", source_bot="robin")

    # Warm ask caches before reload.
    assert ask.note_values("Reminder from Zephyr today")["name"] == frozenset({"zephyr"})
    assert "zephyr" in ask._content_words("Check zephyr status")
    assert "zephyr" in ask._singular_words("Check zephyr status")
    assert "zephyr" in ask._item_words("Check zephyr status")

    profile_file = tmp_path / "profile.toml"
    profile_file.write_text(
        """
[owner]
id = "alex"
name = "Alex"

[bots.juno]
name = "Juno"
privileged = false

[bots.otto]
name = "Otto"
privileged = true

[bots.zephyr]
name = "Zephyr"

[bots.cobalt]
name = "Cobalt"

[search]
keep_words = ["cobalt"]

[compat]
owner_words_aliases = ["legacy_owner_words"]
""",
        encoding="utf-8",
    )
    reload_profile(profile_file, force=True)

    # visibility + sensitivity follow the reloaded privileged set and owner.id immediately.
    assert not sensitivity.Viewer("juno").privileged
    assert sensitivity.Viewer("otto").privileged
    juno_scope = visibility.scope_for("juno", "fleet")
    otto_scope = visibility.scope_for("otto", "fleet")
    assert juno_scope.restricted is True
    assert otto_scope.restricted is False
    alex_rule = visibility.scope_for("alex", "fleet").rule
    juno_rule = visibility.scope_for("juno", "fleet").rule
    assert alex_rule is not None and alex_rule.owner is True
    assert juno_rule is not None and juno_rule.owner is False
    assert all(r["id"] != med for r in store.recall("allergy", viewer="juno"))
    assert any(r["id"] == med for r in store.recall("allergy", viewer="otto"))

    # store_search.history show_writer uses current_profile().privileged_viewers().
    juno_hist = store.history(second, viewer="juno")
    otto_hist = store.history(second, viewer="otto")
    assert "written_by" not in juno_hist[0]
    assert "written_by" in otto_hist[0]

    # provenance reads owner_id, owner_words_aliases, and owner_attribution_names dynamically.
    assert provenance.default_provenance("alex") == "owner_words"
    assert provenance.default_provenance("juno") == "bot_inferred"
    assert provenance.normalize_provenance("legacy_owner_words") == "owner_words"
    assert provenance.quotes_owner("Alex confirmed the rollout date") is True

    # entity_learning uses dynamic _current_common_words() including keep_words.
    stop = entity_learning._stop_words()
    assert "zephyr" in stop
    assert "cobalt" not in stop

    # ask caches were cleared and _content_words / note_values reflect new profile & keep_words.
    assert ask._content_words("Check zephyr cobalt") == ["check", "cobalt"]
    assert ask.note_values("Reminder from Zephyr today")["name"] == frozenset()
    assert ask.same_series(
        {"id": "1", "kind": "fact", "content": "note a", "entities": ["alex"], "created_at": "2026-01-01T00:00:00+00:00"},
        {"id": "2", "kind": "fact", "content": "note a", "entities": ["alex"], "created_at": "2026-01-02T00:00:00+00:00"},
    ) is False

    # audit uses dynamic owner_entity and owner_name inside restrictive reversal cues.
    assert "until alex asks" in audit._restrictive_cues()
    r1 = store.remember(
        "Autopay stays paused until alex asks",
        kind="rule",
        source_bot="alex",
        subject="autopay",
        provenance="owner_words",
        created_at="2026-01-01T12:00:00+00:00",
    )
    r2 = store.remember(
        "Autopay enabled for monthly billing",
        kind="rule",
        source_bot="alex",
        subject="autopay",
        provenance="owner_words",
        created_at="2026-02-01T12:00:00+00:00",
    )
    vec = pack_vector(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32))
    store._conn.execute("INSERT OR REPLACE INTO memory_embeddings (memory_id, vector) VALUES (?, ?)", (r1, vec))
    store._conn.execute("INSERT OR REPLACE INTO memory_embeddings (memory_id, vector) VALUES (?, ?)", (r2, vec))
    store._conn.execute("INSERT OR IGNORE INTO entities (id, name, type, aliases) VALUES ('alex', 'Alex', 'person', '[]')")
    store._conn.execute("INSERT OR IGNORE INTO memory_entities (memory_id, entity_id) VALUES (?, 'alex')", (r1,))
    store._conn.execute("INSERT OR IGNORE INTO memory_entities (memory_id, entity_id) VALUES (?, 'alex')", (r2,))
    store._conn.commit()
    findings = audit.find_stale_dated(store, date(2026, 12, 30))
    assert findings == []
    unverified = store.remember(
        "Draft rule for testing",
        kind="rule",
        source_bot="otto",
        provenance="bot_inferred",
    )
    store._conn.execute("UPDATE memories SET kind = 'rule', note = 0 WHERE id = ?", (unverified,))
    store._conn.execute("INSERT OR IGNORE INTO memory_entities (memory_id, entity_id) VALUES (?, 'alex')", (unverified,))
    store._conn.commit()
    # owner_entity ('alex') is excluded from entity_id attribution on unverified rules.
    unv_flags = [f for f in audit.find_unverified_rules(store) if unverified in f["memory_ids"]]
    assert len(unv_flags) == 1
    assert unv_flags[0]["entity_id"] is None
    assert "until alex asks" in audit._restrictive_cues()
    scan = audit.scan_conflicts(store)
    assert any(
        f["detail"].get("differs_on") == ["reversal"]
        and r1 in f["memory_ids"]
        and r2 in f["memory_ids"]
        for f in scan.findings
    ) or (r1, r2) in scan.owner_update_pairs


def test_aud_h02_teams_fail_closed_for_project_scoped_non_fleet_tokens(store: MemoryStore) -> None:
    install_policies(
        {
            "fleet": FLEET_DEFAULT,
            "proj-only": _policy("proj-only", projects=frozenset({"proj-a"}), teams=None),
            "unscoped-bot": _policy("unscoped-bot", projects=None, teams=None),
            "team-allowed": _policy(
                "team-allowed", projects=frozenset({"proj-a"}), teams=frozenset({"secret-team"})
            ),
        }
    )
    row = store.remember_detailed(
        "Secret team roadmap item",
        kind="fact",
        source_bot="robin",
        write_scope=WriteScope("team", "secret-team"),
    )

    proj_only_rule = visibility.scope_for("otto", "proj-only").rule
    unscoped_rule = visibility.scope_for("otto", "unscoped-bot").rule
    fleet_rule = visibility.scope_for("robin", "fleet").rule
    assert proj_only_rule is not None and proj_only_rule.teams == frozenset()
    assert unscoped_rule is not None and unscoped_rule.teams is None
    assert fleet_rule is not None and fleet_rule.teams is None

    with call_scope("team:secret-team"):
        assert store.recall("Secret team roadmap", viewer="otto", client_id="proj-only") == []
        assert len(store.recall("Secret team roadmap", viewer="otto", client_id="unscoped-bot")) == 1
        assert len(store.recall("Secret team roadmap", viewer="otto", client_id="team-allowed")) == 1
        assert len(store.recall("Secret team roadmap", viewer="robin", client_id="fleet")) == 1

    rule_proj_only = ScopeRule(readers=("otto",), projects=frozenset({"proj-a"}), teams=None)
    assert rule_proj_only.allows(
        {"scope": "team", "scope_key": "secret-team", "expires_at": None, "source_bot": "robin"},
        datetime.now(timezone.utc).isoformat(),
    ) is False
    assert row["scope"] == "team"


@pytest.mark.parametrize(
    "bad_regex",
    [
        r"(a+)+$",
        r"(a*)*x",
        r"(.+)+!",
        r"([a-z]+)+",
        r"(a{1,5}){2,}",
        r"(a+){3}",
        r"(a|a)+x",
        r"(a|aa)+!",
        r"([a-z]x|ax)+!",
        r"(?i)(foo|FOO)+x",
    ],
)
def test_aud_m10_dlp_patterns_reject_redos_regexes(bad_regex: str) -> None:
    raw = {"dlp": {"patterns": [{"label": "bad", "regex": bad_regex}]}}
    with pytest.raises(ProfileError):
        parse_profile(raw)


def test_aud_m10_dlp_patterns_accept_safe_regexes_and_chunked_scan(
    tmp_path: Path, restore_profile: Path
) -> None:
    del restore_profile
    profile_file = tmp_path / "profile.toml"
    profile_file.write_text(
        r"""
[owner]
id = "owner"
name = "Alex"

[[dlp.patterns]]
label = "acme code"
regex = "ACME-[0-9]{6}"

[[dlp.patterns]]
label = "grouped hex"
regex = "(?:[0-9a-f]{4}-){3}[0-9a-f]{4}"

[[dlp.patterns]]
label = "env tag"
regex = "(?:dev|prod)+-[0-9]{4}"
""",
        encoding="utf-8",
    )
    reload_profile(profile_file, force=True)
    # Token straddling the 16384-char DLP window boundary is still caught.
    padded = ("x" * 16380) + "ACME-123456" + ("y" * 200)
    assert find_secret(padded) == "acme code"
    assert find_secret("code 1234-abcd-5678-ef01") == "grouped hex"
    assert find_secret("tag devprod-9999") == "env tag"


def test_aud_l01_resolve_write_scope_validates_project_and_rejects_team_prefix() -> None:
    with pytest.raises(ScopeError):
        resolve_write_scope("project", project="team:eng", session=None, ttl_hours=None)
    with pytest.raises(ScopeError):
        resolve_write_scope("project", project="Bad Project!", session=None, ttl_hours=None)
    ws = resolve_write_scope("project", project="My_Proj.1", session=None, ttl_hours=None)
    assert ws == WriteScope(scope="project", key="my_proj.1", expires_at=None)


@pytest.mark.parametrize(
    "text",
    [
        "password: 'my secret phrase'",
        'passphrase: "correct horse battery"',
        'secret = "alpha beta gamma"',
        'pw: "one two three"',
        "passwd is 'quiet maple river'",
    ],
)
def test_aud_l02_secrets_guard_catches_quoted_multi_word_secrets(text: str) -> None:
    assert find_secret(text) == "password, PIN or token"


@pytest.mark.parametrize(
    "safe",
    [
        "the Wi-Fi password is in the password manager",
        "password: 'see vault entry'",
        'secret: "in the safe"',
        '{"password": "none", "note": "hello world"}',
        "password: 'short'",
        '{"secret": "alpha1"}',
    ],
)
def test_aud_l02_secrets_guard_avoids_prose_false_positives(safe: str) -> None:
    assert find_secret(safe) is None


def test_aud_l03_rejects_empty_normalized_alias_and_swaps_privileged_atomically(
    tmp_path: Path, restore_profile: Path
) -> None:
    del restore_profile
    with pytest.raises(ProfileError, match="at least one letter or digit"):
        parse_profile(tomllib.loads('[bots.weird]\nname = "Weird"\naliases = ["---"]\n'))

    assert bots.canonical_bot("---") is None
    assert bots.canonical_bot("") is None

    profile_a = tmp_path / "a.toml"
    profile_b = tmp_path / "b.toml"
    profile_a.write_text(
        '[owner]\nid = "owner"\nname = "Alex"\n[bots.only-a]\nname = "OnlyA"\nprivileged = true\n',
        encoding="utf-8",
    )
    profile_b.write_text(
        '[owner]\nid = "owner"\nname = "Alex"\n[bots.only-b]\nname = "OnlyB"\nprivileged = false\n',
        encoding="utf-8",
    )
    reload_profile(profile_a, force=True)

    stop = threading.Event()
    errors: list[Exception] = []

    def reader() -> None:
        while not stop.is_set():
            listing = {row["id"]: row["privileged"] for row in bots.registry_listing()}
            if "only-a" in listing and listing["only-a"] is not True:
                errors.append(AssertionError("only-a observed with stale privileged=False"))
                return
            if "only-b" in listing and listing["only-b"] is not False:
                errors.append(AssertionError("only-b observed with stale privileged=True"))
                return
            if ("only-a" in listing) == ("only-b" in listing):
                errors.append(AssertionError(f"mixed registry snapshot: {sorted(str(k) for k in listing)}"))
                return

    t = threading.Thread(target=reader)
    t.start()
    try:
        for i in range(40):
            reload_profile(profile_b if i % 2 else profile_a, force=True)
    finally:
        stop.set()
        t.join(timeout=5)
    assert not errors


def test_aud_l04_classification_regexes_compiled_on_site_profile(tmp_path: Path) -> None:
    assert not hasattr(sensitivity, "_CLASS_CACHE_MAP")
    profile = parse_profile(
        tomllib.loads(
            """
[owner]
id = "owner"
name = "Alex"

[classification]
internal_words = ["roadmap"]
confidential_words = ["board deck"]
restricted_words = ["mergers"]
"""
        )
    )
    tiers = [tier for tier, _pat in profile.classification_patterns]
    assert tiers == ["restricted", "confidential", "internal"]
    out = tmp_path / "profile.toml"
    write_profile(profile, out)
    assert load_profile(out) == profile
