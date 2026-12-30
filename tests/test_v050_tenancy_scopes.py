"""Tests for v0.5.0 enterprise sensitivity tiers, principals/teams, and team scopes."""

from __future__ import annotations

import dataclasses
import tomllib
from pathlib import Path

import pytest

from recallkeeper_mcp import site_profile
from recallkeeper_mcp.client_policy import FLEET_DEFAULT, ClientPolicy, install_policies
from recallkeeper_mcp.scopes import (
    SCOPES,
    CallScope,
    ScopeError,
    ScopeRule,
    WriteScope,
    call_scope,
    current_call_scope,
    parse_team,
    resolve_write_scope,
)
from recallkeeper_mcp.sensitivity import (
    RESTRICTED,
    SENSITIVITIES,
    classify,
    more_restrictive,
    parse_sensitivity,
    rank,
)
from recallkeeper_mcp.site_profile import (
    PrincipalSpec,
    ProfileError,
    TeamSpec,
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


def test_sensitivity_tiers_ranking_and_classification_words(
    tmp_path: Path, restore_profile: Path
) -> None:
    del restore_profile
    assert SENSITIVITIES == ("normal", "internal", "confidential", "restricted", "medical", "id")
    assert RESTRICTED == ("internal", "confidential", "restricted", "medical", "id")
    assert rank("normal") < rank("internal") < rank("confidential") < rank("restricted")
    assert rank("restricted") < rank("medical") < rank("id")
    assert more_restrictive("medical", "internal") == "medical"
    assert more_restrictive("id", "medical") == "id"
    assert parse_sensitivity("Confidential") == "confidential"
    with pytest.raises(ValueError):
        parse_sensitivity("top-secret")

    # Default fixture profile has no [classification] words, so ordinary prose stays normal.
    assert classify("Quarterly roadmap and board deck review") == "normal"

    profile_file = tmp_path / "profile.toml"
    profile_file.write_text(
        """
[owner]
id = "owner"
name = "Alex"

[classification]
internal_words = ["roadmap", "sprint review"]
confidential_words = ["board deck"]
restricted_words = ["mergers"]
""",
        encoding="utf-8",
    )
    reload_profile(profile_file, force=True)
    assert classify("Weekly roadmap notes") == "internal"
    assert classify("Sprint review action items") == "internal"
    assert classify("Prepare the board deck") == "confidential"
    assert classify("Confidential mergers update and board deck") == "restricted"
    # Built-in medical and id tiers still outrank custom classification lists.
    assert classify("Board deck mentions cancer diagnosis") == "medical"
    assert classify("Mergers draft lists passport number") == "id"


def test_principals_teams_classification_parse_round_trip_and_lookup(tmp_path: Path) -> None:
    toml_text = """
[owner]
id = "owner"
name = "Alex"

[principals.alice]
name = "Alice"
role = "approver"
teams = ["platform", "security"]
projects = ["api.svc", "core-app"]

[principals.ci-runner]
name = "CI Runner"
role = "service"
teams = ["platform"]

[teams.platform]
name = "Platform"
projects = ["api.svc", "web_ui"]
approvers = ["alice"]

[teams.security]
name = "Security"
projects = ["api.svc"]
approvers = ["alice"]

[classification]
internal_words = ["Roadmap", "roadmap"]
confidential_words = ["earnings"]
restricted_words = ["m&a"]
"""
    profile = parse_profile(tomllib.loads(toml_text))
    assert profile.principals == (
        PrincipalSpec("alice", "Alice", "approver", ("platform", "security"), ("api.svc", "core-app")),
        PrincipalSpec("ci-runner", "CI Runner", "service", ("platform",), ()),
    )
    assert profile.teams == (
        TeamSpec("platform", "Platform", ("api.svc", "web_ui"), ("alice",)),
        TeamSpec("security", "Security", ("api.svc",), ("alice",)),
    )
    assert profile.teams_for_project("api.svc") == ("platform", "security")
    assert profile.teams_for_project("WEB_UI") == ("platform",)
    assert profile.teams_for_project("unknown") == ()

    out = tmp_path / "profile.toml"
    write_profile(profile, out)
    assert load_profile(out) == profile


@pytest.mark.parametrize(
    ("toml_text", "needle"),
    [
        ("principals = 1", "[principals] must be a table"),
        ("[principals.a]\nrole = 'superadmin'", "role must be one of"),
        ("[principals.a]\nunknown = 1", "unknown keys"),
        ("[principals.a]\nteams = ['Bad Team']", "lowercase letters"),
        ("[principals.a]\nprojects = ['bad project']", "invalid project"),
        ("teams = 'x'", "[teams] must be a table"),
        ("[teams.t]\nprojects = [123]", "invalid project"),
        ("[teams.t]\nextra = true", "unknown keys"),
        ("classification = []", "[classification] must be a table"),
        ("[classification]\nsecret_words = ['x']", "unknown keys"),
        ("[classification]\ninternal_words = ['']", "non-empty strings"),
    ],
)
def test_invalid_principals_teams_classification_rejected(toml_text: str, needle: str) -> None:
    with pytest.raises(ProfileError) as err:
        parse_profile(tomllib.loads(toml_text))
    assert needle in str(err.value)


def test_team_scope_parsing_shorthand_and_scope_rule(tmp_path: Path, restore_profile: Path) -> None:
    del restore_profile
    assert "team" in SCOPES
    assert parse_team("Platform_1.v2") == "platform_1.v2"
    assert parse_team(None) is None
    with pytest.raises(ScopeError):
        parse_team("team:")
    with pytest.raises(ScopeError):
        parse_team("bad team!")

    # WriteScope / resolve_write_scope with explicit scope and team: shorthand.
    assert resolve_write_scope("team", project="platform", session=None, ttl_hours=None) == WriteScope(
        "team", "platform", None
    )
    assert resolve_write_scope(
        "team", project="team:platform", session=None, ttl_hours=None
    ) == WriteScope("team", "platform", None)
    assert resolve_write_scope(
        None, project="team:security", session=None, ttl_hours=None
    ) == WriteScope("team", "security", None)
    for args in (
        ("team", None),
        ("team", "team:"),
        (None, "team:"),
    ):
        with pytest.raises(ScopeError):
            resolve_write_scope(args[0], project=args[1], session=None, ttl_hours=None)

    # call_scope routes team:<slug> to CallScope.team.
    with call_scope("team:platform"):
        assert current_call_scope() == CallScope(project=None, session=None, team="platform")
    with call_scope(project="api-svc", team="security"):
        assert current_call_scope() == CallScope(project="api-svc", session=None, team="security")
    with pytest.raises(ScopeError):
        with call_scope("team:"):
            pass
    with pytest.raises(ScopeError):
        with call_scope("team:platform", team="security"):
            pass

    # ScopeRule.allows and sql_fragment enforce team allow-list and project inheritance.
    profile_file = tmp_path / "profile.toml"
    profile_file.write_text(
        """
[owner]
id = "owner"
name = "Alex"

[teams.platform]
name = "Platform"
projects = ["api-svc"]

[teams.security]
name = "Security"
projects = ["api-svc"]
""",
        encoding="utf-8",
    )
    reload_profile(profile_file, force=True)
    row_plat = {"scope": "team", "scope_key": "platform", "expires_at": None, "source_bot": "owner"}
    row_sec = {"scope": "team", "scope_key": "security", "expires_at": None, "source_bot": "owner"}

    rule_plat = ScopeRule(
        readers=("owner",),
        projects=frozenset({"api-svc"}),
        teams=frozenset({"platform"}),
        call=CallScope(project="api-svc"),
    )
    assert rule_plat.allows(row_plat, "2026-01-01T00:00:00+00:00")
    assert not rule_plat.allows(row_sec, "2026-01-01T00:00:00+00:00")
    sql, params = rule_plat.sql_fragment("m", "2026-01-01T00:00:00+00:00")
    assert "m.scope = 'team' AND m.scope_key IN (?)" in sql
    assert "platform" in params and "security" not in params

    # Disallowed team explicitly requested yields no team clause.
    rule_denied = ScopeRule(
        readers=("owner",),
        teams=frozenset({"platform"}),
        call=CallScope(team="security"),
    )
    sql_d, params_d = rule_denied.sql_fragment("m", "2026-01-01T00:00:00+00:00")
    assert "m.scope = 'team'" not in sql_d
    assert "security" not in params_d


def test_project_inherits_owning_team_rules_in_recall_brief_and_bubble(
    store: MemoryStore, tmp_path: Path, restore_profile: Path
) -> None:
    del restore_profile
    profile_file = tmp_path / "profile.toml"
    profile_file.write_text(
        """
[owner]
id = "robin"
name = "Robin"

[bots.otto]
name = "Otto"

[teams.platform]
name = "Platform"
projects = ["api-svc"]

[teams.security]
name = "Security"
projects = ["api-svc"]
""",
        encoding="utf-8",
    )
    reload_profile(profile_file, force=True)
    install_policies(
        {
            "fleet": FLEET_DEFAULT,
            "plat-bot": _policy(
                "plat-bot", projects=frozenset({"api-svc"}), teams=frozenset({"platform"})
            ),
            "no-team-bot": _policy(
                "no-team-bot", projects=frozenset({"api-svc"}), teams=frozenset()
            ),
        }
    )

    store.remember(
        "Platform deployments require canary rollout",
        kind="rule",
        source_bot="robin",
        provenance="owner_words",
        write_scope=WriteScope("team", "platform"),
        client_id="fleet",
    )
    store.remember(
        "Security team rotates keys every 90 days",
        kind="rule",
        source_bot="robin",
        provenance="owner_words",
        write_scope=WriteScope("team", "security"),
        client_id="fleet",
    )
    store.remember(
        "API service uses port 8080",
        kind="rule",
        source_bot="robin",
        provenance="owner_words",
        write_scope=WriteScope("project", "api-svc"),
        client_id="fleet",
    )

    # Direct team:<slug> recall respects team allow-list.
    with call_scope("team:platform"):
        plat_hits = store.recall("canary", viewer="otto", client_id="plat-bot")
        assert [h["content"] for h in plat_hits] == ["Platform deployments require canary rollout"]
        assert store.recall("canary", viewer="otto", client_id="no-team-bot") == []
    with call_scope("team:security"):
        assert store.recall("rotates keys", viewer="otto", client_id="plat-bot") == []
        assert len(store.recall("rotates keys", viewer="robin", client_id="fleet")) == 1

    # Project recall inherits only permitted owning-team rules.
    with call_scope("api-svc"):
        proj_plat = store.recall("canary", viewer="otto", client_id="plat-bot")
        assert len(proj_plat) == 1
        assert store.recall("rotates keys", viewer="otto", client_id="plat-bot") == []
        assert store.recall("canary", viewer="otto", client_id="no-team-bot") == []

        # brief includes owning-team rules for authorized callers, hides unauthorized teams.
        br_plat = store.brief(viewer="otto", client_id="plat-bot")
        plat_rule_texts = [r["text"] for r in br_plat["rules"]]
        assert "API service uses port 8080" in plat_rule_texts
        assert "Platform deployments require canary rollout" in plat_rule_texts
        assert "Security team rotates keys every 90 days" not in plat_rule_texts

        br_none = store.brief(viewer="otto", client_id="no-team-bot")
        none_rule_texts = [r["text"] for r in br_none["rules"]]
        assert "API service uses port 8080" in none_rule_texts
        assert "Platform deployments require canary rollout" not in none_rule_texts
        assert "Security team rotates keys every 90 days" not in none_rule_texts

    # bubble core includes owning-team owner rules only when authorized.
    bub_plat = store.bubble(project="api-svc", topic="deploy", viewer="otto", client_id="plat-bot")
    bub_plat_core = [c["text"] for c in bub_plat["core"]]
    assert "API service uses port 8080" in bub_plat_core
    assert "Platform deployments require canary rollout" in bub_plat_core
    assert "Security team rotates keys every 90 days" not in bub_plat_core

    bub_none = store.bubble(project="api-svc", topic="deploy", viewer="otto", client_id="no-team-bot")
    bub_none_core = [c["text"] for c in bub_none["core"]]
    assert "API service uses port 8080" in bub_none_core
    assert "Platform deployments require canary rollout" not in bub_none_core
    assert "Security team rotates keys every 90 days" not in bub_none_core

    bub_fleet = store.bubble(project="api-svc", topic="deploy", viewer="robin", client_id="fleet")
    bub_fleet_core = [c["text"] for c in bub_fleet["core"]]
    assert "Platform deployments require canary rollout" in bub_fleet_core
    assert "Security team rotates keys every 90 days" in bub_fleet_core


def test_unauthorized_team_rows_are_invariant_and_team_only_store_is_gated(
    store: MemoryStore, tmp_path: Path, restore_profile: Path
) -> None:
    del restore_profile
    profile_file = tmp_path / "profile.toml"
    profile_file.write_text(
        """
[owner]
id = "robin"
name = "Robin"

[bots.otto]
name = "Otto"

[teams.alpha]
name = "Alpha"
projects = ["svc"]

[teams.beta]
name = "Beta"
projects = ["svc"]
""",
        encoding="utf-8",
    )
    reload_profile(profile_file, force=True)
    install_policies(
        {
            "fleet": FLEET_DEFAULT,
            "alpha-bot": _policy(
                "alpha-bot", projects=frozenset({"svc"}), teams=frozenset({"alpha"})
            ),
        }
    )

    store.remember(
        "Alpha deployment cadence is weekly",
        kind="rule",
        source_bot="robin",
        provenance="owner_words",
        write_scope=WriteScope("team", "alpha"),
        client_id="fleet",
    )
    with call_scope("svc"):
        before = store.recall("cadence", viewer="otto", client_id="alpha-bot")
    # Insert unauthorized team row with NO project/private/session rows in the DB.
    store.remember(
        "Beta secret cadence is hourly",
        kind="rule",
        source_bot="robin",
        provenance="owner_words",
        write_scope=WriteScope("team", "beta"),
        client_id="fleet",
    )
    with call_scope("svc"):
        after = store.recall("cadence", viewer="otto", client_id="alpha-bot")
    assert after == before
    assert all("Beta" not in item["content"] for item in after)
