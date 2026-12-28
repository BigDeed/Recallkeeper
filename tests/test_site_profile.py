"""The site profile: nothing personal is in the code, and one local file supplies it.

Two things are pinned here. A fresh install (no profile) knows no owner name, no bots beyond
the built-in ids and no entities. And a profile supplies all of those, including who may read
medical and id rows, without any code change.

The profile is read once per process at import, so behaviour under a different profile is
checked in a child process.
"""

from __future__ import annotations

import argparse
import json
import os
import stat
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from recallkeeper_mcp import site_profile
from recallkeeper_mcp.site_profile import (
    BotSpec,
    EntitySpec,
    ProfileError,
    SiteProfile,
    load_profile,
    parse_profile,
    with_bot,
    write_profile,
)

EXAMPLE = """
[owner]
id = "sam"
name = "Sam"
aliases = ["samantha", "boss"]

[bots.helper]
name = "Helper"
aliases = ["helper-bot"]
privileged = true

[bots.scout]
name = "Scout"

[entities.car]
name = "The car"
type = "thing"
aliases = ["hatchback"]
description = "The family car."
"""


def _run(code: str, tmp_path: Path, profile: Path | None, *extra_env: tuple[str, str]) -> subprocess.CompletedProcess:
    env = {
        "PATH": os.environ["PATH"],
        "HOME": str(tmp_path / "home"),
        "USERPROFILE": str(tmp_path / "home"),
        "LOCALAPPDATA": str(tmp_path / "localappdata"),
        "PYTHONUTF8": "1",
        "HF_HUB_OFFLINE": "1",
        "RECALLKEEPER_DATA_DIR": str(tmp_path / "data"),
        "RECALLKEEPER_PROFILE": str(profile if profile is not None else tmp_path / "absent.toml"),
    }
    for key in ("SystemRoot", "WINDIR", "COMSPEC", "PATHEXT", "TEMP", "TMP"):
        if key in os.environ:
            env[key] = os.environ[key]
    env.update(dict(extra_env))
    return subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True, encoding="utf-8", timeout=120
    )


def _json(proc: subprocess.CompletedProcess) -> dict:
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout.strip().splitlines()[-1])


# ------------------------------------------------------------------ defaults


def test_the_default_profile_names_nobody() -> None:
    profile = SiteProfile()
    assert sorted(profile.registry()) == ["assistant", "owner", "recallkeeper", "system"]
    assert profile.privileged_viewers() == frozenset({"owner", "recallkeeper"})
    assert profile.owner_attribution_names() == ()
    assert profile.entities == ()
    assert profile.owner_name == "the owner"


def test_a_missing_file_is_the_default(tmp_path: Path) -> None:
    assert load_profile(tmp_path / "nope.toml") == SiteProfile()


_FRESH = """
import json
from recallkeeper_mcp.bots import valid_ids
from recallkeeper_mcp.config import owner_name
from recallkeeper_mcp.entities import SEED
from recallkeeper_mcp.provenance import default_provenance, quotes_owner
from recallkeeper_mcp.sensitivity import PRIVILEGED_VIEWERS
from recallkeeper_mcp.server import server_instructions
from recallkeeper_mcp.setup_wizard import _ensure_database
from recallkeeper_mcp.site_profile import OWNER_ID
from recallkeeper_mcp.config import load_settings
import sqlite3
s = load_settings(); s.data_dir.mkdir(parents=True, exist_ok=True); _ensure_database(s)
conn = sqlite3.connect(s.db_path)
print(json.dumps({
    "ids": valid_ids(), "owner": owner_name(), "seed": sorted(SEED),
    "privileged": sorted(PRIVILEGED_VIEWERS), "instructions": server_instructions(),
    "quote": quotes_owner("Sam said the gate code changes monthly"),
    "owner_prov": default_provenance(OWNER_ID),
    "entities": [r[0] for r in conn.execute("SELECT id FROM entities ORDER BY id")],
}))
"""


def test_a_fresh_install_ships_no_owner_bots_or_entities(tmp_path: Path) -> None:
    out = _json(_run(_FRESH, tmp_path, None))
    assert out["ids"] == ["assistant", "owner", "recallkeeper", "system"]
    assert out["owner"] == "the owner"
    assert out["seed"] == [] and out["entities"] == []
    assert out["privileged"] == ["owner", "recallkeeper"]
    assert "the owner's AI agents" in out["instructions"]
    # No configured name, so no text is read as the owner speaking.
    assert out["quote"] is False
    assert out["owner_prov"] == "owner_words"


def test_a_profile_supplies_owner_bots_privilege_and_entities(tmp_path: Path) -> None:
    path = tmp_path / "profile.toml"
    path.write_text(EXAMPLE, encoding="utf-8")
    out = _json(_run(_FRESH, tmp_path, path))
    assert out["ids"] == ["assistant", "helper", "recallkeeper", "sam", "scout", "system"]
    assert out["owner"] == "Sam"
    assert out["privileged"] == ["helper", "recallkeeper", "sam"]
    assert "Sam's AI agents" in out["instructions"]
    assert out["quote"] is True
    assert out["owner_prov"] == "owner_words"
    # Seed entities are inserted when the entity tables are first created.
    assert out["entities"] == ["car"]


def test_owner_name_env_wins_over_the_profile(tmp_path: Path) -> None:
    path = tmp_path / "profile.toml"
    path.write_text(EXAMPLE, encoding="utf-8")
    code = "import json; from recallkeeper_mcp.config import owner_name; print(json.dumps({'n': owner_name()}))"
    assert _json(_run(code, tmp_path, path, ("RECALLKEEPER_OWNER_NAME", "Pat")))["n"] == "Pat"


def test_the_suite_runs_on_the_fixture_profile() -> None:
    assert site_profile.PROFILE.path == Path(__file__).parent / "fixtures" / "profile.toml"


# ------------------------------------------------------------------ parsing


def test_parse_reads_every_section() -> None:
    profile = parse_profile(tomllib.loads(EXAMPLE))
    assert (profile.owner_id, profile.owner_name, profile.owner_entity) == ("sam", "Sam", "sam")
    assert profile.registry()["sam"] == ("Sam", ("samantha", "boss", "owner"))
    assert profile.bots[0] == BotSpec("helper", "Helper", ("helper-bot",), True)
    assert profile.bots[1] == BotSpec("scout", "Scout", (), False)
    assert profile.entities == (EntitySpec("car", "The car", "thing", ("hatchback",), "The family car."),)
    assert profile.owner_attribution_names() == ("Sam",)


@pytest.mark.parametrize(
    ("text", "needle"),
    [
        ("[owner]\nnickname = 'x'", "unknown keys"),
        ("[settings]\nx = 1", "unknown keys"),
        ("[owner]\nid = 'Not A Slug'", "lowercase"),
        ("[owner]\nid = 'system'", "built-in"),
        ("[owner]\nname = ''", "non-empty"),
        ("[bots.recallkeeper]\nname = 'Mine'", "built-in"),
        ("[bots.helper]\nprivileged = 'yes'", "true or false"),
        ("[bots.helper]\naliases = 'one'", "list"),
        ("[bots.a]\nname = 'Twin'\n[bots.b]\nname = 'Twin'", "belongs to both"),
        ("[bots.a]\naliases = ['owner']", "belongs to both"),
        ("[entities.car]\ntype = 'vehicle'", "person, thing, org"),
        ("bots = 3", "table"),
    ],
)
def test_parse_rejects_what_it_does_not_understand(text: str, needle: str) -> None:
    with pytest.raises(ProfileError) as err:
        parse_profile(tomllib.loads(text))
    assert needle in str(err.value)


def test_a_broken_file_is_an_error_that_names_the_file(tmp_path: Path) -> None:
    path = tmp_path / "profile.toml"
    path.write_text("[owner\nname = ", encoding="utf-8")
    with pytest.raises(ProfileError) as err:
        load_profile(path)
    assert str(path) in str(err.value)
    path.write_text("[owner]\nid = 'system'\n", encoding="utf-8")
    with pytest.raises(ProfileError) as err:
        load_profile(path)
    assert str(path) in str(err.value) and "built-in" in str(err.value)


def test_a_broken_profile_stops_the_cli_with_one_sentence(tmp_path: Path) -> None:
    path = tmp_path / "profile.toml"
    path.write_text("[owner]\nid = 'system'\n", encoding="utf-8")
    proc = _run("from recallkeeper_mcp.entry import main; main()", tmp_path, path)
    assert proc.returncode == 2
    assert proc.stderr.startswith("recallkeeper: ")
    assert "Traceback" not in proc.stderr
    assert len(proc.stderr.strip().splitlines()) == 1


# ------------------------------------------------------------------ writing


def test_render_round_trips_including_awkward_text(tmp_path: Path) -> None:
    profile = parse_profile(tomllib.loads(EXAMPLE))
    profile = with_bot(profile, "quoter", 'Say "hi" \\ bye', ("q-bot",))
    path = tmp_path / "sub" / "profile.toml"
    write_profile(profile, path)
    assert load_profile(path) == profile
    if os.name != "nt":
        assert stat.S_IMODE(path.stat().st_mode) == 0o600


def test_with_bot_never_redefines_an_id_or_a_name() -> None:
    profile = parse_profile(tomllib.loads(EXAMPLE))
    for taken in ("helper", "sam", "system", "assistant"):
        with pytest.raises(ProfileError):
            with_bot(profile, taken)
    with pytest.raises(ProfileError):
        with_bot(profile, "second", "Helper")  # the display name is helper's
    with pytest.raises(ProfileError):
        with_bot(profile, "Bad Id")
    added = with_bot(profile, "abacus", "Abacus", privileged=True)
    assert "abacus" in added.privileged_viewers()
    assert "abacus" not in profile.privileged_viewers()


# ------------------------------------------------------------------ commands


def test_bot_add_writes_the_profile_beside_the_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    from recallkeeper_mcp import cli

    path = tmp_path / "data" / "profile.toml"
    monkeypatch.setenv("RECALLKEEPER_PROFILE", str(path))
    args = argparse.Namespace(id="scout", name="Scout", alias=["the-scout"], privileged=False)
    assert cli.cmd_bot_add(args) == 0
    assert load_profile(path).bots == (BotSpec("scout", "Scout", ("the-scout",), False),)
    assert cli.cmd_bot_add(args) == 2
    assert "already a bot id" in capsys.readouterr().err
    assert len(load_profile(path).bots) == 1


def test_init_creates_a_profile_once_and_never_rewrites_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    from recallkeeper_mcp import setup_wizard

    data = tmp_path / "data"
    monkeypatch.setenv("RECALLKEEPER_DATA_DIR", str(data))
    monkeypatch.setenv("RECALLKEEPER_PROFILE", str(data / "profile.toml"))
    assert setup_wizard.run_init("claude", owner_name="Sam") == 0
    out = capsys.readouterr().out
    assert 'source_bot "claude"' in out
    first = load_profile(data / "profile.toml")
    assert first.owner_name == "Sam"
    assert [b.slug for b in first.bots] == ["claude"]

    text = (data / "profile.toml").read_text(encoding="utf-8")
    assert setup_wizard.run_init("cursor", owner_name="Somebody Else") == 0
    assert (data / "profile.toml").read_text(encoding="utf-8") == text
    assert "already present" in capsys.readouterr().out


def test_profile_command_prints_ids_but_no_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    from recallkeeper_mcp import cli

    path = tmp_path / "profile.toml"
    path.write_text(EXAMPLE, encoding="utf-8")
    monkeypatch.setenv("RECALLKEEPER_PROFILE", str(path))
    assert cli.cmd_profile(argparse.Namespace()) == 0
    out = capsys.readouterr().out
    assert "owner id: sam" in out and "helper" in out
    for private in ("Samantha", "samantha", "hatchback", "The family car"):
        assert private not in out


def test_bots_tool_listing_marks_privileged_ids() -> None:
    from recallkeeper_mcp.bots import registry_listing
    from recallkeeper_mcp.sensitivity import PRIVILEGED_VIEWERS

    listing = {row["id"]: row for row in registry_listing()}
    assert {i for i, row in listing.items() if row["privileged"]} == set(PRIVILEGED_VIEWERS)
    assert set(listing["system"]) == {"id", "name", "aliases", "privileged"}


def test_rows_from_unregistered_authors_are_counted_and_reported(
    store, tmp_data: Path, monkeypatch: pytest.MonkeyPatch, capsys, caplog
) -> None:
    """An upgraded database whose profile is not in place yet: say so instead of failing quietly."""
    from recallkeeper_mcp import cli
    from recallkeeper_mcp.server import _warn_unregistered_authors

    store.remember("The bins go out on Thursday", "fact", "juno")
    assert store.unregistered_author_count() == 0
    with store._write_transaction():
        store._conn.execute("UPDATE memories SET source_bot = 'retired-bot'")
    assert store.unregistered_author_count() == 1

    with caplog.at_level("WARNING"):
        _warn_unregistered_authors(store)
    assert "1 author id(s)" in caplog.text and "bot-add" in caplog.text
    assert "retired-bot" not in caplog.text

    assert cli.cmd_profile(argparse.Namespace()) == 0
    assert "authors in the database with no bot id: retired-bot" in capsys.readouterr().out


# ------------------------------------------------------------------ old provenance spelling

_COMPAT = EXAMPLE + """
[compat]
owner_words_aliases = ["sam_words"]
"""

_COMPAT_CODE = """
import json
from recallkeeper_mcp.client_policy import _parse_policy_body
from recallkeeper_mcp.provenance import decide_kind, normalize_provenance
from recallkeeper_mcp.policy_enforcement import strip_owner_words_if_needed
allowed = _parse_policy_body("c", {"allowed_bots": ["helper"], "sam_words": True})
denied = _parse_policy_body("d", {"allowed_bots": ["helper"]})
both = _parse_policy_body("e", {"allowed_bots": ["helper"], "sam_words": True, "owner_words": False}) if False else None
try:
    decide_kind("rule", "pat_words", "chat:1", "helper"); other = "accepted"
except ValueError:
    other = "rejected"
print(json.dumps({
    "norm": normalize_provenance("sam_words"),
    "kind": decide_kind("rule", "sam_words", "chat:1", "helper").provenance,
    "policy": allowed.owner_words,
    "stripped": strip_owner_words_if_needed(denied, "sam_words", "helper"),
    "kept": strip_owner_words_if_needed(allowed, "sam_words", "helper"),
    "other": other,
}))
"""


def test_an_upgraded_install_can_keep_reading_its_old_spelling(tmp_path: Path) -> None:
    path = tmp_path / "profile.toml"
    path.write_text(_COMPAT, encoding="utf-8")
    out = _json(_run(_COMPAT_CODE, tmp_path, path))
    assert out["norm"] == "owner_words"
    assert out["kind"] == "owner_words"
    assert out["policy"] is True
    # The alias carries no extra right: a client without owner_words is still downgraded.
    assert out["stripped"] == "bot_inferred"
    assert out["kept"] == "owner_words"
    assert out["other"] == "rejected"


def test_no_old_spelling_is_built_in() -> None:
    from recallkeeper_mcp.client_policy import _parse_policy_body
    from recallkeeper_mcp.provenance import PROVENANCES, decide_kind, normalize_provenance

    assert SiteProfile().owner_words_aliases == ()
    assert site_profile.PROFILE.owner_words_aliases == ()
    assert PROVENANCES == ("owner_words", "bot_inferred", "imported")
    assert normalize_provenance("sam_words") == "sam_words"
    with pytest.raises(ValueError):
        decide_kind("rule", "sam_words", "chat:1", "juno")
    with pytest.raises(ValueError, match="Unknown policy fields"):
        _parse_policy_body("c", {"allowed_bots": ["juno"], "sam_words": True})


def test_compat_aliases_round_trip_and_reject_current_values(tmp_path: Path) -> None:
    profile = parse_profile(tomllib.loads(_COMPAT))
    assert profile.owner_words_aliases == ("sam_words",)
    write_profile(profile, tmp_path / "p.toml")
    assert load_profile(tmp_path / "p.toml") == profile
    with pytest.raises(ProfileError, match="current provenance value"):
        parse_profile(tomllib.loads('[compat]\nowner_words_aliases = ["imported"]'))
