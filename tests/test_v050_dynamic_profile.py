"""Tests for v0.5.0 dynamic profile hot-reload, search keep_words, and custom DLP."""

from __future__ import annotations

import threading
import tomllib
from pathlib import Path

import pytest

from recallkeeper_mcp import bots, site_profile
from recallkeeper_mcp.secrets_guard import SecretFound, check_no_secrets, find_secret
from recallkeeper_mcp.site_profile import (
    ProfileError,
    current_profile,
    load_profile,
    parse_profile,
    reload_profile,
    write_profile,
)
from recallkeeper_mcp.store_fts import _floor_words


@pytest.fixture
def restore_profile() -> object:
    original = site_profile.PROFILE.path
    assert original is not None
    try:
        yield original
    finally:
        reload_profile(original, force=True)


def test_parse_search_keep_words_and_dlp_patterns_round_trip(tmp_path: Path) -> None:
    toml_text = r"""
[owner]
id = "owner"
name = "Alex"

[bots.beacon]
name = "Beacon"
aliases = ["lantern"]

[search]
keep_words = ["beacon", "lantern", "beacon"]

[[dlp.patterns]]
label = "internal badge"
regex = '\bBADGE-[0-9]{6}\b'
"""
    profile = parse_profile(tomllib.loads(toml_text))
    assert profile.keep_words == ("beacon", "lantern")
    assert len(profile.dlp_patterns) == 1
    assert profile.dlp_patterns[0][0] == "internal badge"
    assert profile.dlp_patterns[0][1].pattern == r"\bBADGE-[0-9]{6}\b"

    out = tmp_path / "profile.toml"
    write_profile(profile, out)
    reloaded = load_profile(out)
    assert reloaded == profile


@pytest.mark.parametrize(
    ("toml_text", "needle"),
    [
        ("search = 'nope'", "[search] must be a table"),
        ("[search]\nunknown = 1", "unknown keys"),
        ("[search]\nkeep_words = 'word'", "list of lowercase"),
        ("[search]\nkeep_words = [123]", "lowercase word tokens"),
        ("[search]\nkeep_words = ['']", "lowercase word tokens"),
        ("[search]\nkeep_words = ['two words']", "lowercase word tokens"),
        ("[search]\nkeep_words = ['Upper']", "lowercase word tokens"),
        ("[search]\nkeep_words = ['hyphens-bad']", "lowercase word tokens"),
        ("dlp = 1", "[dlp] must be a table"),
        ("[dlp]\nextra = true", "unknown keys"),
        ("[dlp]\npatterns = 'bad'", "list of tables"),
        ("[dlp]\npatterns = ['not-a-table']", "must be a table"),
        ("[[dlp.patterns]]\nregex = 'abc[0-9]+'", "label must be a non-empty"),
        ("[[dlp.patterns]]\nlabel = '   '\nregex = 'abc[0-9]+'", "label must be a non-empty"),
        ("[[dlp.patterns]]\nlabel = 'bad'\nregex = ''", "regex must be a non-empty"),
        ("[[dlp.patterns]]\nlabel = 'bad'\nregex = '[unclosed'", "not a valid regex"),
        ("[[dlp.patterns]]\nlabel = 'bad'\nregex = 'a*'", "must not match an empty string"),
        ("[[dlp.patterns]]\nlabel = 'bad'\nregex = '^$'", "must not match an empty string"),
        ("[[dlp.patterns]]\nlabel = 'bad'\nregex = 'foo'\nextra = 1", "unknown keys"),
    ],
)
def test_parse_rejects_invalid_search_and_dlp(toml_text: str, needle: str) -> None:
    with pytest.raises(ProfileError) as exc:
        parse_profile(tomllib.loads(toml_text))
    assert needle in str(exc.value)


def test_hot_reload_updates_registry_keep_words_and_dlp(tmp_path: Path, restore_profile: Path) -> None:
    del restore_profile
    profile_file = tmp_path / "profile.toml"
    reg_ref = bots.REGISTRY

    # Initial profile: custom bot "quartz" is filtered as a bot-name word.
    profile_file.write_text(
        """
[owner]
id = "owner"
name = "Alex"

[bots.quartz]
name = "Quartz"
aliases = ["quartz-helper"]
""",
        encoding="utf-8",
    )
    loaded = reload_profile(profile_file, force=True)
    assert current_profile() is loaded
    assert "quartz" in reg_ref
    assert bots.canonical_bot("quartz-helper") == "quartz"
    assert "quartz" not in _floor_words("Check quartz shipment")
    assert find_secret("Ticket ACME-987654 assigned") is None

    # Rewrite with a new bot, keep_words, and a custom DLP pattern.
    # Also verify a built-in prefix check remains active when split synthetically.
    profile_file.write_text(
        """
[owner]
id = "owner"
name = "Alex"

[bots.quartz]
name = "Quartz"
aliases = ["quartz-helper"]

[bots.cobalt]
name = "Cobalt"
privileged = true

[search]
keep_words = ["quartz"]

[[dlp.patterns]]
label = "acme ticket token"
regex = "ACME-[0-9]{6}"
""",
        encoding="utf-8",
    )
    reloaded = reload_profile(profile_file, force=True)
    assert current_profile() is reloaded
    # Existing REGISTRY reference observes the newly added bot in place.
    assert "cobalt" in reg_ref
    assert bots.canonical_bot("Cobalt") == "cobalt"
    assert "cobalt" in [item["id"] for item in bots.registry_listing() if item["privileged"]]
    # Custom keep_words immediately keeps "quartz" as a real keyword while "cobalt" stays dropped.
    assert "quartz" in _floor_words("Check quartz shipment")
    assert "cobalt" not in _floor_words("Check cobalt shipment")
    # Custom DLP pattern returns label only and never echoes the matched value.
    sample = "ACME-987654"
    assert find_secret(f"Stored {sample}") == "acme ticket token"
    with pytest.raises(SecretFound) as err:
        check_no_secrets(f"Stored {sample}")
    assert "acme ticket token" in str(err.value)
    assert sample not in str(err.value)
    # Built-in token rule still fires alongside custom DLP.
    built_in = "sk_" + "live_" + "a1b2c3d4e5f6g7h8i9j0k1l2"
    assert find_secret(built_in) == "API key"

    # Broken reload preserves the last good profile, registry, keep_words, and DLP.
    profile_file.write_text("[[dlp.patterns]]\nlabel = 'oops'\nregex = '[broken'\n", encoding="utf-8")
    with pytest.raises(ProfileError):
        reload_profile(profile_file, force=True)
    assert current_profile() is reloaded
    assert "cobalt" in reg_ref
    assert "quartz" in _floor_words("Check quartz shipment")
    assert find_secret(f"Stored {sample}") == "acme ticket token"

    # Missing/unlinked file while a profile is active raises ProfileError and keeps last good state.
    profile_file.unlink()
    for use_force in (False, True):
        with pytest.raises(ProfileError, match="missing"):
            reload_profile(profile_file, force=use_force)
        assert current_profile() is reloaded
        assert "cobalt" in reg_ref
        assert "quartz" in _floor_words("Check quartz shipment")
        assert find_secret(f"Stored {sample}") == "acme ticket token"


def test_reload_profile_stat_gate_and_thread_safety(tmp_path: Path, restore_profile: Path) -> None:
    del restore_profile
    profile_file = tmp_path / "profile.toml"
    profile_file.write_text(
        """
[owner]
id = "owner"
name = "Alex"

[bots.alpha]
name = "Alpha"
""",
        encoding="utf-8",
    )
    first = reload_profile(profile_file, force=True)
    # Without force and unchanged stat, returns the exact cached instance.
    assert reload_profile(profile_file) is first
    # Changing content/size triggers an automatic reload without force=True.
    profile_file.write_text(
        """
[owner]
id = "owner"
name = "Alex"

[bots.alpha]
name = "Alpha"

[bots.gamma]
name = "Gamma"
""",
        encoding="utf-8",
    )
    second = reload_profile(profile_file)
    assert second is not first
    assert "gamma" in bots.REGISTRY

    # Concurrent readers never see an empty REGISTRY during repeated reloads.
    profile_b = tmp_path / "profile_b.toml"
    profile_b.write_text(
        """
[owner]
id = "owner"
name = "Alex"

[bots.beta]
name = "Beta"
""",
        encoding="utf-8",
    )
    stop = threading.Event()
    errors: list[Exception] = []

    def reader() -> None:
        while not stop.is_set():
            try:
                ids = bots.valid_ids()
                if not ids or "system" not in ids:
                    errors.append(AssertionError(f"unexpected registry state: {ids}"))
                    return
                _ = current_profile().registry()
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)
                return

    thread = threading.Thread(target=reader)
    thread.start()
    try:
        for i in range(25):
            reload_profile(profile_b if i % 2 else profile_file, force=True)
    finally:
        stop.set()
        thread.join(timeout=5)
    assert not errors


@pytest.mark.parametrize(
    "text",
    [
        "secret: " + "pass" + "word: " + "MySecret" + "Value123!",
        "token: " + "pin: 4829",
        "api_key=" + "pw=" + "Xy9!abc",
        "note: " + "secret is " + "pass" + "word: " + "AlphaBeta99!",
        "client_secret: " + "passcode is 77412",
    ],
)
def test_secrets_guard_catches_overlapping_keywords(text: str) -> None:
    assert find_secret(text) == "password, PIN or token"


@pytest.mark.parametrize(
    "text",
    [
        "my secret: password is in the password manager",
        "secret: password: none",
        "token: pin: rotated monthly",
        "api_key: password: see vault entry",
        "the pin is stored in the safe",
    ],
)
def test_secrets_guard_overlapping_keywords_no_false_positives(text: str) -> None:
    assert find_secret(text) is None
