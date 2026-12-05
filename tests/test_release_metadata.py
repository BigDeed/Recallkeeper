"""Release metadata has to be true, because strangers install from it.

The declared `mcp>=1.8.0` floor was wrong: `mcp.server.transport_security`, which `server.py`
imports, does not exist before 1.10.0, so anyone installing with an older mcp got an
ImportError at startup. A pin is a promise to a user who cannot see the code.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PYPROJECT = ROOT / "pyproject.toml"


def _project() -> dict:
    return tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))["project"]


def test_the_installed_version_matches_pyproject() -> None:
    """`/health` reports `__version__`; a mismatch makes bug reports untrustworthy."""
    from recallkeeper_mcp import __version__

    assert _project()["version"] == __version__


def test_the_mcp_floor_is_at_least_1_10() -> None:
    """`transport_security` does not exist in mcp 1.9.x, so a lower floor cannot import."""
    deps = _project()["dependencies"]
    spec = next(d for d in deps if d.startswith("mcp"))
    floor = re.search(r">=(\d+)\.(\d+)", spec)
    assert floor, spec
    major, minor = int(floor.group(1)), int(floor.group(2))
    assert (major, minor) >= (1, 10), (
        f"mcp floor is {major}.{minor}; server.py imports mcp.server.transport_security, "
        "which first appears in 1.10.0"
    )


def test_the_mcp_cap_stays_below_2() -> None:
    """mcp 2.x renames FastMCP to MCPServer and moves transport kwargs; not migrated yet."""
    spec = next(d for d in _project()["dependencies"] if d.startswith("mcp"))
    assert "<2" in spec


def test_project_metadata_is_release_shaped() -> None:
    project = _project()
    # A description of one owner's setup is not a product description.
    assert "personal AI bots" not in project["description"]
    assert len(project["description"]) > 40
    assert project["readme"] == "README.md"
    assert project["urls"]["Repository"].startswith("https://")


def test_the_console_script_is_unchanged() -> None:
    """Clients and docs use `recallkeeper`; renaming it would break every install."""
    scripts = _project()["scripts"]
    assert scripts["recallkeeper"] == "recallkeeper_mcp.entry:main"
    # The stdio server on its own, for a client's one-word "command" setting.
    assert scripts["recallkeeper-mcp"] == "recallkeeper_mcp.entry:main_stdio"


def test_the_description_names_no_single_owner_setup() -> None:
    description = _project()["description"]
    assert "MCP" in description
    assert "your Grok Bot" not in description


def test_python_floor_matches_the_linters() -> None:
    data = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))
    assert data["project"]["requires-python"] == ">=3.11"
    assert data["tool"]["ruff"]["target-version"] == "py311"


def test_the_license_is_declared_and_present() -> None:
    """A public repo with no licence is legally all-rights-reserved: nobody may use it."""
    project = _project()
    assert project["license"] == "Apache-2.0"
    assert "LICENSE" in project["license-files"]
    text = (ROOT / "LICENSE").read_text(encoding="utf-8")
    assert "Apache License" in text and "Version 2.0" in text
    # The full terms, not just the header: 9 numbered sections plus the appendix.
    assert "END OF TERMS AND CONDITIONS" in text
    assert text.count("\n   9. Accepting Warranty") == 1


def test_the_wheel_carries_the_license() -> None:
    """The licence travels with the artifact, not just the repository."""
    import zipfile

    import pytest as _pytest

    wheels = sorted((ROOT / "dist").glob("*.whl")) if (ROOT / "dist").is_dir() else []
    if not wheels:
        _pytest.skip("no built wheel; the release job builds one")
    names = zipfile.ZipFile(wheels[-1]).namelist()
    assert any(n.endswith("LICENSE") for n in names), names
