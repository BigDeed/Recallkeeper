"""Tests for scripts/install-launchd.sh and macOS launchd plist templates."""

from __future__ import annotations

import os
import plistlib
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="POSIX bash script test")

REPO = Path(__file__).resolve().parent.parent
INSTALL_LAUNCHD = REPO / "scripts" / "install-launchd.sh"
TEMPLATES = REPO / "scripts" / "launchd"
PLACEHOLDER = re.compile(r"@[A-Z][A-Z_]*@")

EXPECTED = {
    "com.recallkeeper.mcp.plist",
    "com.recallkeeper.backup.plist",
    "com.recallkeeper.ingest.plist",
    "com.recallkeeper.audit.plist",
}


def test_render_launchd_plists_handles_spaces_and_special_chars(tmp_path: Path) -> None:
    home = tmp_path / "home"
    home.mkdir()
    data = home / "Library" / "Application Support" / "Recallkeeper & Notes"
    out = tmp_path / "rendered"
    env = {
        "PATH": os.environ["PATH"],
        "HOME": str(home),
        "RECALLKEEPER_DATA_DIR": str(data),
        "RECALLKEEPER_HOST": "127.0.0.1",
        "RECALLKEEPER_PORT": "47840",
    }
    r = subprocess.run(
        ["bash", str(INSTALL_LAUNCHD), "--render-only", str(out)],
        env=env, capture_output=True, text=True, timeout=60,
    )
    assert r.returncode == 0, r.stderr
    assert {p.name for p in out.iterdir()} == EXPECTED
    assert list(home.iterdir()) == [], "render-only must have no side effects under HOME"

    for script_or_tpl in [INSTALL_LAUNCHD, *TEMPLATES.iterdir()]:
        text = script_or_tpl.read_text(encoding="utf-8")
        assert "\u2014" not in text and "\u2013" not in text, script_or_tpl.name

    for path in sorted(out.iterdir()):
        raw = path.read_text(encoding="utf-8")
        assert not PLACEHOLDER.search(raw), (path.name, PLACEHOLDER.findall(raw))
        parsed = plistlib.loads(path.read_bytes())
        assert parsed["EnvironmentVariables"]["RECALLKEEPER_DATA_DIR"] == str(data)
        assert parsed["EnvironmentVariables"]["RECALLKEEPER_TOKEN_FILE"] == str(data / "token")
        assert parsed["WorkingDirectory"] == str(REPO.resolve())
        if shutil.which("plutil"):
            lint = subprocess.run(["plutil", "-lint", str(path)], capture_output=True, text=True)
            assert lint.returncode == 0, lint.stdout + lint.stderr

    mcp = plistlib.loads((out / "com.recallkeeper.mcp.plist").read_bytes())
    assert mcp["Label"] == "com.recallkeeper.mcp"
    assert mcp["RunAtLoad"] is True
    assert mcp["EnvironmentVariables"]["FASTEMBED_CACHE_PATH"] == str(data / "fastembed_cache")
    assert mcp["EnvironmentVariables"]["RECALLKEEPER_PORT"] == "47840"
