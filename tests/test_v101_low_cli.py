"""Regression tests for v1.0.1 Wave 3 CLI, ops, repo_sync, and packaging fixes (L02, L05-L08)."""

from __future__ import annotations

import errno
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml  # type: ignore[import-untyped]

from recallkeeper_mcp import __version__, cli, repo_sync

ROOT = Path(__file__).resolve().parent.parent


def _run_cli(monkeypatch: pytest.MonkeyPatch, *argv: str) -> int:
    monkeypatch.setattr(sys, "argv", ["recallkeeper", *argv])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert isinstance(exc.value.code, int)
    return exc.value.code


def test_l02_sync_repo_init_schema_flag_and_action_separator(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    data_dir = tmp_path / "pg_data"
    data_dir.mkdir(parents=True, exist_ok=True)
    repo = tmp_path / "repo"
    repo.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("RECALLKEEPER_DATA_DIR", str(data_dir))
    monkeypatch.setenv("RECALLKEEPER_DATABASE_URL", "postgresql://rk:pw@127.0.0.1:5432/rk")

    seen_migrate: list[bool] = []

    class _FakePg:
        db_path = None

        def close(self) -> None:
            pass

    def _fake_open(_settings: Any, _emb: Any, *, allow_create: bool = True, migrate: bool = True) -> Any:
        del allow_create
        seen_migrate.append(migrate)
        return _FakePg()

    import recallkeeper_mcp.storage_backend as storage_backend

    monkeypatch.setattr(storage_backend, "open_storage_backend", _fake_open)
    monkeypatch.setattr(
        repo_sync,
        "sync_repo",
        lambda *_a, **_kw: {
            "repo": str(repo),
            "files_scanned": 0,
            "imported": 0,
            "superseded": 0,
            "retired": 0,
            "skipped": 0,
            "secrets_blocked": 0,
            "errors": [],
            "conflicts": [],
        },
    )

    assert _run_cli(monkeypatch, "sync-repo", "--dry-run", "--json", "--", str(repo)) == 0
    _ = capsys.readouterr()
    assert _run_cli(monkeypatch, "sync-repo", "--init-schema", "--dry-run", "--json", "--", str(repo)) == 0
    _ = capsys.readouterr()
    assert seen_migrate == [False, True]

    action = yaml.safe_load((ROOT / "action.yml").read_text(encoding="utf-8"))
    assert action["inputs"]["init-schema"]["default"] == "false"
    sync_step = action["runs"]["steps"][2]
    assert sync_step["env"]["INPUT_INIT_SCHEMA"] == "${{ inputs.init-schema }}"
    run_script = str(sync_step["run"])
    assert "${{" not in run_script
    assert 'args+=("--" "$INPUT_REPO_PATH")' in run_script
    assert 'args+=("--init-schema")' in run_script

    if sys.platform != "win32" and shutil.which("bash") is not None:
        bin_dir = tmp_path / "bin"
        bin_dir.mkdir(parents=True, exist_ok=True)
        fake = bin_dir / "recallkeeper"
        fake.write_text('#!/bin/bash\nprintf "%s\\n" "$*"\n', encoding="utf-8")
        fake.chmod(0o755)
        gh_out = tmp_path / "gh_out"
        gh_out.write_text("", encoding="utf-8")
        env = {
            "PATH": str(bin_dir) + ":/usr/bin:/bin",
            "GITHUB_OUTPUT": str(gh_out),
            "INPUT_REPO_PATH": "-weird-repo",
            "INPUT_PROJECT": "alpha",
            "INPUT_TEAM": "",
            "INPUT_APPROVE_DECISIONS": "false",
            "INPUT_DRY_RUN": "true",
            "INPUT_CHECK_CONFLICTS": "false",
            "INPUT_INIT_SCHEMA": "true",
            "INPUT_DATABASE_URL": "",
            "INPUT_PROFILE_PATH": "",
        }
        proc = subprocess.run(["bash", "-c", run_script], env=env, capture_output=True, text=True)
        assert proc.returncode == 0, proc.stderr
        assert "--init-schema -- -weird-repo" in proc.stdout

    assert "init-schema" in (ROOT / "docs" / "enterprise.md").read_text(encoding="utf-8")


def test_l05_l06_backup_exclusive_prune_and_install_ipv6(tmp_path: Path) -> None:
    backup_text = (ROOT / "scripts" / "backup.sh").read_text(encoding="utf-8")
    assert "exec 9>&-" in backup_text
    assert "flock_fd -x -w 5 9" in backup_text
    idx_release = backup_text.index("exec 9>&-")
    idx_excl = backup_text.index("flock_fd -x -w 5 9")
    idx_prune = backup_text.index('prune_rows "${DB}"')
    assert idx_release < idx_excl < idx_prune

    if sys.platform == "win32" or shutil.which("bash") is None:
        return
    assert subprocess.run(["bash", "-n", str(ROOT / "scripts" / "backup.sh")], capture_output=True).returncode == 0
    assert subprocess.run(["bash", "-n", str(ROOT / "scripts" / "install.sh")], capture_output=True).returncode == 0

    data_dir = tmp_path / "inst_data"
    out_dir = tmp_path / "units"
    env = dict(
        os.environ,
        RECALLKEEPER_HOST="[::1]",
        RECALLKEEPER_DATA_DIR=str(data_dir),
        RECALLKEEPER_TOKEN_FILE=str(data_dir / "token"),
        RECALLKEEPER_SITE_ENV=str(tmp_path / "site.env"),
    )
    proc = subprocess.run(
        ["bash", str(ROOT / "scripts" / "install.sh"), "--render-only", str(out_dir)],
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    svc = (out_dir / "recallkeeper-mcp.service").read_text(encoding="utf-8")
    assert "RECALLKEEPER_HOST=[::1]" in svc


def test_l07_repo_sync_frontmatter_whitespace_and_dir_fd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    meta, body = repo_sync._strip_frontmatter("---  \t\nstatus: accepted\n---\t \nBody\n")
    assert meta == {"status": "accepted"}
    assert body == "Body\n"

    meta_empty, body_empty = repo_sync._strip_frontmatter("---   \n---\nBody\n")
    assert meta_empty == {}
    assert body_empty == "Body\n"

    if (
        os.name != "nt"
        and hasattr(os, "O_NOFOLLOW")
        and hasattr(os, "O_DIRECTORY")
        and os.open in os.supports_dir_fd
    ):
        repo = tmp_path / "repo"
        sub = repo / "docs" / "adr"
        sub.mkdir(parents=True, exist_ok=True)
        target = sub / "0001-a.md"
        target.write_text("# A\n", encoding="utf-8")

        text, err = repo_sync._read_safe_utf8(repo, repo.resolve(), target)
        assert err is None and text == "# A\n"

        real_open = os.open

        def _eloop_on_dir(path: Any, flags: int, *args: Any, **kwargs: Any) -> int:
            if path == "adr" and "dir_fd" in kwargs:
                raise OSError(errno.ELOOP, "Too many levels of symbolic links")
            return real_open(path, flags, *args, **kwargs)

        monkeypatch.setattr(repo_sync.os, "open", _eloop_on_dir)
        text2, err2 = repo_sync._read_safe_utf8(repo, repo.resolve(), target)
        assert text2 is None and err2 == "symlink_rejected"


def test_l08_compose_issue_token_helm_and_dashes() -> None:
    compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    image = str(compose["services"]["recallkeeper"]["image"])
    assert "0.5.0" not in image
    assert image.endswith(f":{__version__}")

    issue_sh = (ROOT / "scripts" / "issue-token.sh").read_text(encoding="utf-8")
    for tier in ("internal", "confidential", "restricted", "medical", "id"):
        assert tier in issue_sh
    assert "--principal" in issue_sh and "--team" in issue_sh and "--role" in issue_sh

    dep = (ROOT / "deploy" / "helm" / "recallkeeper" / "templates" / "deployment.yaml").read_text(encoding="utf-8")
    assert '{{- if not (hasKey (.Values.env | default dict) "RECALLKEEPER_DATABASE_URL") }}' in dep
    from tests.test_v050_packaging_ops import _render_helm_template

    rendered_default = yaml.safe_load(_render_helm_template(dep, postgres_enabled=True))
    names_default = [e["name"] for e in rendered_default["spec"]["template"]["spec"]["containers"][0]["env"]]
    assert "RECALLKEEPER_DATABASE_URL" in names_default
    rendered_override = yaml.safe_load(
        _render_helm_template(dep, postgres_enabled=True, env={"RECALLKEEPER_DATABASE_URL": "override"})
    )
    env_override = rendered_override["spec"]["template"]["spec"]["containers"][0]["env"] or []
    assert all(e["name"] != "RECALLKEEPER_DATABASE_URL" for e in env_override)

    for path in (
        ROOT / "action.yml",
        ROOT / "src" / "recallkeeper_mcp" / "cli.py",
        ROOT / "src" / "recallkeeper_mcp" / "repo_sync.py",
        ROOT / "scripts" / "backup.sh",
        ROOT / "scripts" / "install.sh",
        ROOT / "scripts" / "issue-token.sh",
        ROOT / "docker-compose.yml",
        ROOT / "deploy" / "helm" / "recallkeeper" / "templates" / "deployment.yaml",
        ROOT / "docs" / "enterprise.md",
        ROOT / "tests" / "test_v050_packaging_ops.py",
        Path(__file__),
    ):
        txt = path.read_text(encoding="utf-8")
        assert "\u2014" not in txt and "\u2013" not in txt, path

    assert json.dumps({"ok": True})
