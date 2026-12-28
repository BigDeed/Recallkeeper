"""Tests for scripts/install.sh (unit rendering, site env seeding) and scripts/fix-perms.sh.

Temp dirs only. install.sh runs with HOME pointed at a temp dir, and with stub
`systemctl` and `uv` programs first on PATH, so nothing live is touched.
"""
from __future__ import annotations

import http.server
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import threading
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="POSIX bash script test")

REPO = Path(__file__).resolve().parent.parent
INSTALL = REPO / "scripts" / "install.sh"
FIX_PERMS = REPO / "scripts" / "fix-perms.sh"
TEMPLATES = REPO / "scripts" / "systemd"
REPO_REAL = str(REPO.resolve())

UNIT_NAMES = {
    "recallkeeper-mcp.service",
    "recallkeeper-backup.service",
    "recallkeeper-backup.timer",
    "recallkeeper-ingest.service",
    "recallkeeper-ingest.timer",
    "recallkeeper-audit.service",
    "recallkeeper-audit.timer",
    "recallkeeper-healthcheck.service",
    "recallkeeper-healthcheck.timer",
    "recallkeeper-notify@.service",
}
NOTIFY = "recallkeeper-notify@.service"

SANDBOX = {
    "PrivateUsers": "yes",
    "NoNewPrivileges": "yes",
    "PrivateTmp": "yes",
    "ProtectSystem": "strict",
    "ProtectHome": "tmpfs",
    "RestrictAddressFamilies": "AF_INET AF_INET6 AF_UNIX",
    "RestrictNamespaces": "yes",
    "LockPersonality": "yes",
    "RestrictRealtime": "yes",
    "RestrictSUIDSGID": "yes",
    "SystemCallArchitectures": "native",
    "TasksMax": "256",
}
STRICT = {
    "SystemCallFilter": "@system-service",
    "ProtectKernelTunables": "yes",
    "ProtectKernelModules": "yes",
    "ProtectKernelLogs": "yes",
    "ProtectControlGroups": "yes",
    "ProtectClock": "yes",
    "ProtectHostname": "yes",
    "ProtectProc": "invisible",
    "PrivateDevices": "yes",
}
# Docker (the user is often in the docker group), the user's screen sessions (a shell outside the
# sandbox), the system D-Bus, CUPS admin, keyboards and logs.
INACCESSIBLE = [
    "-/run/docker.sock -/var/run/docker.sock",
    "-/run/screen -/run/dbus/system_bus_socket -/run/cups -/dev/input -/var/log",
]
PLACEHOLDER = re.compile(r"@[A-Z][A-Z_]*@")

SYSTEMCTL_STUB = r"""#!/usr/bin/env bash
# Test stub: records every call; `show <unit>` prints $STUB_DIR/show-<unit> if present.
printf '%s\n' "$*" >> "${STUB_DIR}/calls.log"
if [[ " $* " == *" show "* ]]; then
  for a in "$@"; do
    if [[ -f "${STUB_DIR}/show-${a}" ]]; then cat "${STUB_DIR}/show-${a}"; exit 0; fi
  done
  echo "Environment="
fi
exit 0
"""

UV_STUB = r"""#!/usr/bin/env bash
# Test stub: records every call; fails offline syncs when $STUB_DIR/uv-offline-fails exists.
printf 'uv %s\n' "$*" >> "${STUB_DIR}/calls.log"
if [[ -f "${STUB_DIR}/uv-offline-fails" && " $* " == *" --offline "* ]]; then exit 1; fi
exit 0
"""


def parse_unit(text: str) -> dict[str, dict[str, list[str]]]:
    """Section -> key -> values, in file order (comments and blank lines dropped)."""
    out: dict[str, dict[str, list[str]]] = {}
    section = ""
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line[0] in "#;":
            continue
        if line.startswith("[") and line.endswith("]"):
            section = line[1:-1]
            out.setdefault(section, {})
            continue
        key, _, value = line.partition("=")
        out.setdefault(section, {}).setdefault(key.strip(), []).append(value.strip())
    return out


def make_stubs(tmp: Path) -> Path:
    stubs = tmp / "stubs"
    stubs.mkdir(exist_ok=True)
    for name, body in (("systemctl", SYSTEMCTL_STUB), ("uv", UV_STUB)):
        p = stubs / name
        p.write_text(body)
        p.chmod(0o755)
    return stubs


def base_env(tmp: Path, home: Path) -> dict[str, str]:
    stubs = make_stubs(tmp)
    env = {
        "PATH": f"{stubs}:/usr/local/bin:/usr/bin:/bin",
        "HOME": str(home),
        "LC_ALL": "C",
        "STUB_DIR": str(stubs),
        # Even a real systemctl --user could not reach a user manager with these.
        "XDG_RUNTIME_DIR": str(tmp / "no-runtime-dir"),
        "DBUS_SESSION_BUS_ADDRESS": "unix:path=/nonexistent/bus",
    }
    assert shutil.which("systemctl", path=env["PATH"]) == str(stubs / "systemctl")
    assert shutil.which("uv", path=env["PATH"]) == str(stubs / "uv")
    return env


def render(tmp: Path, env_extra: dict[str, str] | None = None, args: tuple[str, ...] = (),
           name: str = "rendered", check: bool = True) -> tuple[Path, subprocess.CompletedProcess]:
    home = tmp / "home"
    home.mkdir(exist_ok=True)
    env = base_env(tmp, home)
    env.update(env_extra or {})
    out = tmp / name
    r = subprocess.run(
        ["bash", str(INSTALL), *args, "--render-only", str(out)],
        env=env, capture_output=True, text=True, timeout=120,
    )
    if check:
        assert r.returncode == 0, r.stderr
    return out, r


def units(out: Path) -> dict[str, dict[str, dict[str, list[str]]]]:
    return {p.name: parse_unit(p.read_text()) for p in sorted(out.iterdir())}


def data_dir(tmp: Path) -> str:
    return str(tmp / "home" / ".local" / "share" / "recallkeeper-mcp")


def site_env(tmp: Path) -> str:
    return str(tmp / "home" / ".config" / "recallkeeper-mcp" / "env")


def test_render_only_writes_every_unit_without_placeholders(tmp_path):
    out, _ = render(tmp_path)
    names = {p.name for p in out.iterdir()}
    assert names == UNIT_NAMES
    templates = {p.name for p in TEMPLATES.glob("recallkeeper-*.service")} | {
        p.name for p in TEMPLATES.glob("recallkeeper-*.timer")
    }
    assert templates == UNIT_NAMES
    for p in out.iterdir():
        text = p.read_text()
        assert not PLACEHOLDER.search(text), (p.name, PLACEHOLDER.findall(text))
    for p in [INSTALL, FIX_PERMS, *TEMPLATES.iterdir()]:
        assert "—" not in p.read_text(), f"em dash in {p.name}"


def test_every_service_has_sandbox_site_env_and_on_failure(tmp_path):
    out, _ = render(tmp_path)
    data = data_dir(tmp_path)
    real_python = os.path.realpath(REPO / ".venv" / "bin" / "python")
    for name, u in units(out).items():
        if not name.endswith(".service") or name == NOTIFY:
            continue
        svc = u["Service"]
        for key, value in SANDBOX.items():
            assert svc.get(key) == [value], (name, key, svc.get(key))
        assert svc.get("InaccessiblePaths") == INACCESSIBLE, name
        for key in STRICT:
            assert key not in svc, (name, key)
        assert svc["EnvironmentFile"] == ["-" + site_env(tmp_path)], name
        assert svc["UMask"] == ["0077"], name
        assert u["Unit"]["OnFailure"] == ["recallkeeper-notify@%n.service"], name
        assert "StandardOutput" not in svc and "StandardError" not in svc, name
        ro = svc.get("BindReadOnlyPaths", [])
        rw = svc.get("BindPaths", [])
        assert REPO_REAL in ro, name
        if name == "recallkeeper-healthcheck.service":
            assert data in ro and data not in rw
        else:
            assert rw == [data], name
        if real_python.startswith(("/home/", "/root/", "/run/user/")):
            assert any(real_python.startswith(b + "/") for b in ro), (name, real_python, ro)


def test_notify_unit_is_unsandboxed_without_on_failure(tmp_path):
    out, _ = render(tmp_path)
    u = units(out)[NOTIFY]
    svc = u["Service"]
    assert svc["ExecStart"] == [f"{REPO_REAL}/scripts/notify.sh %i"]
    assert svc["NoNewPrivileges"] == ["yes"]
    assert svc["EnvironmentFile"] == ["-" + site_env(tmp_path)]
    for key in (set(SANDBOX) | {"InaccessiblePaths", "BindPaths", "BindReadOnlyPaths"}) - {"NoNewPrivileges"}:
        assert key not in svc, key
    assert "OnFailure" not in u.get("Unit", {})


def test_unit_commands_restart_policy_and_timers(tmp_path):
    out, _ = render(tmp_path)
    u = units(out)
    data = data_dir(tmp_path)
    main = u["recallkeeper-mcp.service"]
    assert main["Unit"]["StartLimitIntervalSec"] == ["300"]
    assert main["Unit"]["StartLimitBurst"] == ["5"]
    svc = main["Service"]
    assert svc["Type"] == ["simple"]
    assert svc["Restart"] == ["on-failure"]
    assert svc["RestartSec"] == ["3"]
    assert svc["RestartPreventExitStatus"] == ["2"]
    assert svc["TimeoutStopSec"] == ["30"]
    assert svc["ExecReload"] == ["/bin/kill -HUP $MAINPID"]
    assert svc["ExecStart"] == [f"{REPO_REAL}/.venv/bin/recallkeeper serve"]
    assert svc["WorkingDirectory"] == [REPO_REAL]
    env = svc["Environment"]
    assert f"RECALLKEEPER_DATA_DIR={data}" in env
    assert f"RECALLKEEPER_TOKEN_FILE={data}/token" in env
    assert "RECALLKEEPER_HOST=127.0.0.1" in env and "RECALLKEEPER_PORT=47840" in env
    assert f"FASTEMBED_CACHE_PATH={data}/fastembed_cache" in env
    assert main["Install"]["WantedBy"] == ["default.target"]

    assert u["recallkeeper-ingest.service"]["Service"]["ExecStart"] == [
        f"{REPO_REAL}/.venv/bin/recallkeeper ingest-inbox"
    ]
    assert u["recallkeeper-audit.service"]["Service"]["ExecStart"] == [
        f"{REPO_REAL}/.venv/bin/recallkeeper audit --trigger timer"
    ]
    assert u["recallkeeper-backup.service"]["Service"]["ExecStart"] == [f"{REPO_REAL}/scripts/backup.sh"]
    assert u["recallkeeper-healthcheck.service"]["Service"]["ExecStart"] == [
        f"/usr/bin/python3 {REPO_REAL}/scripts/healthcheck.py"
    ]
    for name in UNIT_NAMES:
        if name.endswith(".timer"):
            assert u[name]["Install"]["WantedBy"] == ["timers.target"], name
    assert u["recallkeeper-healthcheck.timer"]["Timer"]["OnUnitActiveSec"] == ["1h"]

    backup = u["recallkeeper-backup.service"]["Service"]
    ro = backup["BindReadOnlyPaths"]
    assert "-" + site_env(tmp_path) in ro
    unit_dir = tmp_path / "home" / ".config" / "systemd" / "user"
    for name in UNIT_NAMES:
        assert f"-{unit_dir}/{name}" in ro, name
    assert f"-{unit_dir}" not in ro  # only the recallkeeper unit files, never the whole dir


def test_allowed_hosts_value_never_rendered(tmp_path):
    env_file = Path(site_env(tmp_path))
    env_file.parent.mkdir(parents=True)
    env_file.write_text("RECALLKEEPER_ALLOWED_HOSTS=leak-check-host.example-tailnet.ts.net\n")
    out, _ = render(tmp_path, {"RECALLKEEPER_ALLOWED_HOSTS": "leak-env-host.example"})
    for p in out.iterdir():
        text = p.read_text()
        assert "leak-check-host" not in text and "leak-env-host" not in text, p.name
        assert "RECALLKEEPER_ALLOWED_HOSTS=" not in text, p.name
    for p in [*TEMPLATES.glob("recallkeeper-*.service"), *TEMPLATES.glob("recallkeeper-*.timer"),
              *TEMPLATES.glob("*.inc")]:
        assert "RECALLKEEPER_ALLOWED_HOSTS=" not in p.read_text(), p.name
    for line in INSTALL.read_text().splitlines():
        if "RECALLKEEPER_ALLOWED_HOSTS=" in line:
            assert "RECALLKEEPER_ALLOWED_HOSTS=${" in line, line
    example = parse_unit((TEMPLATES / "recallkeeper.env.example").read_text())[""]
    assert example["RECALLKEEPER_ALLOWED_HOSTS"] == ["memory.example.com"]


def test_offsite_write_path_only_when_configured(tmp_path):
    def rw_lines(out: Path) -> dict[str, list[str]]:
        return {n: u["Service"]["ReadWritePaths"] for n, u in units(out).items()
                if "ReadWritePaths" in u.get("Service", {})}

    out, _ = render(tmp_path, name="none")
    assert rw_lines(out) == {}

    out, _ = render(tmp_path, {"RECALLKEEPER_OFFSITE_DIR": "/media/envvar/RecallkeeperBackup"}, name="envvar")
    assert rw_lines(out) == {"recallkeeper-backup.service": ["-/media/envvar/RecallkeeperBackup"]}

    env_file = Path(site_env(tmp_path))
    env_file.parent.mkdir(parents=True)
    env_file.write_text("# site\nRECALLKEEPER_OFFSITE_DIR=/media/fake/RecallkeeperBackup/\n"
                        "RECALLKEEPER_OFFSITE_MOUNT=/media/fake\n")
    out, _ = render(tmp_path, {"RECALLKEEPER_OFFSITE_DIR": "/media/envvar/Ignored"}, name="file")
    assert rw_lines(out) == {"recallkeeper-backup.service": ["-/media/fake/RecallkeeperBackup"]}

    env_file.write_text("RECALLKEEPER_OFFSITE_DIR=/media/bad path\n")
    _, r = render(tmp_path, name="bad", check=False)
    assert r.returncode != 0
    assert "RECALLKEEPER_OFFSITE_DIR" in r.stderr


@pytest.mark.parametrize("how", ["env", "flag"])
def test_strict_tier_only_when_requested(tmp_path, how):
    out, _ = render(tmp_path, {"RECALLKEEPER_SANDBOX_STRICT": "0"}, name="default")
    for name, u in units(out).items():
        for key in STRICT:
            assert key not in u.get("Service", {}), (name, key)

    if how == "env":
        out, r = render(tmp_path, {"RECALLKEEPER_SANDBOX_STRICT": "1"}, name="strict")
    else:
        out, r = render(tmp_path, args=("--strict",), name="strict")
    assert "strict sandbox tier: on" in r.stdout
    for name, u in units(out).items():
        if not name.endswith(".service"):
            continue
        svc = u["Service"]
        for key, value in STRICT.items():
            if name == NOTIFY:
                assert key not in svc, key
            else:
                assert svc.get(key) == [value], (name, key)


VERIFY_BAD = re.compile(r":\d+: |Unknown (key|section|lvalue)|Failed to parse|bad-setting")


def _verify(files: list[Path], home: Path) -> list[str]:
    env = dict(os.environ, HOME=str(home), XDG_CONFIG_HOME=str(home / ".config"))
    r = subprocess.run(
        ["systemd-analyze", "--user", "verify", *map(str, files)],
        env=env, capture_output=True, text=True, timeout=120,
    )
    return [line for line in (r.stdout + r.stderr).splitlines() if VERIFY_BAD.search(line)]


@pytest.mark.parametrize("strict", ["0", "1"])
def test_systemd_analyze_verify_rendered_units(tmp_path, strict):
    if shutil.which("systemd-analyze") is None:
        pytest.skip("systemd-analyze is not installed")
    probe_dir = tmp_path / "probe"
    probe_dir.mkdir()
    probe = probe_dir / "recallkeeper-probe.service"
    probe.write_text("[Unit]\nDescription=probe\n\n[Service]\nType=oneshot\nExecStart=/bin/true\n")
    home = tmp_path / "verify-home"
    home.mkdir()
    env = dict(os.environ, HOME=str(home), XDG_CONFIG_HOME=str(home / ".config"))
    r = subprocess.run(["systemd-analyze", "--user", "verify", str(probe)],
                       env=env, capture_output=True, text=True, timeout=120)
    if r.returncode != 0:
        pytest.skip(f"systemd-analyze --user verify cannot run here: {(r.stdout + r.stderr).strip()[:300]}")

    out, _ = render(tmp_path, {"RECALLKEEPER_SANDBOX_STRICT": strict,
                               "RECALLKEEPER_OFFSITE_DIR": "/media/fake/RecallkeeperBackup"})
    files = sorted(out.iterdir())

    # The filter must catch a real unknown key, or a clean result proves nothing.
    bogus_dir = tmp_path / "bogus"
    bogus_dir.mkdir()
    for p in files:
        shutil.copy(p, bogus_dir / p.name)
    main = bogus_dir / "recallkeeper-mcp.service"
    main.write_text(main.read_text().replace("[Service]\n", "[Service]\nBogusKeyForTest=1\n", 1))
    assert any("BogusKeyForTest" in line for line in _verify(sorted(bogus_dir.iterdir()), home))

    assert _verify(files, home) == []


def test_render_only_has_no_side_effects(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    out, r = render(tmp_path)
    assert {p.name for p in out.iterdir()} == UNIT_NAMES
    assert list(home.iterdir()) == [], "render-only created files under HOME"
    assert not (tmp_path / "stubs" / "calls.log").exists(), "render-only ran systemctl or uv"


class _Health(http.server.BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802
        body = json.dumps({"ok": True, "version": "t", "embeddings_enabled": True}).encode()
        self.send_response(200 if self.path == "/health" else 404)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):  # silence
        pass


@pytest.fixture
def health_port():
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Health)
    port = srv.server_address[1]
    assert port != 47840
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield port
    srv.shutdown()
    srv.server_close()


def full_install(tmp: Path, port: int) -> subprocess.CompletedProcess:
    home = tmp / "home"
    home.mkdir(exist_ok=True)
    env = base_env(tmp, home)
    env.update(RECALLKEEPER_PORT=str(port), RECALLKEEPER_HOST="127.0.0.1")
    data = Path(data_dir(tmp))
    data.mkdir(parents=True, exist_ok=True)
    token = data / "token"
    if not token.exists():
        token.write_text("test-token-not-real\n")  # so install.sh skips token-init
    return subprocess.run(["bash", str(INSTALL)], env=env, capture_output=True, text=True, timeout=300)


def calls(tmp: Path) -> list[str]:
    log = tmp / "stubs" / "calls.log"
    return log.read_text().splitlines() if log.exists() else []


def test_site_env_seeded_once_and_never_overwritten(tmp_path, health_port):
    stubs = make_stubs(tmp_path)
    (stubs / "show-recallkeeper-mcp.service").write_text(
        "Environment=RECALLKEEPER_DATA_DIR=/x RECALLKEEPER_ALLOWED_HOSTS=bots.example-tailnet.ts.net,alt.example.net"
        " RECALLKEEPER_PORT=1\n"
    )
    (stubs / "show-recallkeeper-backup.service").write_text(
        "Environment=RECALLKEEPER_DATA_DIR=/x RECALLKEEPER_OFFSITE_DIR=/media/fake/RecallkeeperBackup"
        " RECALLKEEPER_OFFSITE_MOUNT=/media/fake\n"
    )
    r = full_install(tmp_path, health_port)
    assert r.returncode == 0, r.stdout + r.stderr
    env_file = Path(site_env(tmp_path))
    assert stat.S_IMODE(env_file.stat().st_mode) == 0o600
    assert stat.S_IMODE(env_file.parent.stat().st_mode) == 0o700
    values = parse_unit(env_file.read_text())[""]
    assert values["RECALLKEEPER_ALLOWED_HOSTS"] == ["bots.example-tailnet.ts.net,alt.example.net"]
    assert values["RECALLKEEPER_OFFSITE_DIR"] == ["/media/fake/RecallkeeperBackup"]
    assert values["RECALLKEEPER_OFFSITE_MOUNT"] == ["/media/fake"]
    assert "bots.example-tailnet" not in r.stdout + r.stderr  # hostnames are never printed
    assert "RECALLKEEPER_ALLOWED_HOSTS is empty" not in r.stderr

    unit_dir = tmp_path / "home" / ".config" / "systemd" / "user"
    assert {p.name for p in unit_dir.iterdir()} == UNIT_NAMES
    backup = parse_unit((unit_dir / "recallkeeper-backup.service").read_text())
    assert backup["Service"]["ReadWritePaths"] == ["-/media/fake/RecallkeeperBackup"]
    log = calls(tmp_path)
    assert "uv sync --locked --offline" in log
    assert "uv sync --locked" not in log  # no network fallback when offline works
    assert "--user daemon-reload" in log
    assert "--user enable recallkeeper-mcp.service" in log
    assert "--user enable --now recallkeeper-audit.timer recallkeeper-backup.timer recallkeeper-ingest.timer" in log
    assert "--user restart recallkeeper-mcp.service" in log
    assert log[-1] == "--user enable --now recallkeeper-healthcheck.timer"

    # Second run: a hand-edited file stays byte for byte, even when the units differ now.
    env_file.write_text("RECALLKEEPER_ALLOWED_HOSTS=hand-edited.example\n")
    env_file.chmod(0o600)
    before = (env_file.read_bytes(), env_file.stat().st_mtime_ns, env_file.stat().st_ino)
    (stubs / "show-recallkeeper-mcp.service").write_text("Environment=RECALLKEEPER_ALLOWED_HOSTS=other.example\n")
    r = full_install(tmp_path, health_port)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "left unchanged" in r.stdout
    assert (env_file.read_bytes(), env_file.stat().st_mtime_ns, env_file.stat().st_ino) == before
    backup = parse_unit((unit_dir / "recallkeeper-backup.service").read_text())
    assert "ReadWritePaths" not in backup["Service"]  # the file no longer names an off-device dir


def test_empty_allowed_hosts_warns_and_uv_falls_back(tmp_path, health_port):
    stubs = make_stubs(tmp_path)
    (stubs / "uv-offline-fails").write_text("")
    r = full_install(tmp_path, health_port)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "RECALLKEEPER_ALLOWED_HOSTS is empty" in r.stderr
    values = parse_unit(Path(site_env(tmp_path)).read_text())[""]
    assert values["RECALLKEEPER_ALLOWED_HOSTS"] == [""]
    assert "RECALLKEEPER_OFFSITE_DIR" not in values
    log = calls(tmp_path)
    i = log.index("uv sync --locked --offline")
    assert log[i + 1] == "uv sync --locked"


def _modes(root: Path) -> dict[str, int]:
    return {
        str(p.relative_to(root)): stat.S_IMODE(p.lstat().st_mode)
        for p in [root, *root.rglob("*")]
        if not p.is_symlink()
    }


def test_fix_perms_dry_run_then_apply(tmp_path):
    data = tmp_path / "data"
    files = {
        "recallkeeper.db": 0o644, "recallkeeper.db-wal": 0o644, "recallkeeper.db.lock": 0o644,
        "token": 0o644, "backup.log": 0o664, "alerts.log": 0o644,
        "backups/recallkeeper-20260101T000000Z.db": 0o644, "backups/backup.log": 0o664,
        "tokens/claude-code": 0o644, "tokens/claude-code.policy.json": 0o644,
        "inbox/processed/a.jsonl": 0o644,
        "fastembed_cache/models/blob": 0o664, "fastembed_cache/models/lib.so": 0o775,
        "fastembed_cache/models/readonly": 0o444,
    }
    for rel, mode in files.items():
        p = data / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("x")
        p.chmod(mode)
    for d in ["", "backups", "tokens", "inbox", "inbox/processed", "fastembed_cache", "fastembed_cache/models"]:
        (data / d).chmod(0o775)
    outside = tmp_path / "outside.txt"
    outside.write_text("x")
    outside.chmod(0o644)
    (data / "fastembed_cache" / "models" / "link").symlink_to(outside)
    cfg = tmp_path / "cfg"
    cfg.mkdir()
    (cfg / "env").write_text("RECALLKEEPER_ALLOWED_HOSTS=\n")
    (cfg / "env").chmod(0o644)
    cfg.chmod(0o755)
    env = {"PATH": "/usr/bin:/bin", "HOME": str(tmp_path / "home"), "LC_ALL": "C",
           "RECALLKEEPER_DATA_DIR": str(data), "RECALLKEEPER_SITE_ENV": str(cfg / "env")}

    before = _modes(data)
    r = subprocess.run(["bash", str(FIX_PERMS), "--dry-run"], env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert _modes(data) == before
    assert stat.S_IMODE((cfg / "env").stat().st_mode) == 0o644
    assert f"would chmod 600 {data}/recallkeeper.db (now 644)" in r.stdout
    assert "Dry run:" in r.stdout

    r = subprocess.run(["bash", str(FIX_PERMS)], env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert f"chmod 600 {data}/recallkeeper.db (was 644)" in r.stdout
    after = _modes(data)
    want_files = {rel: 0o600 for rel in files}
    want_files["fastembed_cache/models/lib.so"] = 0o700  # owner bits kept, group/other removed
    want_files["fastembed_cache/models/readonly"] = 0o400
    for rel, mode in want_files.items():
        assert after[rel] == mode, (rel, oct(after[rel]))
    for d in [".", "backups", "tokens", "inbox", "inbox/processed", "fastembed_cache", "fastembed_cache/models"]:
        assert after[d] == 0o700, d
    assert stat.S_IMODE(outside.stat().st_mode) == 0o644  # symlink target untouched
    assert stat.S_IMODE((cfg / "env").stat().st_mode) == 0o600
    assert stat.S_IMODE(cfg.stat().st_mode) == 0o700

    r = subprocess.run(["bash", str(FIX_PERMS)], env=env, capture_output=True, text=True)
    assert r.returncode == 0 and "0 change(s)" in r.stdout, r.stdout


def test_fix_perms_rejects_unknown_args_and_missing_dir(tmp_path):
    env = {"PATH": "/usr/bin:/bin", "HOME": str(tmp_path), "RECALLKEEPER_DATA_DIR": str(tmp_path / "nope")}
    r = subprocess.run(["bash", str(FIX_PERMS), "--bogus"], env=env, capture_output=True, text=True)
    assert r.returncode == 2
    r = subprocess.run(["bash", str(FIX_PERMS)], env=env, capture_output=True, text=True)
    assert r.returncode == 1 and "not found" in r.stderr


def test_fix_perms_follows_neuralink_data_dir(tmp_path):
    data = tmp_path / "legacy"
    data.mkdir()
    db = data / "neuralink.db"
    db.write_text("x")
    db.chmod(0o644)
    home = tmp_path / "home"
    home.mkdir()
    env = {
        "PATH": "/usr/bin:/bin",
        "HOME": str(home),
        "LC_ALL": "C",
        "NEURALINK_DATA_DIR": str(data),
    }
    r = subprocess.run(["bash", str(FIX_PERMS)], env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert stat.S_IMODE(db.stat().st_mode) == 0o600


def test_render_keeps_a_legacy_data_dir_and_site_env(tmp_path):
    home = tmp_path / "home"
    legacy = home / ".local" / "share" / "neuralink-mcp"
    legacy.mkdir(parents=True)
    (legacy / "neuralink.db").write_bytes(b"")
    site = home / ".config" / "neuralink-mcp"
    site.mkdir(parents=True)
    (site / "env").write_text(
        "NEURALINK_OFFSITE_DIR=/media/backup\nNEURALINK_ALLOWED_HOSTS=bot.example.ts.net\n"
    )
    out, r = render(tmp_path)
    assert "ALLOWED_HOSTS is empty" not in r.stderr
    main = units(out)["recallkeeper-mcp.service"]["Service"]
    assert f"RECALLKEEPER_DATA_DIR={legacy}" in main["Environment"]
    assert f"RECALLKEEPER_TOKEN_FILE={legacy}/token" in main["Environment"]
    assert main["EnvironmentFile"] == ["-" + str(site / "env")]
    backup = units(out)["recallkeeper-backup.service"]["Service"]
    assert "ReadWritePaths" in backup and any("/media/backup" in line for line in backup["ReadWritePaths"])


def test_render_honours_neuralink_data_dir_over_an_empty_legacy_default(tmp_path):
    home = tmp_path / "home"
    legacy = home / ".local" / "share" / "neuralink-mcp"
    legacy.mkdir(parents=True)
    (legacy / "neuralink.db").write_bytes(b"")
    explicit = tmp_path / "explicit"
    explicit.mkdir()
    out, _ = render(tmp_path, env_extra={"NEURALINK_DATA_DIR": str(explicit)})
    env = units(out)["recallkeeper-mcp.service"]["Service"]["Environment"]
    assert f"RECALLKEEPER_DATA_DIR={explicit}" in env
