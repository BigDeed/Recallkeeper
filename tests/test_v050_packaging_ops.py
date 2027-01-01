"""Structural, security, and cross-platform tests for v0.5.0 packaging and ops."""

from __future__ import annotations

import re
import shutil
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import yaml  # type: ignore[import-untyped]

from recallkeeper_mcp import __version__

ROOT = Path(__file__).resolve().parent.parent
DOCKERFILE = ROOT / "Dockerfile"
DOCKERIGNORE = ROOT / ".dockerignore"
COMPOSE = ROOT / "docker-compose.yml"
HELM_DIR = ROOT / "deploy" / "helm" / "recallkeeper"
RELEASE_YML = ROOT / ".github" / "workflows" / "release.yml"
WIN_SCRIPT = ROOT / "scripts" / "install-windows-tasks.ps1"

ALL_FILES = [
    DOCKERFILE,
    DOCKERIGNORE,
    COMPOSE,
    HELM_DIR / "Chart.yaml",
    HELM_DIR / "values.yaml",
    HELM_DIR / "templates" / "statefulset.yaml",
    HELM_DIR / "templates" / "service.yaml",
    HELM_DIR / "templates" / "secret.yaml",
    RELEASE_YML,
    WIN_SCRIPT,
]

TASK_NS = "{http://schemas.microsoft.com/windows/2004/02/mit/task}"
EXPECTED_TASKS = {
    "Recallkeeper-MCP",
    "Recallkeeper-Backup",
    "Recallkeeper-Ingest",
    "Recallkeeper-Audit",
}


def _render_helm_template(
    text: str,
    *,
    include_secret: bool = False,
    postgres_enabled: bool = False,
    replica_count: int = 1,
    pg_secret: str = "rk-pg",
    pg_secret_key: str = "database-url",
    env: dict[str, str] | None = None,
) -> str:
    """Resolve minimal Helm expressions in our chart templates for offline YAML parsing."""
    lines = text.splitlines()
    out: list[str] = []
    stack: list[bool] = [True]

    def active() -> bool:
        return all(stack)

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("{{- if "):
            cond = stripped[len("{{- if ") : -len(" }}")].strip()
            if cond == "not .Values.postgres.enabled":
                stack.append(not postgres_enabled)
            elif cond == ".Values.postgres.enabled":
                stack.append(postgres_enabled)
            elif "existingSecret" in cond and "createSecret" in cond:
                stack.append(include_secret)
            elif cond == ".Values.persistence.enabled":
                stack.append(True)
            elif cond == "not .Values.persistence.enabled":
                stack.append(False)
            elif cond == 'not (hasKey (.Values.env | default dict) "RECALLKEEPER_DATA_DIR")':
                stack.append("RECALLKEEPER_DATA_DIR" not in (env or {}))
            elif cond == 'not (hasKey (.Values.env | default dict) "RECALLKEEPER_DATABASE_URL")':
                stack.append("RECALLKEEPER_DATABASE_URL" not in (env or {}))
            elif cond in (".Values.resources", ".Values.persistence.storageClassName"):
                stack.append(False)
            else:
                stack.append(False)
            continue
        if stripped.startswith("{{- with ") or stripped.startswith("{{- range "):
            stack.append(False)
            continue
        if stripped == "{{- end }}":
            stack.pop()
            continue
        if not active():
            continue
        rendered = (
            line.replace("{{ default .Release.Name .Values.fullnameOverride }}", "rk")
            .replace("{{ default .Chart.Name .Values.nameOverride }}", "recallkeeper")
            .replace("{{ .Release.Name }}", "rk")
            .replace("{{ .Chart.AppVersion | quote }}", f'"{__version__}"')
            .replace("{{ .Values.replicaCount }}", str(replica_count))
            .replace(
                '{{ required "postgres.existingSecret is required when postgres.enabled=true" .Values.postgres.existingSecret | quote }}',
                f'"{pg_secret}"',
            )
            .replace("{{ .Values.postgres.secretKey | quote }}", f'"{pg_secret_key}"')
            .replace("{{ .Values.podSecurityContext.runAsNonRoot }}", "true")
            .replace("{{ .Values.podSecurityContext.runAsUser }}", "10001")
            .replace("{{ .Values.podSecurityContext.runAsGroup }}", "10001")
            .replace("{{ .Values.podSecurityContext.fsGroup }}", "10001")
            .replace("{{ .Values.podSecurityContext.fsGroupChangePolicy }}", "OnRootMismatch")
            .replace("{{ .Values.image.repository }}", "ghcr.io/bigdeed/recallkeeper")
            .replace("{{ default .Chart.AppVersion .Values.image.tag }}", __version__)
            .replace("{{ .Values.image.pullPolicy }}", "IfNotPresent")
            .replace("{{ .Values.securityContext.runAsNonRoot }}", "true")
            .replace("{{ .Values.securityContext.runAsUser }}", "10001")
            .replace("{{ .Values.securityContext.runAsGroup }}", "10001")
            .replace("{{ .Values.securityContext.readOnlyRootFilesystem }}", "true")
            .replace("{{ .Values.securityContext.allowPrivilegeEscalation }}", "false")
            .replace("{{ .Values.securityContext.seccompProfile.type }}", "RuntimeDefault")
            .replace("{{ .Values.service.type }}", "ClusterIP")
            .replace("{{ .Values.service.port }}", "47840")
            .replace("{{ .Values.persistence.mountPath | quote }}", '"/data"')
            .replace("{{ .Values.persistence.mountPath }}", "/data")
            .replace("{{ .Values.persistence.size | quote }}", '"5Gi"')
            .replace("{{ .Values.tokenMountPath | quote }}", '"/run/secrets/recallkeeper/token"')
            .replace("{{ dir .Values.tokenMountPath }}", "/run/secrets/recallkeeper")
            .replace("{{ .Values.tokenMountPath }}", "/run/secrets/recallkeeper/token")
            .replace("{{ .Values.tokenSecretKey | quote }}", '"token"')
            .replace("{{ .Values.tokenSecretKey }}", "token")
            .replace("{{ .Values.livenessProbe.initialDelaySeconds }}", "10")
            .replace("{{ .Values.livenessProbe.periodSeconds }}", "30")
            .replace("{{ .Values.livenessProbe.timeoutSeconds }}", "5")
            .replace("{{ .Values.livenessProbe.failureThreshold }}", "3")
            .replace("{{ .Values.readinessProbe.initialDelaySeconds }}", "5")
            .replace("{{ .Values.readinessProbe.periodSeconds }}", "10")
            .replace("{{ .Values.readinessProbe.timeoutSeconds }}", "5")
            .replace("{{ .Values.readinessProbe.failureThreshold }}", "3")
            .replace(
                '{{ default (printf "%s-token" (default .Release.Name .Values.fullnameOverride)) .Values.existingSecret }}',
                "rk-token",
            )
            .replace(
                '{{ printf "%s-token" (default .Release.Name .Values.fullnameOverride) }}',
                "rk-token",
            )
            .replace(
                '{{ required "tokenValue is required when createSecret=true" .Values.tokenValue | b64enc | quote }}',
                '"dGVzdC10b2tlbg=="',
            )
        )
        out.append(rendered)
    return "\n".join(out) + "\n"


def test_no_em_or_en_dashes_in_packaging_files() -> None:
    for path in ALL_FILES:
        text = path.read_text(encoding="utf-8")
        assert "\u2014" not in text and "\u2013" not in text, path


def test_dockerfile_and_dockerignore_airgapped_hardening() -> None:
    text = DOCKERFILE.read_text(encoding="utf-8")
    assert "FROM python:3.12-slim AS builder" in text
    assert "FROM python:3.12-slim AS runtime" in text
    assert "uv sync --frozen --no-dev" in text
    assert "ARG PREBAKE_EMBEDDINGS=1" in text
    assert "BAAI/bge-small-en-v1.5" in text
    assert "FASTEMBED_CACHE_PATH=/opt/fastembed_cache" in text
    assert "HF_HUB_OFFLINE=1" in text
    assert "--uid 10001" in text
    assert "USER 10001:10001" in text
    assert 'VOLUME ["/data"]' in text
    assert "EXPOSE 47840" in text
    assert "HEALTHCHECK" in text and "/livez" in text and "urllib.request" in text

    ignore_lines = {
        line.strip()
        for line in DOCKERIGNORE.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    }
    for required in (".git", ".venv", "tests", "*.db", "token", "profile.toml"):
        assert required in ignore_lines, required


def test_docker_compose_hardening() -> None:
    data = yaml.safe_load(COMPOSE.read_text(encoding="utf-8"))
    svc = data["services"]["recallkeeper"]
    assert svc["user"] == "10001:10001"
    assert svc["read_only"] is True
    assert any(entry.startswith("/tmp") for entry in svc["tmpfs"])
    assert "no-new-privileges:true" in svc["security_opt"]
    assert svc["cap_drop"] == ["ALL"]
    assert "127.0.0.1:47840:47840" in svc["ports"]
    assert any(entry.endswith(":/data") for entry in svc["volumes"])
    assert svc["environment"]["HF_HUB_OFFLINE"] == "1"


def test_helm_chart_structure_and_security() -> None:
    chart = yaml.safe_load((HELM_DIR / "Chart.yaml").read_text(encoding="utf-8"))
    assert chart["apiVersion"] == "v2"
    assert chart["name"] == "recallkeeper"
    assert chart["version"] == __version__
    assert chart["appVersion"] == __version__

    values = yaml.safe_load((HELM_DIR / "values.yaml").read_text(encoding="utf-8"))
    assert values["replicaCount"] == 1
    assert values["podSecurityContext"]["runAsNonRoot"] is True
    assert values["podSecurityContext"]["runAsUser"] == 10001
    sec = values["securityContext"]
    assert sec["runAsNonRoot"] is True
    assert sec["runAsUser"] == 10001
    assert sec["readOnlyRootFilesystem"] is True
    assert sec["allowPrivilegeEscalation"] is False
    assert sec["capabilities"]["drop"] == ["ALL"]

    sts_text = (HELM_DIR / "templates" / "statefulset.yaml").read_text(encoding="utf-8")
    sts = yaml.safe_load(_render_helm_template(sts_text, include_secret=True))
    assert sts["kind"] == "StatefulSet"
    pod_spec = sts["spec"]["template"]["spec"]
    assert pod_spec["securityContext"]["runAsNonRoot"] is True
    assert pod_spec["securityContext"]["runAsUser"] == 10001
    container = pod_spec["containers"][0]
    csec = container["securityContext"]
    assert csec["runAsNonRoot"] is True
    assert csec["runAsUser"] == 10001
    assert csec["readOnlyRootFilesystem"] is True
    assert csec["allowPrivilegeEscalation"] is False
    assert csec["capabilities"]["drop"] == ["ALL"]
    assert container["livenessProbe"]["httpGet"]["path"] == "/livez"
    assert container["readinessProbe"]["httpGet"]["path"] == "/readyz"
    mount_paths = {m["mountPath"] for m in container["volumeMounts"]}
    assert {"/data", "/tmp", "/run/secrets/recallkeeper"} <= mount_paths
    assert pod_spec["initContainers"][0]["name"] == "copy-token"
    assert pod_spec["initContainers"][0]["securityContext"]["runAsUser"] == 10001
    assert pod_spec["initContainers"][0]["securityContext"]["readOnlyRootFilesystem"] is True
    assert sts["spec"]["volumeClaimTemplates"][0]["metadata"]["name"] == "data"

    svc_text = (HELM_DIR / "templates" / "service.yaml").read_text(encoding="utf-8")
    svc = yaml.safe_load(_render_helm_template(svc_text))
    assert svc["kind"] == "Service"
    assert svc["spec"]["ports"][0]["port"] == 47840

    secret_text = (HELM_DIR / "templates" / "secret.yaml").read_text(encoding="utf-8")
    secret = yaml.safe_load(_render_helm_template(secret_text, include_secret=True))
    assert secret["kind"] == "Secret"
    assert secret["type"] == "Opaque"
    assert "token" in secret["data"]


def test_release_workflow_builds_checks_and_gates_pypi() -> None:
    data: dict[Any, Any] = yaml.safe_load(RELEASE_YML.read_text(encoding="utf-8"))
    # PyYAML 1.1 parses bare `on` as boolean True.
    triggers = data.get("on", data.get(True))
    assert triggers["push"]["tags"] == ["v*"]

    build_steps = data["jobs"]["build"]["steps"]
    build_runs = "\n".join(s.get("run", "") for s in build_steps)
    assert "uv build" in build_runs
    assert "tests/test_release_metadata.py" in build_runs

    gh_release = data["jobs"]["github-release"]
    assert gh_release["permissions"]["contents"] == "write"
    assert any(s.get("uses", "").startswith("softprops/action-gh-release@") for s in gh_release["steps"])

    pypi = data["jobs"]["pypi-publish"]
    assert "vars.PYPI_PUBLISH_ENABLED == 'true'" in str(pypi["if"])
    assert pypi["permissions"]["id-token"] == "write"
    assert any(s.get("uses") == "pypa/gh-action-pypi-publish@release/v1" for s in pypi["steps"])


def test_windows_tasks_script_and_optional_render(tmp_path: Path) -> None:
    text = WIN_SCRIPT.read_text(encoding="utf-8")
    for task_name in EXPECTED_TASKS:
        assert task_name in text, task_name
    assert "-RenderOnly" in text or "[string]$RenderOnly" in text
    assert "[System.Security.SecurityElement]::Escape" in text
    assert "http://schemas.microsoft.com/windows/2004/02/mit/task" in text
    assert "Register-ScheduledTask" in text
    assert not re.search(r"Invoke-Expression|\biex\b", text, re.IGNORECASE)

    pwsh = shutil.which("pwsh")
    if pwsh is None:
        return
    out_dir = tmp_path / "out tasks"
    data_dir = tmp_path / "App Data & Notes"
    repo_root = tmp_path / "Repo & Code"
    py_exe = repo_root / ".venv" / "Scripts" / "python.exe"
    proc = subprocess.run(
        [
            pwsh,
            "-NoProfile",
            "-File",
            str(WIN_SCRIPT),
            "-RenderOnly",
            str(out_dir),
            "-RepoRoot",
            str(repo_root),
            "-DataDir",
            str(data_dir),
            "-PythonExe",
            str(py_exe),
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert {p.stem for p in out_dir.iterdir()} == EXPECTED_TASKS
    assert not data_dir.exists()
    assert not repo_root.exists()
    for xml_path in sorted(out_dir.glob("*.xml")):
        tree = ET.parse(xml_path)
        root = tree.getroot()
        assert root.tag == f"{TASK_NS}Task"
        cmd = root.find(f".//{TASK_NS}Command")
        cwd = root.find(f".//{TASK_NS}WorkingDirectory")
        assert cmd is not None and cmd.text == str(py_exe)
        assert cwd is not None and cwd.text == str(repo_root)
