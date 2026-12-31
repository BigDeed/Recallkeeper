"""Tests for v1.0.0 GA Wave 3 Helm multi-replica Deployment, repo_sync PG parity, and CLI."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import pytest
import yaml  # type: ignore[import-untyped]

from recallkeeper_mcp import cli, repo_sync
from recallkeeper_mcp.scopes import WriteScope
from recallkeeper_mcp.store import content_hash
from tests.test_v050_packaging_ops import _render_helm_template

ROOT = Path(__file__).resolve().parent.parent
HELM_DIR = ROOT / "deploy" / "helm" / "recallkeeper"


class _FakePgRepoStore:
    """Minimal PostgresMemoryStore stand-in verifying %s queries and RLock safety."""

    db_path = None

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.rows: list[dict[str, Any]] = []
        self.queries: list[tuple[str, list[Any]]] = []
        self._next_id = 1

    def _fetchall(self, sql: str, params: list[Any] | tuple[Any, ...] = ()) -> list[dict[str, Any]]:
        assert "?" not in sql, f"SQLite placeholder leaked to Postgres query: {sql}"
        assert "%s" in sql
        plist = list(params)
        self.queries.append((sql, plist))
        if "source_ref = %s AND forgotten_at IS NULL" in sql:
            ref, scope, scope_key = plist
            hits = [
                r for r in self.rows
                if r["source_ref"] == ref
                and r["forgotten_at"] is None
                and r["superseded_by"] is None
                and r["scope"] == scope
                and (r["scope_key"] or "") == scope_key
            ]
            return sorted(hits, key=lambda r: r["id"], reverse=True)[:1]
        if "LIKE %s ESCAPE" in sql:
            prefix, escaped, scope, scope_key = plist
            # Convert simple LIKE prefix (trailing %) with backslash escapes back to literal.
            raw_prefix = escaped[:-1].replace(r"\_", "_").replace(r"\%", "%").replace(r"\\", "\\")
            hits = [
                r for r in self.rows
                if (r["source_ref"] == prefix or (r["source_ref"] or "").startswith(raw_prefix))
                and r["forgotten_at"] is None
                and r["superseded_by"] is None
                and r["scope"] == scope
                and (r["scope_key"] or "") == scope_key
            ]
            return sorted(hits, key=lambda r: r["id"], reverse=True)
        scope, scope_key = plist
        return [
            r for r in self.rows
            if r["forgotten_at"] is None
            and r["superseded_by"] is None
            and r["scope"] == scope
            and (r["scope_key"] or "") == scope_key
        ]

    def _fetchone(self, sql: str, params: list[Any] | tuple[Any, ...] = ()) -> dict[str, Any] | None:
        rows = self._fetchall(sql, params)
        return rows[0] if rows else None

    def remember_detailed(
        self,
        content: str,
        kind: str,
        source_bot: str,
        *,
        tags: list[str] | None = None,
        subject: str | None = None,
        provenance: str | None = None,
        source_ref: str | None = None,
        write_scope: WriteScope | None = None,
        client_id: str = "fleet",
    ) -> dict[str, Any]:
        del kind, source_bot, tags, client_id
        mid = f"pg-{self._next_id}"
        self._next_id += 1
        sc = write_scope or WriteScope("shared")
        self.rows.append({
            "id": mid,
            "content": content,
            "subject": subject,
            "source_ref": source_ref,
            "kind": "rule",
            "note": None,
            "provenance": provenance,
            "legal_hold": 0,
            "forgotten_at": None,
            "superseded_by": None,
            "content_hash": content_hash(content),
            "scope": sc.scope,
            "scope_key": sc.key,
        })
        return {"id": mid, "duplicate": False}

    def supersede_detailed(
        self,
        old_id: str,
        content: str,
        source_bot: str,
        *,
        kind: str | None = None,
        tags: list[str] | None = None,
        subject: str | None = None,
        provenance: str | None = None,
        source_ref: str | None = None,
        client_id: str = "fleet",
    ) -> dict[str, Any]:
        del source_bot, kind, tags, client_id
        old = next(r for r in self.rows if r["id"] == old_id)
        mid = f"pg-{self._next_id}"
        self._next_id += 1
        old["superseded_by"] = mid
        self.rows.append({
            "id": mid,
            "content": content,
            "subject": subject,
            "source_ref": source_ref,
            "kind": "rule",
            "note": None,
            "provenance": provenance,
            "legal_hold": 0,
            "forgotten_at": None,
            "superseded_by": None,
            "content_hash": content_hash(content),
            "scope": old["scope"],
            "scope_key": old["scope_key"],
        })
        return {"id": mid}

    def forget(
        self, memory_id: str, reason: str, source_bot: str, client_id: str = "fleet"
    ) -> dict[str, bool]:
        del reason, source_bot, client_id
        row = next(r for r in self.rows if r["id"] == memory_id)
        row["forgotten_at"] = "2026-12-31T00:00:00+00:00"
        return {"ok": True, "rejected": False}


def test_helm_statefulset_and_multireplica_deployment_modes() -> None:
    values = yaml.safe_load((HELM_DIR / "values.yaml").read_text(encoding="utf-8"))
    assert values["postgres"] == {
        "enabled": False,
        "existingSecret": "",
        "secretKey": "database-url",
    }

    sts_text = (HELM_DIR / "templates" / "statefulset.yaml").read_text(encoding="utf-8")
    dep_text = (HELM_DIR / "templates" / "deployment.yaml").read_text(encoding="utf-8")

    # Default mode: StatefulSet renders, Deployment is omitted.
    sts_default = yaml.safe_load(_render_helm_template(sts_text, postgres_enabled=False))
    assert sts_default["kind"] == "StatefulSet"
    assert _render_helm_template(dep_text, postgres_enabled=False).strip() == ""

    # Postgres mode: StatefulSet is omitted, multi-replica Deployment renders without PVC.
    assert _render_helm_template(sts_text, postgres_enabled=True).strip() == ""
    dep = yaml.safe_load(
        _render_helm_template(
            dep_text,
            include_secret=True,
            postgres_enabled=True,
            replica_count=3,
            pg_secret="prod-pg-dsn",
            pg_secret_key="url",
        )
    )
    assert dep["kind"] == "Deployment"
    assert dep["spec"]["replicas"] == 3
    assert "volumeClaimTemplates" not in dep["spec"]
    pod_spec = dep["spec"]["template"]["spec"]
    assert pod_spec["automountServiceAccountToken"] is False
    assert pod_spec["securityContext"]["runAsNonRoot"] is True
    assert pod_spec["securityContext"]["runAsUser"] == 10001
    assert pod_spec["initContainers"][0]["name"] == "copy-token"
    assert "memoryview(data)" in dep_text
    assert "while written < len(view):" in dep_text

    container = pod_spec["containers"][0]
    csec = container["securityContext"]
    assert csec["runAsUser"] == 10001
    assert csec["readOnlyRootFilesystem"] is True
    assert csec["allowPrivilegeEscalation"] is False
    assert csec["capabilities"]["drop"] == ["ALL"]
    assert csec["seccompProfile"]["type"] == "RuntimeDefault"
    assert container["livenessProbe"]["httpGet"]["path"] == "/livez"
    assert container["readinessProbe"]["httpGet"]["path"] == "/readyz"

    env_map = {item["name"]: item for item in container["env"]}
    assert env_map["RECALLKEEPER_DATABASE_URL"]["valueFrom"]["secretKeyRef"] == {
        "name": "prod-pg-dsn",
        "key": "url",
    }
    assert "value" not in env_map["RECALLKEEPER_DATABASE_URL"]
    assert env_map["RECALLKEEPER_DATA_DIR"]["value"] == "/tmp/recallkeeper"
    mount_paths = {m["mountPath"] for m in container["volumeMounts"]}
    assert "/tmp" in mount_paths
    assert "/data" not in mount_paths
    assert all("persistentVolumeClaim" not in vol for vol in pod_spec["volumes"])


def test_repo_sync_postgres_parity_and_subj_index_cap(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    agents = repo / "AGENTS.md"
    agents.write_text("## Retry policy\nEnable retries with timeout 30 seconds.\n", encoding="utf-8")
    (repo / "CLAUDE.md").write_text(
        "## Retries\nDisable retries with timeout 10 seconds.\n", encoding="utf-8"
    )
    pg = _FakePgRepoStore()
    r1 = repo_sync.sync_repo(pg, repo, check_conflicts=True)
    assert r1["imported"] == 2
    assert len(r1["conflicts"]) == 1
    assert pg.queries

    # Re-sync is idempotent.
    r2 = repo_sync.sync_repo(pg, repo)
    assert r2["skipped"] == 2 and r2["imported"] == 0 and r2["superseded"] == 0

    # Heading rename retires vanished row via Postgres LIKE ESCAPE query.
    agents.write_text("## Backoff policy\nEnable retries with timeout 30 seconds.\n", encoding="utf-8")
    r3 = repo_sync.sync_repo(pg, repo)
    assert r3["imported"] == 1 and r3["retired"] == 1

    # Verify subj_index bucket cap (<= 64) skips oversized token buckets.
    pg_big = _FakePgRepoStore()
    for i in range(65):
        pg_big.remember_detailed(
            f"Enable deploy target alpha-{i} timeout {10 + i} seconds.",
            "rule",
            "system",
            subject=f"deploy-alpha-{i}",
            source_ref=f"repo:file-{i}.md",
        )
    conflicts = repo_sync._detect_conflicts(pg_big, WriteScope("shared"), {}, set())
    # All 65 rows share subject tokens 'deploy' and 'alpha' (bucket len 65 > 64).
    assert conflicts == []


def test_cmd_oauth_revoke_uses_postgres_store_and_closes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    calls: list[tuple[str, Any]] = []

    class _FakeOAuth:
        def __init__(self, dsn: str) -> None:
            calls.append(("init", dsn))

        def revoke(self, target: str) -> int:
            calls.append(("revoke", target))
            if target == "missing":
                return 0
            if target == "corrupt":
                raise ValueError("bad json")
            return 2

        def close(self) -> None:
            calls.append(("close", None))

    import recallkeeper_mcp.oauth_store as oauth_mod

    monkeypatch.setattr(oauth_mod, "PostgresOAuthStore", _FakeOAuth, raising=False)
    monkeypatch.setenv("RECALLKEEPER_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("RECALLKEEPER_DATABASE_URL", "postgresql://rk:pw@127.0.0.1:5432/rk")

    args_ok = type("A", (), {"target": "grant-1"})()
    assert cli.cmd_oauth_revoke(args_ok) == 0
    assert "Revoked 2 OAuth grant(s)." in capsys.readouterr().out
    assert calls[-1] == ("close", None)

    args_miss = type("A", (), {"target": "missing"})()
    assert cli.cmd_oauth_revoke(args_miss) == 2
    assert calls[-1] == ("close", None)

    args_bad = type("A", (), {"target": "corrupt"})()
    assert cli.cmd_oauth_revoke(args_bad) == 2
    assert calls[-1] == ("close", None)


def test_release_workflow_container_publish_and_ci_postgres() -> None:
    release_path = ROOT / ".github" / "workflows" / "release.yml"
    release_data: dict[Any, Any] = yaml.safe_load(release_path.read_text(encoding="utf-8"))
    cp = release_data["jobs"]["container-publish"]
    assert cp["needs"] == "build"
    cond = str(cp["if"])
    assert "!github.event.repository.private" in cond
    assert "vars.GHCR_PUBLISH_ENABLED != 'false'" in cond
    assert cp["permissions"] == {"contents": "read", "packages": "write"}

    uses_list = [step.get("uses", "") for step in cp["steps"]]
    assert "docker/setup-qemu-action@v3" in uses_list
    assert "docker/setup-buildx-action@v3" in uses_list
    assert "docker/login-action@v3" in uses_list
    assert "docker/build-push-action@v6" in uses_list
    for step in cp["steps"]:
        if "run" in step:
            assert "${{" not in str(step["run"]), step.get("name")

    push_step = next(s for s in cp["steps"] if s.get("uses") == "docker/build-push-action@v6")
    with_cfg = push_step["with"]
    assert with_cfg["platforms"] == "linux/amd64,linux/arm64"
    assert with_cfg["push"] is True
    assert "PREBAKE_EMBEDDINGS=1" in str(with_cfg["build-args"])
    tags = str(with_cfg["tags"])
    assert "ghcr.io/bigdeed/recallkeeper:${{ steps.meta.outputs.version }}" in tags
    assert "ghcr.io/bigdeed/recallkeeper:latest" in tags

    ci_path = ROOT / ".github" / "workflows" / "ci.yml"
    ci_data: dict[Any, Any] = yaml.safe_load(ci_path.read_text(encoding="utf-8"))
    pg_job = ci_data["jobs"]["postgres"]
    assert pg_job["services"]["postgres"]["image"] == "pgvector/pgvector:pg16"
    assert any("tests/test_v100_postgres_live.py" in str(s.get("run", "")) for s in pg_job["steps"])
    assert any("--no-sync" in str(s.get("run", "")) for s in pg_job["steps"])


def test_action_yml_valid_and_injection_safe() -> None:
    action_path = ROOT / "action.yml"
    data: dict[Any, Any] = yaml.safe_load(action_path.read_text(encoding="utf-8"))
    assert data["name"] == "Recallkeeper Sync Repo"
    assert data["runs"]["using"] == "composite"
    inputs = data["inputs"]
    for key in (
        "repo-path",
        "project",
        "team",
        "approve-decisions",
        "dry-run",
        "check-conflicts",
        "database-url",
        "profile-path",
        "python-version",
        "install-spec",
    ):
        assert key in inputs, key
    assert inputs["repo-path"]["default"] == "."
    assert inputs["approve-decisions"]["default"] == "false"
    assert inputs["dry-run"]["default"] == "true"
    assert inputs["check-conflicts"]["default"] == "true"
    assert inputs["python-version"]["default"] == "3.12"
    # GitHub Actions disallows expressions in action.yml input defaults.
    for key, spec in inputs.items():
        assert "${{" not in str(spec.get("default", "")), key

    steps = data["runs"]["steps"]
    all_env: dict[str, Any] = {}
    for step in steps:
        run_block = step.get("run")
        if run_block is not None:
            assert "${{" not in str(run_block), step.get("name")
            all_env.update(step.get("env") or {})

    for env_key in (
        "INPUT_INSTALL_SPEC",
        "INPUT_REPO_PATH",
        "INPUT_PROJECT",
        "INPUT_TEAM",
        "INPUT_APPROVE_DECISIONS",
        "INPUT_DRY_RUN",
        "INPUT_CHECK_CONFLICTS",
        "INPUT_DATABASE_URL",
        "INPUT_PROFILE_PATH",
    ):
        assert env_key in all_env, env_key

    install_run = str(steps[1]["run"])
    assert "psycopg[binary]>=3.1,<4" in install_run
    sync_run = str(steps[2]["run"])
    assert "parse_bool" in sync_run
    assert 'echo "$INPUT_DATABASE_URL"' not in sync_run
    assert 'printf \'%s\\n\' "$INPUT_DATABASE_URL"' not in sync_run


def test_wave3_cli_ops_files_have_no_em_or_en_dashes() -> None:
    for path in (
        ROOT / "src" / "recallkeeper_mcp" / "repo_sync.py",
        ROOT / "src" / "recallkeeper_mcp" / "cli.py",
        ROOT / ".github" / "workflows" / "release.yml",
        ROOT / ".github" / "workflows" / "ci.yml",
        ROOT / "action.yml",
        HELM_DIR / "values.yaml",
        HELM_DIR / "templates" / "statefulset.yaml",
        HELM_DIR / "templates" / "deployment.yaml",
        ROOT / "tests" / "test_v050_packaging_ops.py",
        ROOT / "tests" / "test_v100_postgres_live.py",
        Path(__file__),
    ):
        text = path.read_text(encoding="utf-8")
        assert "\u2014" not in text and "\u2013" not in text, path
