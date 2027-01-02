"""Live PostgreSQL + pgvector integration tests (run in CI postgres job).

Cleanly skipped when RECALLKEEPER_TEST_POSTGRES_URL is not set.
"""

from __future__ import annotations

import base64
import concurrent.futures
import hashlib
import json
import math
import os
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest

PG_URL = (os.environ.get("RECALLKEEPER_TEST_POSTGRES_URL") or "").strip()
if not PG_URL:
    pytest.skip("RECALLKEEPER_TEST_POSTGRES_URL is not set", allow_module_level=True)

psycopg = pytest.importorskip("psycopg")

from recallkeeper_mcp import bundles, cli, compliance, crypto_at_rest, repo_sync, server  # noqa: E402
from recallkeeper_mcp.auth import FileTokenVerifier, generate_token  # noqa: E402
from recallkeeper_mcp.client_policy import ClientPolicy, get_policy, install_policies  # noqa: E402
from recallkeeper_mcp.config import load_settings  # noqa: E402
from recallkeeper_mcp.oauth_store import PostgresOAuthStore  # noqa: E402
from recallkeeper_mcp.policy_enforcement import policy_test_override  # noqa: E402
from recallkeeper_mcp.postgres_backend import PostgresMemoryStore  # noqa: E402
from recallkeeper_mcp.postgres_pool import PostgresConnectionPool  # noqa: E402
from recallkeeper_mcp.rate_limit import PostgresRateLimitBackend  # noqa: E402
from recallkeeper_mcp.scopes import WriteScope, call_scope  # noqa: E402
from recallkeeper_mcp.site_profile import write_private_atomic  # noqa: E402
from recallkeeper_mcp.toolsets import ALL_TOOLS  # noqa: E402


class _HashEmbeddings:
    """Deterministic unit-normalized 384-dim embedder with zero network/model access."""

    enabled = True
    dimension = 384
    model_name = "hash-test-384"

    def _vec(self, text: str) -> list[float]:
        out = [0.0] * self.dimension
        words = [w.strip(".,:;!?()[]{}").lower() for w in text.split() if w.strip()]
        if not words:
            words = ["empty"]
        for word in words:
            digest = hashlib.sha256(word.encode("utf-8")).digest()
            slot = int.from_bytes(digest[:2], "big") % self.dimension
            sign = 1.0 if digest[2] & 1 else -1.0
            out[slot] += sign
        norm = math.sqrt(sum(v * v for v in out)) or 1.0
        return [v / norm for v in out]

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_one(self, text: str) -> list[float]:
        return self._vec(text)


_TABLES = (
    "memory_entities",
    "entity_relations",
    "pending_review",
    "audit_runs",
    "ingest_log",
    "feedback",
    "auto_changes",
    "summary_state",
    "rejected_values",
    "access_audit_log",
    "oauth_state",
    "rate_limit_hits",
    "memories",
    "entities",
)


def _truncate_all(url: str) -> None:
    with psycopg.connect(url, autocommit=True) as conn:
        for table in _TABLES:
            exists = conn.execute("SELECT to_regclass(%s)", (f"public.{table}",)).fetchone()
            if exists and exists[0] is not None:
                conn.execute(f"TRUNCATE TABLE {table} RESTART IDENTITY CASCADE")


@pytest.fixture()
def pg_store() -> Iterator[PostgresMemoryStore]:
    store = PostgresMemoryStore(PG_URL, _HashEmbeddings(), init_schema=True, vector_dim=384)
    _truncate_all(PG_URL)
    try:
        yield store
    finally:
        store.close()
        _truncate_all(PG_URL)


def _parse_tool_result(result: Any) -> Any:
    if isinstance(result, tuple) and len(result) == 2:
        content, structured = result
        if structured is not None:
            return structured
        if content and hasattr(content[0], "text"):
            return json.loads(content[0].text)
    if isinstance(result, dict):
        return result
    if isinstance(result, list) and result and hasattr(result[0], "text"):
        return json.loads(result[0].text)
    return result


def test_pgvector_hybrid_rrf_recall_and_visibility(pg_store: PostgresMemoryStore) -> None:
    pg_store.add_entity("Acme Lab", etype="org", description="Internal lab")
    lex = pg_store.remember_detailed(
        "Deployment freeze begins Friday evening for acme-lab services.",
        "fact",
        "otto",
        subject="deploy-freeze",
        entities=["acme-lab"],
        client_id="fleet",
    )
    vec = pg_store.remember_detailed(
        "Release calendar locks production changes before the weekend.",
        "fact",
        "otto",
        subject="release-window",
        client_id="fleet",
    )
    pg_store.remember_detailed(
        "Cafeteria menu serves soup on Tuesdays.",
        "fact",
        "otto",
        subject="lunch",
        client_id="fleet",
    )
    med = pg_store.remember_detailed(
        "Patient allergy note for acme-lab coordinator.",
        "fact",
        "robin",
        subject="allergy",
        sensitivity="medical",
        entities=["acme-lab"],
        client_id="fleet",
    )

    hits = pg_store.recall("deployment freeze release calendar", limit=5, viewer="otto", client_id="fleet")
    hit_ids = [h["id"] for h in hits]
    assert lex["id"] in hit_ids[:2]
    assert vec["id"] in hit_ids[:3]
    assert med["id"] not in hit_ids

    # Entity-filtered recall, about, timeline, history, list_entities, stats all hide medical rows.
    install_policies({
        "limited": ClientPolicy(
            client_id="limited",
            allowed_bots=frozenset({"otto"}),
            owner_words=False,
            sensitivity_read=frozenset(),
            write=False,
            tools_denied=frozenset(),
        )
    })
    ent_hits = pg_store.recall("allergy", entity="acme-lab", viewer="otto", client_id="limited")
    assert all(h["id"] != med["id"] for h in ent_hits)
    about = pg_store.about("acme-lab", viewer="otto", client_id="limited")
    assert med["id"] not in json.dumps(about)
    timeline = pg_store.timeline("acme-lab", viewer="otto", client_id="limited")
    assert med["id"] not in json.dumps(timeline)
    with pytest.raises(ValueError):
        pg_store.history(med["id"], viewer="otto", client_id="limited")
    stats = pg_store.stats(viewer="otto", client_id="limited")
    assert stats["active"] >= 2

    # Unprivileged viewer attempting to query a medical-only entity gets denied / empty.
    pg_store.add_entity("Secret Clinic", etype="org", description="Restricted")
    pg_store.remember_detailed(
        "Private clinic appointment.",
        "fact",
        "robin",
        sensitivity="medical",
        entities=["secret-clinic"],
        client_id="fleet",
    )
    with pytest.raises(ValueError):
        pg_store.recall("appointment", entity="secret-clinic", viewer="otto", client_id="limited")


def test_pg_audit_chain_concurrency_legal_hold_and_purge(pg_store: PostgresMemoryStore) -> None:
    def _write_event(idx: int) -> None:
        s = PostgresMemoryStore(PG_URL, _HashEmbeddings(), init_schema=False, vector_dim=384)
        try:
            s.record_audit_event(
                client_id="fleet",
                action="mutate",
                tool="remember",
                detail=f"concurrent-{idx}",
                emit_sink=False,
            )
        finally:
            s.close()

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        futures = [pool.submit(_write_event, i) for i in range(18)]
        for fut in futures:
            fut.result()

    chain = compliance.verify_audit_chain(pg_store)
    assert chain["ok"] is True
    assert chain["entries"] == 18

    held = pg_store.remember_detailed(
        "Contract retention record for bob-live.",
        "decision",
        "robin",
        principal="bob-live",
        provenance="owner_words",
        client_id="fleet",
    )
    held_res = compliance.set_legal_hold(
        pg_store, held["id"], hold=True, reason="litigation", client_id="fleet", actor_bot="robin"
    )
    assert held_res["legal_hold"] is True

    with pytest.raises(ValueError):
        pg_store.forget(held["id"], "try delete", "robin", client_id="fleet")
    with pytest.raises(ValueError):
        pg_store.supersede_detailed(held["id"], "overwrite", "robin", client_id="fleet")
    with pytest.raises(ValueError):
        pg_store.hard_purge_detailed(held["id"])

    with pytest.raises(ValueError):
        compliance.purge_subject(
            pg_store, principal="bob-live", dry_run=False, client_id="fleet"
        )

    free = pg_store.remember_detailed(
        "Disposable preference for carol-live.",
        "preference",
        "otto",
        principal="carol-live",
        client_id="fleet",
    )
    dry = compliance.purge_subject(
        pg_store, principal="carol-live", dry_run=True, client_id="fleet"
    )
    assert dry.get("matched", dry.get("would_purge", 0)) >= 1
    purged = compliance.purge_subject(
        pg_store, principal="carol-live", dry_run=False, client_id="fleet"
    )
    assert purged.get("purged", 0) >= 1
    with pytest.raises(ValueError):
        pg_store.history(free["id"], viewer="robin", client_id="fleet")


@pytest.mark.asyncio
async def test_pg_full_26_tool_mcp_surface_and_asgi_http(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pg_store: PostgresMemoryStore
) -> None:
    data_dir = tmp_path / "pg_data"
    data_dir.mkdir(parents=True, exist_ok=True)
    tok_file = data_dir / "token"
    token = generate_token()
    write_private_atomic(tok_file, token + "\n")
    monkeypatch.setenv("RECALLKEEPER_DATA_DIR", str(data_dir))
    monkeypatch.setenv("RECALLKEEPER_TOKEN_FILE", str(tok_file))
    monkeypatch.setenv("RECALLKEEPER_DATABASE_URL", PG_URL)
    monkeypatch.setenv("RECALLKEEPER_TOOLSETS", "all")

    cfg = load_settings()
    verifier = FileTokenVerifier(cfg.token_file, cfg.tokens_dir)
    install_policies(verifier.policies)
    mcp = server.create_mcp_server(cfg, pg_store, verifier)
    app = server.build_http_app(mcp, cfg, pg_store)

    tools = await mcp.list_tools()
    assert {t.name for t in tools} == ALL_TOOLS

    headers = {"Authorization": f"Bearer {token}"}
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://testserver",
    ) as client:
        assert (await client.get("/livez")).status_code == 200
        assert (await client.get("/readyz")).status_code == 200
        health = await client.get("/health", headers=headers)
        assert health.status_code == 200
        metrics = await client.get("/metrics", headers=headers)
        assert metrics.status_code == 200
        assert (await client.post("/mcp", json={})).status_code == 401

    # Exercise all 26 MCP tools against live Postgres+pgvector under fleet policy context.
    with policy_test_override(get_policy("fleet")):
        rem = _parse_tool_result(
            await mcp.call_tool(
                "remember",
                {
                    "content": "Project alpha uses timeout 30 seconds.",
                    "kind": "rule",
                    "source_bot": "robin",
                    "subject": "alpha-timeout",
                    "project": "alpha",
                },
            )
        )
        mid = rem["id"]
        _parse_tool_result(await mcp.call_tool("bots", {}))
        _parse_tool_result(await mcp.call_tool("add_entity", {"name": "Alpha Svc", "type": "thing"}))
        _parse_tool_result(
            await mcp.call_tool("update_entity", {"entity": "alpha-svc", "description": "Core svc"})
        )
        _parse_tool_result(await mcp.call_tool("entities", {}))
        _parse_tool_result(await mcp.call_tool("about", {"entity": "alpha-svc"}))
        _parse_tool_result(await mcp.call_tool("timeline", {"subject": "alpha-svc"}))
        _parse_tool_result(await mcp.call_tool("recall", {"query": "alpha timeout"}))
        _parse_tool_result(await mcp.call_tool("ask", {"question": "What is the alpha timeout?"}))
        _parse_tool_result(await mcp.call_tool("brief", {}))
        _parse_tool_result(await mcp.call_tool("bubble", {"project": "alpha", "topic": "timeout"}))
        _parse_tool_result(await mcp.call_tool("decisions", {}))
        _parse_tool_result(await mcp.call_tool("history", {"id": mid}))
        _parse_tool_result(await mcp.call_tool("stats", {}))
        _parse_tool_result(
            await mcp.call_tool(
                "ingest",
                {
                    "items": [
                        {
                            "content": "Project alpha retries max 3 times.",
                            "kind": "fact",
                            "source_bot": "otto",
                            "source_ref": "ci:alpha:1",
                        }
                    ]
                },
            )
        )
        _parse_tool_result(await mcp.call_tool("run_audit", {}))
        _parse_tool_result(await mcp.call_tool("review_queue", {}))
        _parse_tool_result(await mcp.call_tool("review_cards", {}))
        _parse_tool_result(
            await mcp.call_tool("feedback", {"rating": "right", "about": "recall", "memory_id": mid})
        )
        _parse_tool_result(await mcp.call_tool("receipts", {}))
        _parse_tool_result(
            await mcp.call_tool(
                "set_sensitivity",
                {"id": mid, "sensitivity": "internal", "as_bot": "robin", "reason": "classify"},
            )
        )
        sup = _parse_tool_result(
            await mcp.call_tool(
                "supersede",
                {
                    "old_id": mid,
                    "new_content": "Project alpha uses timeout 45 seconds.",
                    "source_bot": "robin",
                },
            )
        )
        _parse_tool_result(
            await mcp.call_tool(
                "forget", {"id": sup["id"], "reason": "cleanup", "source_bot": "robin"}
            )
        )
        # Verify remaining review/undo tool entry points handle invalid/missing IDs cleanly.
        with pytest.raises(Exception):
            await mcp.call_tool(
                "resolve_review",
                {"id": 999999, "resolution": "dismissed", "resolved_by": "robin"},
            )
        with pytest.raises(Exception):
            await mcp.call_tool(
                "answer_card",
                {"card_id": "missing-card", "choice": "dismiss", "answered_by": "robin"},
            )
        with pytest.raises(Exception):
            await mcp.call_tool("undo", {"receipt_id": "missing-receipt", "as_bot": "robin"})

    # Confirm CLI Postgres guards exit 2 cleanly for SQLite-file-only commands.
    for argv in (
        ["recallkeeper", "backup"],
        ["recallkeeper", "restore", "--list"],
        ["recallkeeper", "migrate", "--rollback", "10", "--yes"],
    ):
        monkeypatch.setattr("sys.argv", argv)
        with pytest.raises(SystemExit) as exc:
            cli.main()
        assert exc.value.code == 2

    # Keep WriteScope import exercised if future scope tests expand here.
    assert WriteScope("project", "alpha").scope == "project"


def test_pg_sync_repo_live(tmp_path: Path, pg_store: PostgresMemoryStore) -> None:
    repo = tmp_path / "repo"
    repo.mkdir(parents=True, exist_ok=True)
    agents = repo / "AGENTS.md"
    agents.write_text("## Retry policy\nEnable retries with timeout 30 seconds.\n", encoding="utf-8")
    (repo / "CLAUDE.md").write_text(
        "## Retries\nDisable retries with timeout 10 seconds.\n", encoding="utf-8"
    )
    res1 = repo_sync.sync_repo(pg_store, repo, check_conflicts=True)
    assert res1["imported"] == 2
    assert len(res1["conflicts"]) == 1

    res2 = repo_sync.sync_repo(pg_store, repo)
    assert res2["skipped"] == 2 and res2["imported"] == 0 and res2["superseded"] == 0

    agents.write_text("## Backoff policy\nEnable retries with timeout 30 seconds.\n", encoding="utf-8")
    res3 = repo_sync.sync_repo(pg_store, repo)
    assert res3["imported"] == 1 and res3["retired"] == 1


def test_pg_pool_concurrent_reads() -> None:
    pool = PostgresConnectionPool(PG_URL, max_size=4, timeout_s=10.0)
    barrier = threading.Barrier(4)
    try:
        def _read_pid(_idx: int) -> int:
            with pool.connection() as conn:
                barrier.wait(timeout=10.0)
                row = conn.execute("SELECT pg_backend_pid()").fetchone()
                return int(row[0])

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
            pids = list(executor.map(_read_pid, range(4)))
        assert len(set(pids)) == 4
    finally:
        pool.close()


def test_pg_oauth_store_cross_replica_and_revoke() -> None:
    _truncate_all(PG_URL)
    store_a = PostgresOAuthStore(PG_URL)
    store_b = PostgresOAuthStore(PG_URL)
    try:
        redirect = "http://127.0.0.1:19999/callback"
        resource = "http://testserver/mcp"
        client = store_a.register_client({
            "redirect_uris": [redirect],
            "grant_types": ["authorization_code", "refresh_token"],
        })
        verifier = "v" * 48
        challenge = (
            base64.urlsafe_b64encode(hashlib.sha256(verifier.encode("ascii")).digest())
            .rstrip(b"=")
            .decode("ascii")
        )
        txn = store_a.create_transaction({
            "client_id": client["client_id"],
            "redirect_uri": redirect,
            "code_challenge": challenge,
            "resource": resource,
        })
        code = store_a.issue_code(txn["id"], "otto")
        assert code is not None

        tokens = store_b.exchange_code(
            client_id=client["client_id"],
            code=code,
            redirect_uri=redirect,
            code_verifier=verifier,
            resource=resource,
            expected_resource=resource,
        )
        assert "access_token" in tokens
        verified = store_a.verify_access(tokens["access_token"])
        assert verified is not None and verified[0] == "otto"

        assert store_b.revoke_bot("otto") == 1
        assert store_a.verify_access(tokens["access_token"]) is None
    finally:
        store_a.close()
        store_b.close()
        _truncate_all(PG_URL)


def test_pg_rate_limit_shared_window() -> None:
    _truncate_all(PG_URL)
    rl_a = PostgresRateLimitBackend(PG_URL)
    rl_b = PostgresRateLimitBackend(PG_URL)
    try:
        bucket = "client:live-shared"
        results = [
            rl_a.check_and_record(bucket, limit=3),
            rl_b.check_and_record(bucket, limit=3),
            rl_a.check_and_record(bucket, limit=3),
            rl_b.check_and_record(bucket, limit=3),
        ]
        assert results == [True, True, True, False]
    finally:
        rl_a.close()
        rl_b.close()
        _truncate_all(PG_URL)


def test_pg_v120_bitemporal_graph_encryption_and_pqc_bundle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pg_store: PostgresMemoryStore
) -> None:
    # (a) entity_relations creation and bi-temporal 1-hop entity_neighbors on live PG.
    pg_store.add_entity("pg-svc-a", etype="thing", description="Service A")
    pg_store.add_entity("pg-svc-b", etype="thing", description="Service B")
    rel_mem = pg_store.remember_detailed(
        "Service pg-svc-a calls pg-svc-b for payment checks.",
        "fact",
        "robin",
        entities=["pg-svc-a", "pg-svc-b"],
        created_at="2026-01-01T00:00:00+00:00",
        valid_from="2026-01-01",
        valid_until="2028-12-31",
        write_scope=WriteScope("project", "pg-pqc"),
        client_id="fleet",
    )
    pg_store.add_entity_relation(
        "pg-svc-a",
        "backs_up",
        "pg-svc-b",
        memory_id=rel_mem["id"],
        created_at="2026-01-01T00:00:00+00:00",
        valid_from="2026-01-01",
        valid_until="2028-12-31",
        viewer="robin",
        client_id="fleet",
    )
    in_window = pg_store.entity_neighbors(
        "pg-svc-a",
        hops=1,
        as_of="2026-06-01",
        viewer="robin",
        client_id="fleet",
    )
    assert any(item["entity"] == "pg-svc-b" and item["relation"] == "backs_up" for item in in_window)
    out_of_window = pg_store.entity_neighbors(
        "pg-svc-a",
        hops=1,
        as_of="2025-01-01",
        viewer="robin",
        client_id="fleet",
    )
    assert out_of_window == []

    # (b) AES-256-GCM encryption for medical sensitivity at rest in Postgres.
    enc_key_path = tmp_path / "pg_enc.key"
    crypto_at_rest.generate_key_file(enc_key_path, kid="k1")
    monkeypatch.setenv("RECALLKEEPER_ENCRYPTION_KEY_FILE", str(enc_key_path))
    med_marker = "PGENC_99182"
    med = pg_store.remember_detailed(
        f"Patient clinical marker {med_marker} dosage is 10 mg.",
        "fact",
        "robin",
        sensitivity="medical",
        write_scope=WriteScope("project", "pg-pqc"),
        client_id="fleet",
    )
    with psycopg.connect(PG_URL) as conn:
        raw_content = conn.execute(
            "SELECT content FROM memories WHERE id = %s", (med["id"],)
        ).fetchone()[0]
    assert isinstance(raw_content, str) and raw_content.startswith("rkenc:v1:")
    assert med_marker not in raw_content

    with call_scope("pg-pqc", None):
        med_hits = pg_store.recall(
            "Patient clinical marker dosage",
            limit=5,
            viewer="robin",
            client_id="fleet",
        )
    assert any(h["id"] == med["id"] and med_marker in h["content"] for h in med_hits)

    # (c) Default Hybrid PQC encrypted .rkbundle export -> verify -> import on live PG.
    bundle_marker = "PGBUNDLE_7731"
    pg_store.remember_detailed(
        f"Postgres hybrid bundle marker {bundle_marker} verified.",
        "fact",
        "robin",
        write_scope=WriteScope("project", "pg-pqc"),
        client_id="fleet",
    )
    sig_priv = tmp_path / "sig_priv.json"
    sig_pub = tmp_path / "sig_pub.json"
    kem_priv = tmp_path / "kem_priv.json"
    kem_pub = tmp_path / "kem_pub.json"
    bundle_path = tmp_path / "pg_export.rkbundle"
    bundles.generate_bundle_keypair(sig_priv, sig_pub, algorithm="hybrid-mldsa87-ed25519")
    bundles.generate_bundle_kem_keypair(kem_priv, kem_pub, algorithm="hybrid-mlkem1024-x25519")
    bundles.export_bundle(
        pg_store,
        bundle_path,
        signing_key_path=sig_priv,
        project="pg-pqc",
        client_id="fleet",
        encrypt_to_public_key_path=kem_pub,
    )
    raw_bundle = bundle_path.read_bytes()
    assert bundle_marker.encode("utf-8") not in raw_bundle
    assert med_marker.encode("utf-8") not in raw_bundle

    outer = bundles.verify_bundle(bundle_path, verify_key_path=sig_pub)
    assert outer["valid"] is True and outer["encrypted"] is True
    assert outer["decrypted_verified"] is False
    full = bundles.verify_bundle(
        bundle_path, verify_key_path=sig_pub, decrypt_key_path=kem_priv
    )
    assert full["valid"] is True and full["decrypted_verified"] is True

    _truncate_all(PG_URL)
    imported = bundles.import_bundle(
        pg_store,
        bundle_path,
        verify_key_path=sig_pub,
        decrypt_key_path=kem_priv,
        client_id="fleet",
    )
    assert imported["verified"] is True and imported["encrypted"] is True
    assert imported["memories_imported"] == 2
    assert imported["relations_imported"] >= 1
    with call_scope("pg-pqc", None):
        after_hits = pg_store.recall(
            bundle_marker,
            limit=5,
            viewer="robin",
            client_id="fleet",
        )
    assert any(bundle_marker in h["content"] for h in after_hits)
    after_nb = pg_store.entity_neighbors(
        "pg-svc-a",
        hops=1,
        viewer="robin",
        client_id="fleet",
    )
    assert any(item["entity"] == "pg-svc-b" and item["relation"] == "backs_up" for item in after_nb)
