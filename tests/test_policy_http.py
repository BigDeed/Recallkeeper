"""End-to-end policy tests over real HTTP.

Path under test: HTTP request with a Bearer header -> FileTokenVerifier -> auth context ->
get_current_policy -> tool. No policy override is used anywhere in this file. Tokens are
files on disk, the verifier is built from them, and every call is a JSON-RPC tools/call.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from starlette.testclient import TestClient

from recallkeeper_mcp.auth import FileTokenVerifier, generate_token
from recallkeeper_mcp.config import Settings
from recallkeeper_mcp.embeddings import EmbeddingService
from recallkeeper_mcp.server import create_mcp_server
from recallkeeper_mcp.store import MemoryStore

ACCEPT = "application/json, text/event-stream"
MEDICAL = "Jonah pediatrician is Meadowlark"
KEY_REF = "https://x.test/?token=sk-abcdef0123456789abcdef"
CHAT_ID = "1234567812345670"  # 16 digits, passes Luhn: must not be mistaken for a card

CLIENTS = ("fleet", "claude-code", "ro", "helper", "robin", "denier", "gardener", "nobrief")
DENIED = ["recall", "stats", "remember", "bubble"]


def _write_token(path: Path, value: str) -> None:
    path.write_text(value + "\n", encoding="utf-8")
    path.chmod(0o600)


def _write_policy(path: Path, body: dict[str, Any]) -> None:
    path.write_text(json.dumps(body), encoding="utf-8")


@dataclass
class Env:
    data: Path
    settings: Settings
    tokens: dict[str, str]
    store: MemoryStore
    http: TestClient

    def rpc(self, token: str | None, method: str, params: dict | None = None, rid: int = 1):
        headers = {"Accept": ACCEPT, "Content-Type": "application/json"}
        if token is not None:
            headers["Authorization"] = f"Bearer {token}"
        body = {"jsonrpc": "2.0", "id": rid, "method": method, "params": params or {}}
        return self.http.post("/mcp", json=body, headers=headers)

    def init(self, token: str | None):
        return self.rpc(
            token,
            "initialize",
            {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "test", "version": "0"},
            },
        )

    def call(self, client: str, tool: str, **args: Any) -> "Result":
        token = self.tokens[client]
        assert self.init(token).status_code == 200
        resp = self.rpc(token, "tools/call", {"name": tool, "arguments": args}, rid=2)
        return Result(resp)

    def ok(self, client: str, tool: str, **args: Any) -> dict[str, Any]:
        res = self.call(client, tool, **args)
        assert not res.is_error, f"{client}.{tool} failed: {res.text}"
        return res.data

    def row(self, memory_id: str) -> dict:
        r = self.store._conn.execute("SELECT * FROM memories WHERE id = ?", (memory_id,)).fetchone()
        return dict(r)

    def count(self) -> int:
        return self.store._conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]


class Result:
    def __init__(self, resp) -> None:
        self.status = resp.status_code
        assert self.status == 200, resp.text
        payload = _parse_body(resp)
        assert "error" not in payload, payload
        self.payload = payload["result"]
        self.is_error = bool(self.payload.get("isError"))
        self.text = " ".join(c.get("text", "") for c in self.payload.get("content", []))
        structured = self.payload.get("structuredContent")
        if structured is None and not self.is_error and self.text:
            try:
                structured = json.loads(self.text)
            except ValueError:
                structured = {}
        self.data: dict[str, Any] = structured or {}

    def dump(self) -> str:
        return json.dumps(self.payload)


def _parse_body(resp) -> dict:
    ctype = resp.headers.get("content-type", "")
    if "text/event-stream" in ctype:
        for line in resp.text.splitlines():
            if line.startswith("data:"):
                return json.loads(line[5:].strip())
        raise AssertionError(f"no data line in SSE body: {resp.text!r}")
    return resp.json()


def _build(tmp_path: Path, *, bad_primary_sidecar: bool = False) -> Iterator[Env]:
    data = tmp_path / "httpdata"
    data.mkdir()
    tokens_dir = data / "tokens"
    tokens_dir.mkdir()
    tokens_dir.chmod(0o700)
    primary = data / "token"
    values = {name: generate_token() for name in CLIENTS}
    _write_token(primary, values["fleet"])
    for name in CLIENTS[1:]:
        _write_token(tokens_dir / name, values[name])
    # A file named "fleet" in tokens/ must never be accepted as a client.
    values["fleet-file"] = generate_token()
    _write_token(tokens_dir / "fleet", values["fleet-file"])
    _write_policy(tokens_dir / "ro.policy.json", {"allowed_bots": ["claude-code"], "write": False})
    _write_policy(
        tokens_dir / "helper.policy.json",
        {"allowed_bots": ["juno"], "sensitivity_read": [], "write": True},
    )
    _write_policy(
        tokens_dir / "denier.policy.json",
        {"allowed_bots": ["claude-code"], "tools_denied": DENIED},
    )
    _write_policy(
        tokens_dir / "gardener.policy.json",
        {"allowed_bots": ["pike"], "write": True, "projects": ["garden"]},
    )
    _write_policy(
        tokens_dir / "nobrief.policy.json",
        {"allowed_bots": ["claude-code"], "tools_denied": ["brief"]},
    )
    if bad_primary_sidecar:
        _write_policy(data / "token.policy.json", {"write": "false"})

    settings = Settings(
        data_dir=data,
        token_file=primary,
        tokens_dir=tokens_dir,
        host="127.0.0.1",
        port=47991,  # unused in this test: TestClient does not bind a port
        max_content_bytes=65536,
        rate_limit_per_minute=1000,
    )
    store = MemoryStore(
        data / "recallkeeper.db", EmbeddingService(model_name="disabled", enabled=False, _model=None)
    )
    verifier = FileTokenVerifier(primary, tokens_dir)
    mcp = create_mcp_server(settings, store, verifier=verifier)
    app = mcp.streamable_http_app()
    with TestClient(app, base_url="http://127.0.0.1") as http:
        yield Env(data=data, settings=settings, tokens=values, store=store, http=http)
    store.close()


@pytest.fixture
def env(tmp_path: Path) -> Iterator[Env]:
    yield from _build(tmp_path)


@pytest.fixture
def env_bad_primary(tmp_path: Path) -> Iterator[Env]:
    yield from _build(tmp_path, bad_primary_sidecar=True)


@pytest.fixture
def seeded(env: Env) -> Env:
    """A hidden medical row written by juno, seeded through the fleet token."""
    out = env.ok("fleet", "remember", content=MEDICAL, kind="fact", source_bot="juno")
    assert env.row(out["id"])["sensitivity"] == "medical"
    env.hidden_id = out["id"]  # type: ignore[attr-defined]
    return env


# ------------------------------------------------------------------ authentication


def test_no_authorization_header_is_401(env: Env) -> None:
    assert env.init(None).status_code == 401


def test_unauthenticated_401_is_a_plain_bearer_challenge(env: Env) -> None:
    """A 401 that advertises resource_metadata makes Claude start OAuth, even when the
    user configured a static bearer token. The challenge must be Bearer only."""
    resp = env.init(None)
    assert resp.status_code == 401
    www = resp.headers.get("www-authenticate", "")
    assert www.startswith("Bearer")
    assert "resource_metadata" not in www.lower()
    wrong = env.init("wrong-token")
    assert wrong.status_code == 401
    assert "resource_metadata" not in wrong.headers.get("www-authenticate", "").lower()


def test_oauth_protected_resource_metadata_is_not_served(env: Env) -> None:
    """FastMCP would serve a placeholder issuer here; Claude would try to sign in to it."""
    for path in (
        "/.well-known/oauth-protected-resource",
        "/.well-known/oauth-protected-resource/mcp",
    ):
        resp = env.http.get(path)
        assert resp.status_code == 404, (path, resp.status_code, resp.text[:200])


def test_wrong_token_is_401(env: Env) -> None:
    assert env.init("wrong-token").status_code == 401
    assert env.init(env.tokens["fleet"] + "x").status_code == 401


@pytest.mark.parametrize("client", CLIENTS)
def test_each_valid_token_initializes(env: Env, client: str) -> None:
    resp = env.init(env.tokens[client])
    assert resp.status_code == 200
    assert _parse_body(resp)["result"]["serverInfo"]["name"] == "recallkeeper-mcp"


def test_tokens_fleet_file_is_not_a_client(env: Env) -> None:
    assert env.init(env.tokens["fleet-file"]).status_code == 401
    assert env.init(env.tokens["fleet"]).status_code == 200


def test_invalid_primary_sidecar_denies_fleet_only(env_bad_primary: Env) -> None:
    env = env_bad_primary
    assert env.init(env.tokens["fleet"]).status_code == 401
    assert env.init(env.tokens["claude-code"]).status_code == 200
    out = env.ok("claude-code", "remember", content="Still works", kind="fact", source_bot="claude-code")
    assert out["id"]


# ------------------------------------------------------------------ G1 bypasses over HTTP


def test_restricted_client_cannot_declassify_and_hidden_row_looks_missing(seeded: Env) -> None:
    env = seeded
    hidden = env.hidden_id  # type: ignore[attr-defined]
    # helper acts as juno and can see juno's own row, but may not move it out of medical.
    res = env.call("helper", "set_sensitivity", id=hidden, sensitivity="normal", as_bot="juno")
    assert res.is_error and "may only change sensitivity" in res.text
    assert env.row(hidden)["sensitivity"] == "medical"
    # A medical row written by someone else is invisible to helper and looks missing.
    other = env.ok(
        "fleet", "remember", content="Remy dentist is Bayside", kind="fact", source_bot="quartermaster"
    )["id"]
    assert env.row(other)["sensitivity"] == "medical"
    res = env.call("helper", "set_sensitivity", id=other, sensitivity="normal", as_bot="juno")
    missing = env.call("helper", "set_sensitivity", id="no-such-id", sensitivity="normal", as_bot="juno")
    assert res.is_error and missing.is_error and "not found" in res.text.lower()
    assert res.text.replace(other, "X") == missing.text.replace("no-such-id", "X")
    assert env.row(other)["sensitivity"] == "medical"
    # The fleet token may still correct it.
    env.ok("fleet", "set_sensitivity", id=hidden, sensitivity="normal", as_bot="robin")
    assert env.row(hidden)["sensitivity"] == "normal"


def test_supersede_id_of_hidden_row_fails_and_row_stays_active(seeded: Env) -> None:
    env = seeded
    hidden = env.hidden_id  # type: ignore[attr-defined]
    before = env.count()
    res = env.call(
        "claude-code", "remember",
        content="Jonah goes to a new clinic", kind="fact", source_bot="claude-code",
        supersedes_id=hidden,
    )
    assert res.is_error
    assert env.row(hidden)["superseded_by"] is None
    assert env.count() == before
    fleet_view = env.ok("fleet", "recall", query="Meadowlark", as_bot="juno")["results"]
    assert hidden in [r["id"] for r in fleet_view]


def test_rule_for_owner_without_owner_words_is_stored_as_inferred_note(env: Env) -> None:
    # The robin token has no sidecar, so it has no owner_words. Provenance is omitted.
    out = env.ok(
        "robin", "remember", content="Always pay the HOA on the 5th", kind="rule", source_bot="robin"
    )
    row = env.row(out["id"])
    assert row["provenance"] == "bot_inferred"
    assert row["note"] == 1 and row["kind"] == "fact"
    assert out["kind"] == "note"
    # A token that may not act as robin cannot use source_bot=robin at all.
    res = env.call(
        "claude-code", "remember", content="Always pay gas on the 3rd", kind="rule", source_bot="robin"
    )
    assert res.is_error and "may not use" in res.text
    # The fleet token keeps owner_words for the same call.
    out3 = env.ok(
        "fleet", "remember", content="Always pay power on the 12th", kind="rule", source_bot="robin"
    )
    assert env.row(out3["id"])["provenance"] == "owner_words"
    assert env.row(out3["id"])["kind"] == "rule"


def test_identical_text_to_hidden_row_gets_new_id(seeded: Env) -> None:
    env = seeded
    hidden = env.hidden_id  # type: ignore[attr-defined]
    out = env.ok("claude-code", "remember", content=MEDICAL, kind="fact", source_bot="claude-code")
    assert out["id"] != hidden
    assert hidden not in json.dumps(out)
    item = {"content": MEDICAL + " ", "source_ref": "j:9", "source_bot": "claude-code"}
    dry = env.call("claude-code", "ingest", items=[{**item, "content": MEDICAL}], dry_run=True)
    assert not dry.is_error
    assert hidden not in dry.dump()
    # Fleet sees the exact duplicate in the same dry run.
    fleet_item = {"content": MEDICAL, "source_ref": "j:10", "source_bot": "juno"}
    fleet = env.ok("fleet", "ingest", items=[fleet_item], dry_run=True)
    assert fleet["results"][0]["outcome"] == "duplicate"


def test_update_entity_read_only_denied_even_for_dry_run(env: Env) -> None:
    env.ok("fleet", "add_entity", name="Pharmacy", type="thing")
    for dry_run in (True, False):
        res = env.call("ro", "update_entity", entity="pharmacy", add_aliases=["x"], dry_run=dry_run)
        assert res.is_error and "read-only" in res.text


def test_update_entity_report_omits_hidden_ids(env: Env) -> None:
    hidden = env.ok(
        "fleet", "remember", content="Dr Moss prescribed amoxicillin for Jonah",
        kind="fact", source_bot="juno",
    )["id"]
    visible = env.ok(
        "fleet", "remember", content="Moss Park has a new playground",
        kind="fact", source_bot="claude-code",
    )["id"]
    assert env.row(hidden)["sensitivity"] == "medical"
    env.ok("fleet", "add_entity", name="Pharmacy", type="thing")
    env.ok(
        "claude-code", "remember", content="Walk to the pharmacy",
        kind="fact", source_bot="claude-code", entities=["pharmacy"],
    )
    change = {"add_aliases": ["amoxicillin", "playground"]}
    fleet = env.ok("fleet", "update_entity", entity="pharmacy", dry_run=True, **change)
    assert set(fleet["affected_memory_ids"]) == {hidden, visible}
    for dry_run in (True, False):
        out = env.ok("claude-code", "update_entity", entity="pharmacy", dry_run=dry_run, **change)
        assert out["affected_memory_ids"] == [visible]
        assert hidden not in json.dumps(out)


def test_entities_and_stats_exclude_hidden_rows(seeded: Env) -> None:
    env = seeded
    env.ok("fleet", "remember", content="Jonah likes the red cup", kind="fact", source_bot="claude-code")

    def jonah(client: str) -> int:
        ents = env.ok(client, "entities")["entities"]
        return {e["id"]: e["memories"] for e in ents}["jonah"]

    assert jonah("fleet") == 2
    assert jonah("claude-code") == 1

    fleet = env.ok("fleet", "stats")
    restricted = env.ok("claude-code", "stats")
    assert fleet["by_sensitivity"] == {"medical": 1, "normal": 1}
    assert restricted["by_sensitivity"] == {"normal": 1}
    assert restricted["by_bot"] == {"claude-code": 1}
    assert fleet["by_bot"] == {"juno": 1, "claude-code": 1}


def _insert_flag(env: Env, memory_ids: list[str]) -> int:
    conn = env.store._conn
    conn.execute(
        "INSERT INTO pending_review (fingerprint, flag_type, severity, entity_id, memory_ids, "
        "summary, detail, status, created_at, last_seen_at) "
        "VALUES ('fp-http', 'stale_dated', 'medium', NULL, ?, 'stale thing', '{}', 'pending', "
        "'2026-01-01T00:00:00+00:00', '2026-01-01T00:00:00+00:00')",
        (json.dumps(memory_ids),),
    )
    conn.commit()
    return conn.execute("SELECT id FROM pending_review WHERE fingerprint = 'fp-http'").fetchone()[0]


def test_review_queue_and_resolve_review_hide_flag_on_hidden_row(seeded: Env) -> None:
    env = seeded
    hidden = env.hidden_id  # type: ignore[attr-defined]
    rid = _insert_flag(env, [hidden])
    restricted = env.ok("claude-code", "review_queue", status="all", include_info=True)
    assert rid not in [f["id"] for f in restricted["items"]]
    # A restricted client gets no trace of the hidden flag, not even a count.
    assert restricted["hidden_restricted"] == 0 and restricted["counts"] == {}
    assert hidden not in json.dumps(restricted)
    anon = env.ok("fleet", "review_queue", status="all", include_info=True)
    assert rid not in [f["id"] for f in anon["items"]] and anon["hidden_restricted"] >= 1
    res = env.call("claude-code", "resolve_review", id=rid, resolution="dismissed", resolved_by="claude-code")
    assert res.is_error and "No such review item" in res.text
    missing = env.call("claude-code", "resolve_review", id=99999, resolution="dismissed", resolved_by="claude-code")
    assert res.text.replace(str(rid), "N") == missing.text.replace("99999", "N")
    status = env.store._conn.execute("SELECT status FROM pending_review WHERE id = ?", (rid,)).fetchone()[0]
    assert status == "pending"
    fleet = env.ok("fleet", "review_queue", status="all", include_info=True, as_bot="robin")
    assert rid in [f["id"] for f in fleet["items"]]
    done = env.ok("fleet", "resolve_review", id=rid, resolution="dismissed", resolved_by="robin")
    assert done["status"] == "dismissed"


def test_review_flag_from_run_audit_is_hidden(env: Env) -> None:
    env.ok(
        "fleet", "remember", content="Remy pediatrician paperwork due 2020-01-01",
        kind="fact", source_bot="quartermaster",
    )
    env.ok("fleet", "run_audit")
    fleet = env.ok("fleet", "review_queue", status="all", include_info=True, as_bot="robin")
    flag = [f for f in fleet["items"] if f["flag_type"] == "stale_dated"]
    assert flag
    helper = env.ok("helper", "review_queue", status="all", include_info=True)
    assert flag[0]["id"] not in [f["id"] for f in helper["items"]]
    res = env.call("helper", "resolve_review", id=flag[0]["id"], resolution="resolved", resolved_by="juno")
    assert res.is_error and "No such review item" in res.text


def test_audit_counts_are_scoped_for_restricted_client(env: Env) -> None:
    env.ok(
        "fleet", "remember", content="Remy pediatrician paperwork due 2020-01-01",
        kind="fact", source_bot="quartermaster",
    )
    restricted = env.ok("claude-code", "run_audit")
    assert {k: restricted[k] for k in ("found", "new", "obsolete", "by_type", "pending_total")} == {
        "found": 0, "new": 0, "obsolete": 0, "by_type": {}, "pending_total": 0,
    }
    fleet = env.ok("fleet", "run_audit")
    assert fleet["found"] >= 1 and fleet["pending_total"] >= 1
    queue = env.ok("claude-code", "review_queue", status="all", include_info=True)
    assert queue["counts"] == {} and queue["hidden_restricted"] == 0
    last = queue["last_run"]
    assert (last["flags_found"], last["flags_new"], last["flags_obsolete"]) == (0, 0, 0)
    stats = env.ok("claude-code", "stats")
    assert stats["pending_review"] == {} and stats["ingested"] == {}
    assert env.ok("fleet", "stats")["pending_review"] == {"pending": fleet["pending_total"]}


def test_health_is_liveness_only(seeded: Env) -> None:
    resp = seeded.http.get("/health")
    assert resp.status_code == 200
    assert set(resp.json()) == {"ok", "version", "embeddings_enabled", "database_present"}


def test_secret_source_ref_rejected_and_numeric_chat_id_accepted(env: Env) -> None:
    before = env.count()
    res = env.call(
        "claude-code", "remember", content="Webhook fired", kind="fact",
        source_bot="claude-code", source_ref=KEY_REF,
    )
    assert res.is_error and "secret" in res.text.lower()
    assert env.count() == before
    ok = env.ok(
        "claude-code", "remember", content="Chat note about lunch", kind="fact",
        source_bot="claude-code", source_ref=CHAT_ID,
    )
    assert env.row(ok["id"])["source_ref"] == CHAT_ID
    assert env.count() == before + 1


# ------------------------------------------------------------------ tools_denied, read-only, fleet


@pytest.mark.parametrize("tool", DENIED)
def test_tools_denied_blocks_over_http(env: Env, tool: str) -> None:
    args = {
        "recall": {"query": "x"},
        "stats": {},
        "remember": {"content": "denied write", "kind": "fact", "source_bot": "claude-code"},
        "bubble": {"project": "garden", "topic": "seedlings"},
    }[tool]
    res = env.call("denier", tool, **args)
    assert res.is_error and "may not call tool" in res.text
    assert env.count() == 0
    # An allowed tool still works for the same token.
    assert not env.call("denier", "bots").is_error


def test_read_only_token_cannot_write_but_can_read(env: Env) -> None:
    res = env.call("ro", "remember", content="nope", kind="fact", source_bot="claude-code")
    assert res.is_error and "read-only" in res.text
    assert env.count() == 0
    assert not env.call("ro", "recall", query="anything").is_error
    bubble = env.call("ro", "bubble", project="garden", topic="seedlings")
    assert not bubble.is_error
    assert set(bubble.data) == {"version", "status", "core", "details", "follow_up", "mode", "cursor"}
    assert bubble.data["mode"] == "full" and len(bubble.data["cursor"]) == 16


def test_bubble_over_http_returns_eligible_project_evidence(env: Env) -> None:
    env.ok(
        "fleet", "remember", content="Water the tomato seedlings twice a week",
        kind="fact", source_bot="pike", project="garden",
    )
    env.ok(
        "fleet", "remember", content="Never water the seedlings at night",
        kind="rule", source_bot="robin", provenance="owner_words", source_ref="chat:1",
        project="garden",
    )
    out = env.ok("fleet", "bubble", project="garden", topic="tomato seedlings")
    assert out["version"] == 1
    assert set(out) == {"version", "status", "core", "details", "follow_up", "mode", "cursor"}
    assert out["mode"] == "full" and len(out["cursor"]) == 16
    unchanged = env.ok("fleet", "bubble", project="garden", topic="tomato seedlings", since=out["cursor"])
    assert unchanged["mode"] == "unchanged" and unchanged["cursor"] == out["cursor"]
    assert unchanged["core"] == [] and unchanged["details"] == []
    assert out["status"] in {"ok", "partial"}
    assert "seedling" in json.dumps(out).lower()
    denied = env.call("denier", "bubble", project="garden", topic="tomato seedlings")
    assert denied.is_error and "may not call tool" in denied.text
    brief_denied = env.call("nobrief", "bubble", project="garden", topic="tomato seedlings")
    assert brief_denied.is_error and "may not call" in brief_denied.text
    wrong = env.call("gardener", "bubble", project="lab", topic="tomato seedlings")
    assert wrong.is_error and "may not use project" in wrong.text
    allowed = env.ok("gardener", "bubble", project="garden", topic="tomato seedlings")
    assert allowed["status"] in {"ok", "partial"}
    assert "seedling" in json.dumps(allowed).lower()


def test_fleet_as_owner_still_sees_medical_row(seeded: Env) -> None:
    env = seeded
    hidden = env.hidden_id  # type: ignore[attr-defined]
    seen = env.ok("fleet", "recall", query="Meadowlark", as_bot="robin")["results"]
    assert hidden in [r["id"] for r in seen]
    # Without as_bot, fleet recall hides it, and a restricted token never sees it.
    assert hidden not in [r["id"] for r in env.ok("fleet", "recall", query="Meadowlark")["results"]]
    assert env.ok("claude-code", "recall", query="Meadowlark")["results"] == []
    # A restricted token cannot claim a bot outside its policy to get at the row.
    res = env.call("claude-code", "recall", query="Meadowlark", as_bot="robin")
    assert res.is_error and "may not use" in res.text
