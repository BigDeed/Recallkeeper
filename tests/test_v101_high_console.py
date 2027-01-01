"""Regression tests for v1.0.1 H01: web_console POST mutations on non-SQLite backends."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from mcp.server.auth.provider import AccessToken
from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings
from starlette.testclient import TestClient

from recallkeeper_mcp.client_policy import ClientPolicy, install_policies
from recallkeeper_mcp.config import Settings
from recallkeeper_mcp.sensitivity import RESTRICTED as _RESTRICTED_TUPLE
from recallkeeper_mcp.web_console import CSRF_COOKIE, register_console_routes

RESTRICTED = frozenset(_RESTRICTED_TUPLE)


class _FakePgConsoleStore:
    """Minimal Postgres-style store (`db_path = None`, no SQLite private hooks)."""

    db_path: Path | None = None

    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []
        self.audit_events: list[dict[str, Any]] = []
        self.fail_next: str | None = None

    def stats(self, **kwargs: Any) -> dict[str, Any]:
        return {"by_kind": {"fact": 1}, "entities": 1, "embeddings_enabled": False}

    def review_cards(self, **kwargs: Any) -> dict[str, Any]:
        return {
            "cards": [
                {
                    "card_id": "c-pg-1",
                    "type": "conflict",
                    "topic": "Budget",
                    "headline": "Two notes disagree.",
                    "question": "Which is right?",
                    "answers": [],
                    "choices": [
                        {"key": "keep_all", "label": "Keep all", "result": "ok"},
                        {"key": "replace", "label": "Replace", "result": "ok"},
                    ],
                    "needs_text": ["replace"],
                }
            ],
            "pending_cards": 1,
        }

    def answer_card(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        if self.fail_next == "answer_card":
            self.fail_next = None
            raise ValueError("card under legal hold")
        self.calls.append(("answer_card", args, kwargs))
        return {"summary": "Answered on Postgres."}

    def receipts(self, **kwargs: Any) -> dict[str, Any]:
        return {
            "receipts": [
                {
                    "kind": "summary_built",
                    "when": "2026-06-01T00:00:00+00:00",
                    "description": "Folded notes.",
                    "undone": False,
                    "ref": {"receipt_id": "r-pg-1"},
                }
            ],
            "total": 1,
        }

    def undo(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        if self.fail_next == "undo":
            self.fail_next = None
            raise ValueError("receipt cannot be undone")
        self.calls.append(("undo", args, kwargs))
        return {"summary": "Undone on Postgres."}

    def record_audit_event(self, **kwargs: Any) -> dict[str, Any]:
        self.audit_events.append(dict(kwargs))
        return {"seq": len(self.audit_events), **kwargs}

    def verify_audit_chain(self) -> dict[str, Any]:
        return {
            "ok": True,
            "entries": len(self.audit_events),
            "head_hash": "0" * 64,
            "broken_at_seq": None,
            "reason": None,
        }

    def list_audit_events(self, **kwargs: Any) -> list[dict[str, Any]]:
        return list(reversed(self.audit_events))


def _csrf_from_html(body: str) -> str:
    marker = 'name="csrf_token" value="'
    idx = body.index(marker) + len(marker)
    return body[idx : body.index('"', idx)]


def test_console_card_answer_and_undo_work_on_non_sqlite_store(tmp_path: Path) -> None:
    data = tmp_path / "data"
    data.mkdir(exist_ok=True)
    tok = data / "token"
    tok.write_text("fleet-tok-val\n", encoding="utf-8")
    settings = Settings(
        data_dir=data,
        token_file=tok,
        host="127.0.0.1",
        port=47910,
        max_content_bytes=65_536,
        rate_limit_per_minute=1000,
        console_enabled=True,
    )
    pg = _FakePgConsoleStore()
    install_policies(
        {
            "fleet": ClientPolicy(
                client_id="fleet",
                allowed_bots=frozenset({"robin"}),
                owner_words=True,
                sensitivity_read=RESTRICTED,
                write=True,
                tools_denied=frozenset(),
                principal="owner-p",
                role="admin",
            )
        }
    )
    try:
        class _FakeVerifier:
            async def verify_token(self, token: str):
                if token != "tok-fleet":
                    return None
                return AccessToken(token=token, client_id="fleet", scopes=[])

        ts = TransportSecuritySettings(
            enable_dns_rebinding_protection=True,
            allowed_hosts=["127.0.0.1", "127.0.0.1:*"],
            allowed_origins=["http://127.0.0.1:*"],
        )
        mcp = FastMCP("test", transport_security=ts)
        registered = frozenset({"stats", "review_cards", "answer_card", "receipts", "undo"})

        async def db_read(fn, *a, **kw):
            return fn(*a, **kw)

        async def db_write(fn, *a, **kw):
            return fn(*a, **kw)

        register_console_routes(
            mcp,
            settings,
            pg,
            _FakeVerifier(),
            registered=registered,
            db_read=db_read,
            db_write=db_write,
        )
        with TestClient(mcp.streamable_http_app(), base_url="http://127.0.0.1:47910") as c:
            page = c.get("/console/login")
            login = c.post(
                "/console/login",
                data={"token": "tok-fleet", "csrf_token": _csrf_from_html(page.text)},
                follow_redirects=False,
            )
            assert login.status_code == 303
            csrf = c.cookies.get(CSRF_COOKIE)

            # Card answer (replace exercises skipping SQLite-only _embed_foreground).
            r_ans = c.post(
                "/console/cards/c-pg-1/answer",
                data={"csrf_token": csrf, "choice": "replace", "new_text": "Budget is $500"},
            )
            assert r_ans.status_code == 200
            assert "Answered on Postgres." in r_ans.text

            # Receipt undo.
            r_undo = c.post("/console/receipts/r-pg-1/undo", data={"csrf_token": csrf})
            assert r_undo.status_code == 200
            assert "Undone on Postgres." in r_undo.text

            # Backend ValueError returns 400 and does not emit an audit event.
            pg.fail_next = "answer_card"
            r_err = c.post(
                "/console/cards/c-pg-1/answer",
                data={"csrf_token": csrf, "choice": "keep_all"},
            )
            assert r_err.status_code == 400
            assert "legal hold" in r_err.text

            pg.fail_next = "undo"
            r_uerr = c.post("/console/receipts/r-pg-1/undo", data={"csrf_token": csrf})
            assert r_uerr.status_code == 400
            assert "cannot be undone" in r_uerr.text

        assert [name for name, _, _ in pg.calls] == ["answer_card", "undo"]
        ans_args, ans_kw = pg.calls[0][1], pg.calls[0][2]
        assert ans_args == ("c-pg-1", "replace", "robin")
        assert ans_kw["new_text"] == "Budget is $500"
        assert ans_kw["client_id"] == "fleet"

        undo_args, undo_kw = pg.calls[1][1], pg.calls[1][2]
        assert undo_args == ("r-pg-1",)
        assert undo_kw == {"client_id": "fleet", "viewer": "robin"}

        assert len(pg.audit_events) == 2
        assert pg.audit_events[0]["action"] == "answer_card"
        assert pg.audit_events[0]["tool"] == "console"
        assert pg.audit_events[0]["client_id"] == "fleet"
        assert pg.audit_events[0]["principal"] == "owner-p"
        assert pg.audit_events[0]["actor_bot"] == "robin"
        assert pg.audit_events[0]["target_ids"] == ["c-pg-1"]
        assert pg.audit_events[0]["detail"] == "choice=replace"
        assert pg.audit_events[0]["emit_sink"] is True

        assert pg.audit_events[1]["action"] == "undo"
        assert pg.audit_events[1]["tool"] == "console"
        assert pg.audit_events[1]["client_id"] == "fleet"
        assert pg.audit_events[1]["principal"] == "owner-p"
        assert pg.audit_events[1]["actor_bot"] == "robin"
        assert pg.audit_events[1]["target_ids"] == ["r-pg-1"]
        assert pg.audit_events[1]["detail"] == "receipt undone"
        assert pg.audit_events[1]["emit_sink"] is True
    finally:
        install_policies({})
