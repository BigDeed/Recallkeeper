"""Built-in read/review governance console (`/console`), opt-in via RECALLKEEPER_CONSOLE=1."""

from __future__ import annotations

import hmac
import html
import logging
import re
import secrets
import threading
import time
import urllib.parse
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Awaitable, Callable

from starlette.requests import Request
from starlette.responses import HTMLResponse, RedirectResponse, Response

from recallkeeper_mcp.cards import answer_card as _answer_card_tx
from recallkeeper_mcp.client_policy import ClientPolicy, get_policy, owner_level, pin_policy
from recallkeeper_mcp.compliance import (
    emit_audit_sink,
    list_audit_events,
    record_audit_event,
    verify_audit_chain,
)
from recallkeeper_mcp.config import env
from recallkeeper_mcp.policy_enforcement import (
    effective_tools,
    resolve_as_bot,
    strip_owner_words_if_needed,
)
from recallkeeper_mcp.receipts import undo as _undo_tx
from recallkeeper_mcp.secrets_guard import check_no_secrets
from recallkeeper_mcp.sensitivity import RESTRICTED
from recallkeeper_mcp.setup_wizard import CLIENTS, CLIENT_SPECS, _mcp_url, client_config
from recallkeeper_mcp.site_profile import current_profile
from recallkeeper_mcp.token_admin import TokenError, issue_token

if TYPE_CHECKING:
    from mcp.server.fastmcp import FastMCP

    from recallkeeper_mcp.config import Settings
    from recallkeeper_mcp.store import MemoryStore

log = logging.getLogger(__name__)

SESSION_COOKIE = "rk_console_session"
CSRF_COOKIE = "rk_console_csrf"
LOGIN_CSRF_COOKIE = "rk_console_login_csrf"
SESSION_TTL_SECONDS = 8 * 3600
MAX_SESSIONS = 1024
MAX_SESSIONS_PER_CLIENT = 32
MAX_FORM_BYTES = 65_536

_CSP = (
    "default-src 'none'; style-src 'unsafe-inline'; "
    "form-action 'self'; frame-ancestors 'none'; base-uri 'none'"
)
_SECURITY_HEADERS = {
    "Content-Security-Policy": _CSP,
    "X-Frame-Options": "DENY",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Cache-Control": "no-store",
}
_STYLE = (
    "body{font-family:system-ui,-apple-system,sans-serif;max-width:960px;margin:24px auto;"
    "padding:0 16px;color:#111;background:#fafafa;line-height:1.45}"
    "nav{display:flex;gap:16px;align-items:center;border-bottom:1px solid #ddd;padding-bottom:12px;margin-bottom:20px}"
    "nav a{color:#0b57d0;text-decoration:none;font-weight:500}"
    "nav form{margin:0 0 0 auto}"
    ".card{background:#fff;border:1px solid #ddd;border-radius:8px;padding:16px;margin-bottom:14px}"
    ".badge{display:inline-block;padding:2px 8px;border-radius:999px;font-size:12px;background:#e8eef7}"
    ".ok{background:#e6f4ea;color:#137333}.err{background:#fce8e6;color:#a50e0e}"
    "table{width:100%;border-collapse:collapse;background:#fff;border:1px solid #ddd}"
    "th,td{padding:8px 10px;border-bottom:1px solid #eee;text-align:left;vertical-align:top;font-size:13px}"
    "button{padding:6px 12px;border:1px solid #888;border-radius:6px;background:#fff;cursor:pointer}"
    "input[type=text],input[type=password],select{padding:6px 8px;border:1px solid #bbb;border-radius:6px;width:320px;max-width:100%}"
    "pre{background:#f3f4f6;border:1px solid #ddd;border-radius:6px;padding:12px;overflow-x:auto;font-size:12px;user-select:all}"
    "code{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:12px}"
    ".pills{display:flex;flex-wrap:wrap;gap:6px;margin:8px 0 12px}"
    ".pill{display:inline-block;padding:4px 10px;border:1px solid #cbd5e1;border-radius:999px;font-size:12px;color:#0b57d0;text-decoration:none;background:#fff}"
    ".pill.active{background:#0b57d0;color:#fff;border-color:#0b57d0}"
    ".warn{background:#fff8e1;border-color:#f5c242;color:#5c3d00}"
    ".field{margin:8px 0}"
    ".field label{display:block;font-size:13px;font-weight:500;margin-bottom:4px}"
    ".inline{display:inline-block;margin:4px 6px 4px 0}"
)


@dataclass
class _ConsoleSession:
    policy: ClientPolicy
    csrf_token: str
    expires_at: float
    is_ephemeral: bool = False
    max_age: int = SESSION_TTL_SECONDS


def _is_privileged_session(sess: _ConsoleSession) -> bool:
    return sess.policy.client_id == "fleet" or sess.policy.role == "admin"


class _ConsoleSessions:
    def __init__(
        self,
        *,
        ttl_seconds: float = SESSION_TTL_SECONDS,
        max_sessions: int = MAX_SESSIONS,
        max_sessions_per_client: int = MAX_SESSIONS_PER_CLIENT,
    ) -> None:
        self._ttl = float(ttl_seconds)
        self._max = int(max_sessions)
        self._max_per_client = int(max_sessions_per_client)
        self._lock = threading.Lock()
        self._sessions: dict[str, _ConsoleSession] = {}

    def create(
        self,
        policy: ClientPolicy,
        *,
        expires_at_epoch: float | None = None,
    ) -> tuple[str, _ConsoleSession]:
        ttl = self._ttl
        if expires_at_epoch is not None:
            remaining = float(expires_at_epoch) - time.time()
            if remaining <= 0:
                raise ValueError("Bearer token expired")
            ttl = min(ttl, remaining)
        now = time.monotonic()
        sid = secrets.token_urlsafe(32)
        sess = _ConsoleSession(
            policy=policy,
            csrf_token=secrets.token_urlsafe(32),
            expires_at=now + ttl,
            is_ephemeral=bool(getattr(policy, "ephemeral", False)),
            max_age=max(1, int(ttl)),
        )
        incoming_priv = _is_privileged_session(sess)
        with self._lock:
            self._purge_locked(now)
            same_client = [
                k for k, v in self._sessions.items() if v.policy.client_id == policy.client_id
            ]
            while len(same_client) >= self._max_per_client:
                oldest_same = min(same_client, key=lambda k: self._sessions[k].expires_at)
                self._sessions.pop(oldest_same, None)
                same_client.remove(oldest_same)
            if len(self._sessions) >= self._max:
                non_priv = [
                    k for k, v in self._sessions.items() if not _is_privileged_session(v)
                ]
                if non_priv:
                    victim = min(non_priv, key=lambda k: self._sessions[k].expires_at)
                    self._sessions.pop(victim, None)
                elif incoming_priv:
                    victim = min(self._sessions, key=lambda k: self._sessions[k].expires_at)
                    self._sessions.pop(victim, None)
                else:
                    raise RuntimeError("Console session limit reached")
            self._sessions[sid] = sess
        return sid, sess

    def get(self, sid: str | None) -> _ConsoleSession | None:
        if not sid:
            return None
        now = time.monotonic()
        with self._lock:
            sess = self._sessions.get(sid)
            if sess is None:
                return None
            if sess.expires_at <= now:
                self._sessions.pop(sid, None)
                return None
            return sess

    def delete(self, sid: str | None) -> None:
        if not sid:
            return
        with self._lock:
            self._sessions.pop(sid, None)

    def _purge_locked(self, now: float) -> None:
        expired = [k for k, v in self._sessions.items() if v.expires_at <= now]
        for k in expired:
            self._sessions.pop(k, None)


def _esc(value: Any) -> str:
    return html.escape("" if value is None else str(value), quote=True)


def _apply_headers(resp: Response) -> Response:
    for k, v in _SECURITY_HEADERS.items():
        resp.headers[k] = v
    return resp


def _html_page(
    title: str,
    body: str,
    *,
    sess: _ConsoleSession | None = None,
    status_code: int = 200,
) -> HTMLResponse:
    nav = ""
    if sess is not None:
        nav = (
            "<nav>"
            '<a href="/console">Overview</a>'
            '<a href="/console/cards">Review cards</a>'
            '<a href="/console/receipts">Receipts</a>'
            '<a href="/console/audit">Audit</a>'
            '<a href="/console/connect">Connect</a>'
            f'<span class="badge">{_esc(sess.policy.client_id)}</span>'
            '<form method="post" action="/console/logout">'
            f'<input type="hidden" name="csrf_token" value="{_esc(sess.csrf_token)}">'
            '<button type="submit">Sign out</button>'
            "</form></nav>"
        )
    doc = (
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        f"<title>{_esc(title)}</title><style>{_STYLE}</style></head>"
        f"<body>{nav}<h1>{_esc(title)}</h1>{body}</body></html>"
    )
    return _apply_headers(HTMLResponse(doc, status_code=status_code))  # type: ignore[return-value]


def _redirect(location: str, status_code: int = 303) -> RedirectResponse:
    return _apply_headers(RedirectResponse(location, status_code=status_code))  # type: ignore[return-value]


def _https_cookie(settings: Settings, request: Request | None = None) -> bool:
    if request is not None:
        if getattr(settings, "trust_proxy", False):
            fwd = request.headers.get("x-forwarded-proto", "")
            if fwd.split(",", 1)[0].strip().lower() == "https":
                return True
        if request.url.scheme.lower() == "https":
            return True
    issuer = getattr(settings, "oauth_issuer", None) or env("PUBLIC_URL") or ""
    return str(issuer).strip().lower().startswith("https://")


def _host_allowed(request: Request, allowed_hosts: tuple[str, ...] | list[str]) -> bool:
    host_hdr = request.headers.get("host", "").strip().lower()
    if not host_hdr:
        return False
    for raw in allowed_hosts:
        pat = str(raw).strip().lower()
        if not pat:
            continue
        if pat.endswith(":*"):
            base = pat[:-2]
            if host_hdr == base:
                return True
            prefix = base + ":"
            if host_hdr.startswith(prefix) and host_hdr[len(prefix) :].isdigit():
                return True
        elif host_hdr == pat:
            return True
    return False


def _console_viewer(policy: ClientPolicy) -> str | None:
    if policy.client_id == "fleet":
        owner_id = current_profile().owner_id
        if owner_id in policy.allowed_bots:
            return owner_id
        return sorted(policy.allowed_bots)[0] if policy.allowed_bots else None
    return resolve_as_bot(policy, None)


def _console_actor(policy: ClientPolicy) -> str:
    viewer = _console_viewer(policy)
    if viewer is not None:
        return viewer
    owner_id = current_profile().owner_id
    if owner_id in policy.allowed_bots:
        return owner_id
    return sorted(policy.allowed_bots)[0]


def _is_global_audit_viewer(policy: ClientPolicy) -> bool:
    if policy.client_id == "fleet":
        return True
    return (
        policy.role == "admin"
        and policy.projects is None
        and policy.teams is None
        and frozenset(RESTRICTED).issubset(policy.sensitivity_read)
    )


def _can_view_audit(policy: ClientPolicy, registered: frozenset[str]) -> bool:
    if "stats" not in effective_tools(registered, policy):
        return False
    return _is_global_audit_viewer(policy)


def _can_issue_tokens(policy: ClientPolicy, settings: Settings) -> bool:
    return bool(
        settings.tokens_dir is not None
        and _is_global_audit_viewer(policy)
        and policy.write
        and policy.owner_words
        and policy.toolsets is None
        and not policy.tools_denied
    )


def _connect_public_url(settings: Settings) -> str | None:
    raw = env("PUBLIC_URL") or getattr(settings, "oauth_issuer", None)
    if raw is None:
        return None
    cleaned = str(raw).strip()
    return cleaned or None


def _split_csv_or_space(raw: str) -> list[str]:
    return [part for part in re.split(r"[\s,]+", raw.strip()) if part]


def _split_csv(raw: str) -> list[str]:
    return [part.strip() for part in raw.split(",") if part.strip()]


def _cli_hint(client: str, url: str, token: str) -> str:
    if client == "claude-code":
        return f'claude mcp add --transport http recallkeeper {url} --header "Authorization: Bearer {token}"'
    if client == "gemini-cli":
        return f'gemini mcp add --transport http recallkeeper {url} --header "Authorization: Bearer {token}"'
    return ""


async def _read_form(request: Request) -> dict[str, str]:
    chunks: list[bytes] = []
    total = 0
    async for chunk in request.stream():
        total += len(chunk)
        if total > MAX_FORM_BYTES:
            raise ValueError("Form body too large")
        chunks.append(chunk)
    raw = b"".join(chunks).decode("utf-8", errors="replace")
    parsed = urllib.parse.parse_qs(raw, keep_blank_values=True)
    return {k: v[0] if v else "" for k, v in parsed.items()}


def _verify_csrf(request: Request, sess: _ConsoleSession, form: dict[str, str]) -> bool:
    form_tok = form.get("csrf_token", "")
    cookie_tok = request.cookies.get(CSRF_COOKIE, "")
    if not form_tok or not cookie_tok:
        return False
    return hmac.compare_digest(form_tok, sess.csrf_token) and hmac.compare_digest(
        form_tok, cookie_tok
    )


def register_console_routes(
    mcp: FastMCP,
    settings: Settings,
    store: MemoryStore,
    verifier: Any,
    *,
    registered: frozenset[str],
    db_read: Callable[..., Awaitable[Any]],
    db_write: Callable[..., Awaitable[Any]],
) -> None:
    """Mount `/console*` routes onto `mcp` (called only when `console_enabled` is True)."""
    sessions = _ConsoleSessions()
    ts = getattr(getattr(mcp, "settings", None), "transport_security", None)
    enforce_hosts = bool(ts is not None and getattr(ts, "enable_dns_rebinding_protection", False))
    allowed_hosts: tuple[str, ...] = tuple(getattr(ts, "allowed_hosts", ()) or ()) if enforce_hosts else ()

    def _check_host(request: Request) -> Response | None:
        if enforce_hosts and allowed_hosts and not _host_allowed(request, allowed_hosts):
            return _html_page("Misdirected Request", "<p>Invalid Host header.</p>", status_code=421)
        return None

    def _current_session(request: Request) -> _ConsoleSession | None:
        sid = request.cookies.get(SESSION_COOKIE)
        sess = sessions.get(sid)
        if sess is None:
            return None
        if not sess.is_ephemeral:
            try:
                sess.policy = get_policy(sess.policy.client_id)
            except RuntimeError:
                sessions.delete(sid)
                return None
        return sess

    def _login_form(
        request: Request,
        message: str = "",
        status_code: int = 200,
        *,
        rotate_csrf: bool = False,
    ) -> HTMLResponse:
        existing = "" if rotate_csrf else request.cookies.get(LOGIN_CSRF_COOKIE, "")
        csrf_tok = existing if existing else secrets.token_urlsafe(32)
        banner = f'<div class="card err">{_esc(message)}</div>' if message else ""
        body = (
            f"{banner}"
            '<div class="card"><form method="post" action="/console/login">'
            f'<input type="hidden" name="csrf_token" value="{_esc(csrf_tok)}">'
            "<p><label>Bearer token:<br>"
            '<input type="password" name="token" autocomplete="off" required></label></p>'
            '<p><button type="submit">Sign in</button></p>'
            "</form></div>"
        )
        resp = _html_page("Recallkeeper Console Sign In", body, status_code=status_code)
        resp.set_cookie(
            LOGIN_CSRF_COOKIE,
            csrf_tok,
            httponly=True,
            samesite="strict",
            secure=_https_cookie(settings, request),
            path="/console",
            max_age=3600,
        )
        return resp

    async def console_login_get(request: Request) -> Response:
        bad_host = _check_host(request)
        if bad_host is not None:
            return bad_host
        return _login_form(request)

    async def console_login_post(request: Request) -> Response:
        bad_host = _check_host(request)
        if bad_host is not None:
            return bad_host
        try:
            form = await _read_form(request)
        except ValueError:
            return _login_form(request, "Request body too large.", status_code=413)
        form_csrf = form.get("csrf_token", "")
        cookie_csrf = request.cookies.get(LOGIN_CSRF_COOKIE, "")
        if not form_csrf or not cookie_csrf or not hmac.compare_digest(form_csrf, cookie_csrf):
            return _login_form(request, "Invalid CSRF token.", status_code=403, rotate_csrf=True)
        bearer = form.get("token", "").strip()
        if not bearer:
            header = request.headers.get("authorization", "")
            scheme, _, value = header.partition(" ")
            if scheme.lower() == "bearer":
                bearer = value.strip()
        if not bearer:
            return _login_form(request, "Missing bearer token.", status_code=401)
        access = await verifier.verify_token(bearer)
        if access is None:
            return _login_form(request, "Invalid bearer token.", status_code=401)
        try:
            policy = get_policy(access.client_id)
        except RuntimeError:
            return _login_form(request, "No policy for token.", status_code=403)
        exp_epoch = getattr(access, "expires_at", None)
        try:
            sid, sess = sessions.create(policy, expires_at_epoch=exp_epoch)
        except ValueError:
            return _login_form(request, "Bearer token expired.", status_code=401)
        except RuntimeError:
            return _login_form(request, "Console session limit reached.", status_code=503)
        sessions.delete(request.cookies.get(SESSION_COOKIE))
        secure_cookie = _https_cookie(settings, request)
        resp = _redirect("/console")
        resp.delete_cookie(LOGIN_CSRF_COOKIE, path="/console")
        resp.set_cookie(
            SESSION_COOKIE,
            sid,
            httponly=True,
            samesite="strict",
            secure=secure_cookie,
            path="/console",
            max_age=sess.max_age,
        )
        resp.set_cookie(
            CSRF_COOKIE,
            sess.csrf_token,
            httponly=True,
            samesite="strict",
            secure=secure_cookie,
            path="/console",
            max_age=sess.max_age,
        )
        return resp

    async def console_logout(request: Request) -> Response:
        bad_host = _check_host(request)
        if bad_host is not None:
            return bad_host
        sess = _current_session(request)
        if sess is None:
            return _redirect("/console/login")
        try:
            form = await _read_form(request)
        except ValueError:
            return _html_page("Forbidden", "<p>Request body too large.</p>", sess=sess, status_code=413)
        if not _verify_csrf(request, sess, form):
            return _html_page("Forbidden", "<p>Invalid CSRF token.</p>", sess=sess, status_code=403)
        sessions.delete(request.cookies.get(SESSION_COOKIE))
        resp = _redirect("/console/login")
        resp.delete_cookie(SESSION_COOKIE, path="/console")
        resp.delete_cookie(CSRF_COOKIE, path="/console")
        return resp

    async def console_home(request: Request) -> Response:
        bad_host = _check_host(request)
        if bad_host is not None:
            return bad_host
        sess = _current_session(request)
        if sess is None:
            return _redirect("/console/login")
        policy = sess.policy
        allowed = effective_tools(registered, policy)
        viewer = _console_viewer(policy)
        parts: list[str] = []
        if "stats" in allowed:
            with pin_policy(policy):
                st = await db_read(store.stats, viewer=viewer, client_id=policy.client_id)
            total_mems = sum(int(v) for v in st.get("by_kind", {}).values())
            parts.append(
                '<div class="card">'
                f"<p><strong>Visible memories:</strong> {_esc(total_mems)}</p>"
                f"<p><strong>Entities:</strong> {_esc(st.get('entities', 0))}</p>"
                f"<p><strong>Embeddings enabled:</strong> {_esc(st.get('embeddings_enabled', False))}</p>"
                "</div>"
            )
        if "review_cards" in allowed:
            with pin_policy(policy):
                rc = await db_read(
                    store.review_cards,
                    limit=1,
                    viewer=viewer,
                    client_id=policy.client_id,
                    with_last_run=False,
                )
            parts.append(
                '<div class="card">'
                f"<p><strong>Pending review cards:</strong> {_esc(rc.get('pending_cards', 0))}</p>"
                '<p><a href="/console/cards">Open review cards</a></p>'
                "</div>"
            )
        if _can_view_audit(policy, registered):
            try:
                chain = await db_read(verify_audit_chain, store)
                cls = "ok" if chain["ok"] else "err"
                label = "valid" if chain["ok"] else f"broken at seq {chain['broken_at_seq']}"
                parts.append(
                    '<div class="card">'
                    f'<p><strong>Audit chain:</strong> <span class="badge {cls}">{_esc(label)}</span> '
                    f"({_esc(chain['entries'])} entries)</p>"
                    '<p><a href="/console/audit">View audit log</a></p>'
                    "</div>"
                )
            except Exception as exc:  # noqa: BLE001
                parts.append(
                    f'<div class="card err">Audit log unavailable ({_esc(type(exc).__name__)}).</div>'
                )
        parts.append(
            '<div class="card">'
            "<p><strong>Client setup</strong></p>"
            '<p><a href="/console/connect">Connect an MCP client</a></p>'
            "</div>"
        )
        if not parts:
            parts.append('<div class="card"><p>No console views permitted for this token.</p></div>')
        return _html_page("Recallkeeper Governance Console", "".join(parts), sess=sess)

    def _render_cards_html(
        sess: _ConsoleSession,
        cards_data: dict[str, Any],
        *,
        can_answer: bool,
        banner: str = "",
        banner_ok: bool = True,
    ) -> str:
        items: list[str] = []
        if banner:
            cls = "ok" if banner_ok else "err"
            items.append(f'<div class="card {cls}">{_esc(banner)}</div>')
        cards = cards_data.get("cards") or []
        if not cards:
            items.append('<div class="card"><p>No pending review cards.</p></div>')
            return "".join(items)
        for card in cards:
            cid = str(card.get("card_id", ""))
            ans_html = "".join(
                f"<li><strong>{_esc(a.get('number'))}.</strong> {_esc(a.get('text'))} "
                f'<span class="badge">{_esc(a.get("said_by"))} / {_esc(a.get("when"))}</span></li>'
                for a in card.get("answers") or []
            )
            controls = ""
            if can_answer:
                btns: list[str] = []
                needs_text = set(card.get("needs_text") or [])
                for ch in card.get("choices") or []:
                    ckey = str(ch.get("key", ""))
                    clabel = str(ch.get("label", ckey))
                    text_input = (
                        '<input type="text" name="new_text" placeholder="Replacement wording"> '
                        if ckey in needs_text
                        else ""
                    )
                    btns.append(
                        f'<form class="inline" method="post" action="/console/cards/{_esc(cid)}/answer">'
                        f'<input type="hidden" name="csrf_token" value="{_esc(sess.csrf_token)}">'
                        f'<input type="hidden" name="choice" value="{_esc(ckey)}">'
                        f"{text_input}"
                        f'<button type="submit">{_esc(clabel)}</button>'
                        "</form>"
                    )
                controls = "".join(btns)
            items.append(
                '<div class="card">'
                f"<h3>{_esc(card.get('topic', 'Review'))}</h3>"
                f"<p>{_esc(card.get('headline', ''))}</p>"
                f"<p><em>{_esc(card.get('question', ''))}</em></p>"
                f"<ol>{ans_html}</ol>"
                f"<div>{controls}</div>"
                "</div>"
            )
        return "".join(items)

    async def console_cards_get(request: Request) -> Response:
        bad_host = _check_host(request)
        if bad_host is not None:
            return bad_host
        sess = _current_session(request)
        if sess is None:
            return _redirect("/console/login")
        policy = sess.policy
        allowed = effective_tools(registered, policy)
        if "review_cards" not in allowed:
            return _html_page("Forbidden", "<p>review_cards is not permitted.</p>", sess=sess, status_code=403)
        viewer = _console_viewer(policy)
        with pin_policy(policy):
            data = await db_read(store.review_cards, limit=25, viewer=viewer, client_id=policy.client_id)
        can_answer = bool(policy.write and "answer_card" in allowed)
        return _html_page(
            "Review Cards",
            _render_cards_html(sess, data, can_answer=can_answer),
            sess=sess,
        )

    def _answer_card_with_audit(
        *,
        policy: ClientPolicy,
        card_id: str,
        choice: str,
        actor: str,
        new_text: str | None,
        note: str,
        provenance: str | None,
    ) -> dict[str, Any]:
        if getattr(store, "db_path", None) is None:
            out = store.answer_card(
                card_id,
                choice,
                actor,
                new_text=new_text,
                note=note,
                provenance=provenance,
                client_id=policy.client_id,
            )
            record_audit_event(
                store,
                action="answer_card",
                tool="console",
                client_id=policy.client_id,
                principal=policy.principal,
                actor_bot=actor,
                target_ids=[card_id],
                detail=f"choice={choice}",
            )
            return out
        check_no_secrets(note)
        vector = None
        if new_text is not None and new_text.strip():
            check_no_secrets(new_text)
            if choice == "replace":
                vector = store._embed_foreground(new_text.strip())
        with store._write_transaction():
            out = _answer_card_tx(
                store,
                card_id,
                choice,
                actor,
                new_text=new_text,
                note=note,
                provenance=provenance,
                client_id=policy.client_id,
                vector=vector,
            )
            audit_event = record_audit_event(
                store,
                action="answer_card",
                tool="console",
                client_id=policy.client_id,
                principal=policy.principal,
                actor_bot=actor,
                target_ids=[card_id],
                detail=f"choice={choice}",
                emit_sink=False,
            )
        emit_audit_sink(audit_event)
        return out

    async def console_card_answer(request: Request) -> Response:
        bad_host = _check_host(request)
        if bad_host is not None:
            return bad_host
        sess = _current_session(request)
        if sess is None:
            return _redirect("/console/login")
        policy = sess.policy
        try:
            form = await _read_form(request)
        except ValueError:
            return _html_page("Payload Too Large", "<p>Request body too large.</p>", sess=sess, status_code=413)
        if not _verify_csrf(request, sess, form):
            return _html_page("Forbidden", "<p>Invalid CSRF token.</p>", sess=sess, status_code=403)
        allowed = effective_tools(registered, policy)
        if not policy.write or "answer_card" not in allowed:
            return _html_page("Forbidden", "<p>Answering cards is not permitted.</p>", sess=sess, status_code=403)
        card_id = str(request.path_params.get("card_id", ""))
        choice = form.get("choice", "").strip()
        new_text = form.get("new_text", "").strip() or None
        note = form.get("note", "").strip()
        actor = _console_actor(policy)
        provenance = strip_owner_words_if_needed(policy, "owner_words", actor)
        banner = ""
        banner_ok = True
        status_code = 200
        try:
            with pin_policy(policy):
                out = await db_write(
                    _answer_card_with_audit,
                    policy=policy,
                    card_id=card_id,
                    choice=choice,
                    actor=actor,
                    new_text=new_text,
                    note=note,
                    provenance=provenance,
                )
            banner = str(out.get("summary", "Card answered."))
        except ValueError as exc:
            banner = str(exc)
            banner_ok = False
            status_code = 400
        viewer = _console_viewer(policy)
        if "review_cards" in allowed:
            with pin_policy(policy):
                data = await db_read(store.review_cards, limit=25, viewer=viewer, client_id=policy.client_id)
        else:
            data = {"cards": []}
        return _html_page(
            "Review Cards",
            _render_cards_html(sess, data, can_answer=True, banner=banner, banner_ok=banner_ok),
            sess=sess,
            status_code=status_code,
        )

    def _render_receipts_html(
        sess: _ConsoleSession,
        data: dict[str, Any],
        *,
        can_undo: bool,
        banner: str = "",
        banner_ok: bool = True,
    ) -> str:
        items: list[str] = []
        if banner:
            cls = "ok" if banner_ok else "err"
            items.append(f'<div class="card {cls}">{_esc(banner)}</div>')
        rows = data.get("receipts") or []
        if not rows:
            items.append('<div class="card"><p>No receipts found.</p></div>')
            return "".join(items)
        for rec in rows:
            ref = rec.get("ref") or {}
            rid = str(ref.get("receipt_id", ""))
            undone = bool(rec.get("undone"))
            action = '<span class="badge">undone</span>' if undone else ""
            if not undone and can_undo and rid:
                action = (
                    f'<form class="inline" method="post" action="/console/receipts/{_esc(rid)}/undo">'
                    f'<input type="hidden" name="csrf_token" value="{_esc(sess.csrf_token)}">'
                    '<button type="submit">Undo</button></form>'
                )
            items.append(
                '<div class="card">'
                f"<p><strong>{_esc(rec.get('kind'))}</strong> "
                f'<span class="badge">{_esc(rec.get("when"))}</span></p>'
                f"<p>{_esc(rec.get('description'))}</p>"
                f"<div>{action}</div>"
                "</div>"
            )
        return "".join(items)

    async def console_receipts_get(request: Request) -> Response:
        bad_host = _check_host(request)
        if bad_host is not None:
            return bad_host
        sess = _current_session(request)
        if sess is None:
            return _redirect("/console/login")
        policy = sess.policy
        allowed = effective_tools(registered, policy)
        if "receipts" not in allowed:
            return _html_page("Forbidden", "<p>receipts is not permitted.</p>", sess=sess, status_code=403)
        viewer = _console_viewer(policy)
        with pin_policy(policy):
            data = await db_read(store.receipts, limit=50, viewer=viewer, client_id=policy.client_id)
            can_undo = bool(policy.write and "undo" in allowed and owner_level(policy.client_id))
        return _html_page(
            "Receipts",
            _render_receipts_html(sess, data, can_undo=can_undo),
            sess=sess,
        )

    def _undo_with_audit(
        *,
        policy: ClientPolicy,
        receipt_id: str,
        viewer: str | None,
    ) -> dict[str, Any]:
        if getattr(store, "db_path", None) is None:
            out = store.undo(
                receipt_id,
                client_id=policy.client_id,
                viewer=viewer,
            )
            record_audit_event(
                store,
                action="undo",
                tool="console",
                client_id=policy.client_id,
                principal=policy.principal,
                actor_bot=viewer,
                target_ids=[receipt_id],
                detail="receipt undone",
            )
            return out
        with store._write_transaction():
            out = _undo_tx(
                store,
                receipt_id,
                by=policy.client_id,
                client_id=policy.client_id,
                viewer=viewer,
            )
            audit_event = record_audit_event(
                store,
                action="undo",
                tool="console",
                client_id=policy.client_id,
                principal=policy.principal,
                actor_bot=viewer,
                target_ids=[receipt_id],
                detail="receipt undone",
                emit_sink=False,
            )
        emit_audit_sink(audit_event)
        return out

    async def console_receipt_undo(request: Request) -> Response:
        bad_host = _check_host(request)
        if bad_host is not None:
            return bad_host
        sess = _current_session(request)
        if sess is None:
            return _redirect("/console/login")
        policy = sess.policy
        try:
            form = await _read_form(request)
        except ValueError:
            return _html_page("Payload Too Large", "<p>Request body too large.</p>", sess=sess, status_code=413)
        if not _verify_csrf(request, sess, form):
            return _html_page("Forbidden", "<p>Invalid CSRF token.</p>", sess=sess, status_code=403)
        allowed = effective_tools(registered, policy)
        with pin_policy(policy):
            permitted = bool(policy.write and "undo" in allowed and owner_level(policy.client_id))
        if not permitted:
            return _html_page("Forbidden", "<p>Undo requires owner-level write authority.</p>", sess=sess, status_code=403)
        rid = str(request.path_params.get("receipt_id", ""))
        viewer = _console_viewer(policy)
        banner = ""
        banner_ok = True
        status_code = 200
        try:
            with pin_policy(policy):
                out = await db_write(
                    _undo_with_audit,
                    policy=policy,
                    receipt_id=rid,
                    viewer=viewer,
                )
            banner = str(out.get("summary", "Change undone."))
        except ValueError as exc:
            banner = str(exc)
            banner_ok = False
            status_code = 400
        if "receipts" in allowed:
            with pin_policy(policy):
                data = await db_read(store.receipts, limit=50, viewer=viewer, client_id=policy.client_id)
        else:
            data = {"receipts": []}
        return _html_page(
            "Receipts",
            _render_receipts_html(sess, data, can_undo=True, banner=banner, banner_ok=banner_ok),
            sess=sess,
            status_code=status_code,
        )

    async def console_audit_get(request: Request) -> Response:
        bad_host = _check_host(request)
        if bad_host is not None:
            return bad_host
        sess = _current_session(request)
        if sess is None:
            return _redirect("/console/login")
        policy = sess.policy
        if not _can_view_audit(policy, registered):
            return _html_page(
                "Forbidden",
                "<p>Audit log requires unscoped fleet or full-sensitivity admin stats access.</p>",
                sess=sess,
                status_code=403,
            )
        chain = await db_read(verify_audit_chain, store)
        events = await db_read(list_audit_events, store, limit=100)
        cls = "ok" if chain["ok"] else "err"
        status_text = "ok" if chain["ok"] else f"broken at seq {chain['broken_at_seq']} ({chain['reason']})"
        head = (
            '<div class="card">'
            f'<p><strong>Chain status:</strong> <span class="badge {cls}">{_esc(status_text)}</span></p>'
            f"<p><strong>Entries:</strong> {_esc(chain['entries'])}</p>"
            f"<p><strong>Head hash:</strong> <code>{_esc(chain['head_hash'])}</code></p>"
            "</div>"
        )
        rows = "".join(
            "<tr>"
            f"<td>{_esc(e['seq'])}</td>"
            f"<td>{_esc(e['ts'])}</td>"
            f"<td>{_esc(e['action'])}</td>"
            f"<td>{_esc(e['tool'])}</td>"
            f"<td>{_esc(e['client_id'])}</td>"
            f"<td>{_esc(e['principal'])}</td>"
            f"<td>{_esc(e['detail'])}</td>"
            "</tr>"
            for e in events
        )
        table = (
            "<table><thead><tr>"
            "<th>Seq</th><th>Time</th><th>Action</th><th>Tool</th>"
            "<th>Client</th><th>Principal</th><th>Detail</th>"
            f"</tr></thead><tbody>{rows}</tbody></table>"
        )
        return _html_page("Compliance Audit Log", head + table, sess=sess)

    def _render_connect_html(
        sess: _ConsoleSession,
        *,
        selected_client: str,
        selected_transport: str,
        public_url: str | None,
        can_issue: bool,
        banner: str = "",
        banner_ok: bool = True,
        minted_token: str | None = None,
        minted_name: str | None = None,
    ) -> str:
        policy = sess.policy
        parts: list[str] = []
        if banner:
            cls = "ok" if banner_ok else "err"
            parts.append(f'<div class="card {cls}">{_esc(banner)}</div>')

        if minted_token is not None:
            minted_snippet = client_config(
                selected_client, settings, minted_token, "http", public_url=public_url
            )
            minted_url = _mcp_url(settings, public_url=public_url)
            minted_cli = _cli_hint(selected_client, minted_url, minted_token)
            cli_block = (
                f"<p><strong>CLI shortcut:</strong></p><pre>{_esc(minted_cli)}</pre>"
                if minted_cli
                else ""
            )
            parts.append(
                '<div class="card warn">'
                f"<p><strong>One-time token for {_esc(minted_name or 'client')}:</strong> "
                "copy this configuration now. The token is shown once and is never stored in logs or shown again.</p>"
                f"<pre>{_esc(minted_snippet)}</pre>"
                f"{cli_block}"
                "</div>"
            )

        bots_text = ", ".join(sorted(policy.allowed_bots)) or "none"
        projects_text = "all" if policy.projects is None else (", ".join(sorted(policy.projects)) or "none")
        teams_text = "all" if policy.teams is None else (", ".join(sorted(policy.teams)) or "none")
        toolsets_text = "all" if policy.toolsets is None else (", ".join(sorted(policy.toolsets)) or "none")
        parts.append(
            '<div class="card">'
            "<h2>Current Session Access</h2>"
            f"<p><strong>Client ID:</strong> {_esc(policy.client_id)} | "
            f"<strong>Role:</strong> {_esc(policy.role or 'default')} | "
            f"<strong>Write:</strong> {_esc(policy.write)}</p>"
            f"<p><strong>Owner words:</strong> {_esc(policy.owner_words)} | "
            f"<strong>Owner quotes:</strong> {_esc(policy.owner_quotes)}</p>"
            f"<p><strong>Allowed bots:</strong> {_esc(bots_text)}</p>"
            f"<p><strong>Projects:</strong> {_esc(projects_text)} | "
            f"<strong>Teams:</strong> {_esc(teams_text)}</p>"
            f"<p><strong>Toolsets:</strong> {_esc(toolsets_text)}</p>"
            "</div>"
        )

        client_pills = "".join(
            f'<a class="pill{" active" if key == selected_client else ""}" '
            f'href="/console/connect?client={_esc(key)}&amp;transport={_esc(selected_transport)}">'
            f"{_esc(CLIENT_SPECS[key].label)}</a>"
            for key in CLIENTS
        )
        transport_pills = "".join(
            f'<a class="pill{" active" if tr == selected_transport else ""}" '
            f'href="/console/connect?client={_esc(selected_client)}&amp;transport={_esc(tr)}">'
            f"{_esc(tr)}</a>"
            for tr in ("http", "stdio")
        )
        placeholder = "<YOUR_BEARER_TOKEN>"
        snippet = client_config(
            selected_client,
            settings,
            placeholder,
            selected_transport,
            public_url=public_url,
        )
        spec = CLIENT_SPECS[selected_client]
        cli_hint_text = (
            _cli_hint(selected_client, _mcp_url(settings, public_url=public_url), placeholder)
            if selected_transport == "http"
            else ""
        )
        cli_html = (
            f"<p><strong>CLI shortcut:</strong></p><pre>{_esc(cli_hint_text)}</pre>"
            if cli_hint_text
            else ""
        )
        parts.append(
            '<div class="card">'
            "<h2>Client Configuration</h2>"
            f'<div class="pills">{client_pills}</div>'
            f'<div class="pills">{transport_pills}</div>'
            f"<p>{_esc(spec.note)}</p>"
            f"<pre>{_esc(snippet)}</pre>"
            f"{cli_html}"
            "</div>"
        )

        if can_issue:
            options = "".join(
                f'<option value="{_esc(key)}"{" selected" if key == selected_client else ""}>'
                f"{_esc(CLIENT_SPECS[key].label)}</option>"
                for key in CLIENTS
            )
            parts.append(
                '<div class="card">'
                "<h2>Mint Scoped Bearer Token</h2>"
                "<p>Create a new per-client token file. The secret is displayed once after creation.</p>"
                '<form method="post" action="/console/connect/issue">'
                f'<input type="hidden" name="csrf_token" value="{_esc(sess.csrf_token)}">'
                '<div class="field"><label for="tok-name">Token name (lowercase, digits, hyphens)</label>'
                '<input id="tok-name" type="text" name="name" placeholder="my-claude-code" required></div>'
                f'<div class="field"><label for="tok-client">Client format</label><select id="tok-client" name="client">{options}</select></div>'
                '<div class="field"><label for="tok-bots">Allowed bots (comma or space separated)</label>'
                f'<input id="tok-bots" type="text" name="bots" placeholder="{_esc(bots_text)}" required></div>'
                '<div class="field"><label for="tok-project">Projects (optional, comma separated)</label>'
                '<input id="tok-project" type="text" name="project" placeholder="proj-a, proj-b"></div>'
                '<div class="field"><label for="tok-toolsets">Toolsets (optional, comma separated)</label>'
                '<input id="tok-toolsets" type="text" name="toolsets" placeholder="core, read"></div>'
                '<div class="field"><label><input type="checkbox" name="read_only" value="1"> Read-only token</label></div>'
                '<div class="field"><label><input type="checkbox" name="owner_quotes" value="1"> Allow owner_quotes with source_ref</label></div>'
                '<p><button type="submit">Mint token</button></p>'
                "</form></div>"
            )
        return "".join(parts)

    async def console_connect_get(request: Request) -> Response:
        bad_host = _check_host(request)
        if bad_host is not None:
            return bad_host
        sess = _current_session(request)
        if sess is None:
            return _redirect("/console/login")
        raw_client = request.query_params.get("client", "").strip()
        raw_transport = request.query_params.get("transport", "").strip().lower()
        notes: list[str] = []
        if not raw_client:
            selected_client = "claude-code"
        elif raw_client in CLIENTS:
            selected_client = raw_client
        else:
            selected_client = "claude-code"
            notes.append(f"Unknown client {raw_client!r}; showing claude-code.")
        if not raw_transport:
            selected_transport = "http"
        elif raw_transport in ("http", "stdio"):
            selected_transport = raw_transport
        else:
            selected_transport = "http"
            notes.append(f"Unknown transport {raw_transport!r}; showing http.")
        banner = " ".join(notes)
        return _html_page(
            "Connect MCP Client",
            _render_connect_html(
                sess,
                selected_client=selected_client,
                selected_transport=selected_transport,
                public_url=_connect_public_url(settings),
                can_issue=_can_issue_tokens(sess.policy, settings),
                banner=banner,
                banner_ok=not banner,
            ),
            sess=sess,
        )

    def _issue_token_with_audit(
        *,
        policy: ClientPolicy,
        name: str,
        target_client: str,
        bots: list[str],
        projects: list[str] | None,
        toolsets: list[str] | None,
        read_only: bool,
        owner_quotes: bool,
    ) -> str:
        tokens_dir = settings.tokens_dir
        if tokens_dir is None:
            raise ValueError("Token directory is not configured.")
        issued = issue_token(
            name,
            tokens_dir=tokens_dir,
            bots=bots,
            read_only=read_only,
            projects=projects,
            owner_quotes=owner_quotes,
            toolsets=toolsets,
        )
        raw_token = Path(issued["token_file"]).read_text(encoding="utf-8").strip()
        reloader = getattr(verifier, "request_reload", None)
        if callable(reloader):
            reloader()
        record_audit_event(
            store,
            action="token_issue",
            tool="console",
            client_id=policy.client_id,
            principal=policy.principal,
            actor_bot=_console_actor(policy),
            target_ids=[name],
            detail=f"client={target_client} read_only={read_only}",
        )
        return raw_token

    async def console_connect_issue(request: Request) -> Response:
        bad_host = _check_host(request)
        if bad_host is not None:
            return bad_host
        sess = _current_session(request)
        if sess is None:
            return _redirect("/console/login")
        policy = sess.policy
        try:
            form = await _read_form(request)
        except ValueError:
            return _html_page(
                "Payload Too Large", "<p>Request body too large.</p>", sess=sess, status_code=413
            )
        if not _verify_csrf(request, sess, form):
            return _html_page("Forbidden", "<p>Invalid CSRF token.</p>", sess=sess, status_code=403)
        if not _can_issue_tokens(policy, settings):
            return _html_page(
                "Forbidden",
                "<p>Token minting requires privileged owner-level console access.</p>",
                sess=sess,
                status_code=403,
            )
        public_url = _connect_public_url(settings)
        raw_target_client = form.get("client", "claude-code").strip() or "claude-code"
        selected_client = raw_target_client if raw_target_client in CLIENTS else "claude-code"
        name = form.get("name", "").strip()
        bots = _split_csv_or_space(form.get("bots", ""))
        projects = _split_csv(form.get("project", "")) or None
        toolsets = _split_csv(form.get("toolsets", "")) or None
        read_only = form.get("read_only", "") == "1"
        owner_quotes = form.get("owner_quotes", "") == "1"
        try:
            if not name:
                raise ValueError("Token name is required.")
            if raw_target_client not in CLIENTS:
                raise ValueError(f"Unknown client {raw_target_client!r}.")
            if not bots:
                raise ValueError("Specify at least one allowed bot.")
            for bot in bots:
                if bot not in policy.allowed_bots:
                    raise ValueError(f"Bot {bot!r} is not permitted by this session.")
            with pin_policy(policy):
                raw_token = await db_write(
                    _issue_token_with_audit,
                    policy=policy,
                    name=name,
                    target_client=raw_target_client,
                    bots=bots,
                    projects=projects,
                    toolsets=toolsets,
                    read_only=read_only,
                    owner_quotes=owner_quotes,
                )
            return _html_page(
                "Connect MCP Client",
                _render_connect_html(
                    sess,
                    selected_client=selected_client,
                    selected_transport="http",
                    public_url=public_url,
                    can_issue=True,
                    banner=f"Minted scoped token {name}.",
                    banner_ok=True,
                    minted_token=raw_token,
                    minted_name=name,
                ),
                sess=sess,
                status_code=200,
            )
        except (TokenError, ValueError, OSError) as exc:
            return _html_page(
                "Connect MCP Client",
                _render_connect_html(
                    sess,
                    selected_client=selected_client,
                    selected_transport="http",
                    public_url=public_url,
                    can_issue=True,
                    banner=str(exc),
                    banner_ok=False,
                ),
                sess=sess,
                status_code=400,
            )

    mcp.custom_route("/console/login", methods=["GET"])(console_login_get)
    mcp.custom_route("/console/login", methods=["POST"])(console_login_post)
    mcp.custom_route("/console/logout", methods=["POST"])(console_logout)
    mcp.custom_route("/console", methods=["GET"])(console_home)
    mcp.custom_route("/console/cards", methods=["GET"])(console_cards_get)
    mcp.custom_route("/console/cards/{card_id}/answer", methods=["POST"])(console_card_answer)
    mcp.custom_route("/console/receipts", methods=["GET"])(console_receipts_get)
    mcp.custom_route("/console/receipts/{receipt_id}/undo", methods=["POST"])(console_receipt_undo)
    mcp.custom_route("/console/audit", methods=["GET"])(console_audit_get)
    mcp.custom_route("/console/connect", methods=["GET"])(console_connect_get)
    mcp.custom_route("/console/connect/issue", methods=["POST"])(console_connect_issue)
