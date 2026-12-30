"""Built-in read/review governance console (`/console`), opt-in via RECALLKEEPER_CONSOLE=1."""

from __future__ import annotations

import hmac
import html
import logging
import secrets
import threading
import time
import urllib.parse
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Awaitable, Callable

from starlette.requests import Request
from starlette.responses import HTMLResponse, RedirectResponse, Response

from recallkeeper_mcp.client_policy import ClientPolicy, get_policy, owner_level, pin_policy
from recallkeeper_mcp.compliance import list_audit_events, record_audit_event, verify_audit_chain
from recallkeeper_mcp.config import env
from recallkeeper_mcp.policy_enforcement import (
    effective_tools,
    resolve_as_bot,
    strip_owner_words_if_needed,
)
from recallkeeper_mcp.site_profile import current_profile

if TYPE_CHECKING:
    from mcp.server.fastmcp import FastMCP

    from recallkeeper_mcp.config import Settings
    from recallkeeper_mcp.store import MemoryStore

log = logging.getLogger(__name__)

SESSION_COOKIE = "rk_console_session"
CSRF_COOKIE = "rk_console_csrf"
SESSION_TTL_SECONDS = 8 * 3600
MAX_SESSIONS = 1024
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
    "input[type=text],input[type=password]{padding:6px 8px;border:1px solid #bbb;border-radius:6px;width:320px;max-width:100%}"
    ".inline{display:inline-block;margin:4px 6px 4px 0}"
)


@dataclass
class _ConsoleSession:
    policy: ClientPolicy
    csrf_token: str
    expires_at: float
    is_ephemeral: bool = False


class _ConsoleSessions:
    def __init__(self, *, ttl_seconds: float = SESSION_TTL_SECONDS, max_sessions: int = MAX_SESSIONS) -> None:
        self._ttl = float(ttl_seconds)
        self._max = int(max_sessions)
        self._lock = threading.Lock()
        self._sessions: dict[str, _ConsoleSession] = {}

    def create(self, policy: ClientPolicy) -> tuple[str, _ConsoleSession]:
        now = time.monotonic()
        sid = secrets.token_urlsafe(32)
        sess = _ConsoleSession(
            policy=policy,
            csrf_token=secrets.token_urlsafe(32),
            expires_at=now + self._ttl,
            is_ephemeral=policy.client_id.startswith("oidc:"),
        )
        with self._lock:
            self._purge_locked(now)
            if len(self._sessions) >= self._max:
                oldest = min(self._sessions, key=lambda k: self._sessions[k].expires_at)
                self._sessions.pop(oldest, None)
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


def _https_cookie(settings: Settings) -> bool:
    issuer = getattr(settings, "oauth_issuer", None) or env("PUBLIC_URL") or ""
    return str(issuer).strip().lower().startswith("https://")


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


def _can_view_audit(policy: ClientPolicy, registered: frozenset[str]) -> bool:
    if "stats" not in effective_tools(registered, policy):
        return False
    return policy.client_id == "fleet" or policy.role in ("admin", "approver")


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
    secure_cookie = _https_cookie(settings)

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

    def _login_form(message: str = "", status_code: int = 200) -> HTMLResponse:
        banner = f'<div class="card err">{_esc(message)}</div>' if message else ""
        body = (
            f"{banner}"
            '<div class="card"><form method="post" action="/console/login">'
            "<p><label>Bearer token:<br>"
            '<input type="password" name="token" autocomplete="off" required></label></p>'
            '<p><button type="submit">Sign in</button></p>'
            "</form></div>"
        )
        return _html_page("Recallkeeper Console Sign In", body, status_code=status_code)

    async def console_login_get(_request: Request) -> Response:
        return _login_form()

    async def console_login_post(request: Request) -> Response:
        try:
            form = await _read_form(request)
        except ValueError:
            return _login_form("Request body too large.", status_code=413)
        bearer = form.get("token", "").strip()
        if not bearer:
            header = request.headers.get("authorization", "")
            scheme, _, value = header.partition(" ")
            if scheme.lower() == "bearer":
                bearer = value.strip()
        if not bearer:
            return _login_form("Missing bearer token.", status_code=401)
        access = await verifier.verify_token(bearer)
        if access is None:
            return _login_form("Invalid bearer token.", status_code=401)
        try:
            policy = get_policy(access.client_id)
        except RuntimeError:
            return _login_form("No policy for token.", status_code=403)
        sid, sess = sessions.create(policy)
        resp = _redirect("/console")
        resp.set_cookie(
            SESSION_COOKIE,
            sid,
            httponly=True,
            samesite="strict",
            secure=secure_cookie,
            path="/console",
            max_age=int(SESSION_TTL_SECONDS),
        )
        resp.set_cookie(
            CSRF_COOKIE,
            sess.csrf_token,
            httponly=True,
            samesite="strict",
            secure=secure_cookie,
            path="/console",
            max_age=int(SESSION_TTL_SECONDS),
        )
        return resp

    async def console_logout(request: Request) -> Response:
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

    async def console_card_answer(request: Request) -> Response:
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
                    store.answer_card,
                    card_id,
                    choice,
                    actor,
                    new_text=new_text,
                    note=note,
                    provenance=provenance,
                    client_id=policy.client_id,
                )
                await db_write(
                    record_audit_event,
                    store,
                    action="answer_card",
                    tool="console",
                    client_id=policy.client_id,
                    principal=policy.principal,
                    actor_bot=actor,
                    target_ids=[card_id],
                    detail=f"choice={choice}",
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

    async def console_receipt_undo(request: Request) -> Response:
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
                out = await db_write(store.undo, rid, client_id=policy.client_id, viewer=viewer)
                await db_write(
                    record_audit_event,
                    store,
                    action="undo",
                    tool="console",
                    client_id=policy.client_id,
                    principal=policy.principal,
                    actor_bot=viewer,
                    target_ids=[rid],
                    detail="receipt undone",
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
        sess = _current_session(request)
        if sess is None:
            return _redirect("/console/login")
        policy = sess.policy
        if not _can_view_audit(policy, registered):
            return _html_page("Forbidden", "<p>Audit log requires admin/approver or fleet stats access.</p>", sess=sess, status_code=403)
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

    mcp.custom_route("/console/login", methods=["GET"])(console_login_get)
    mcp.custom_route("/console/login", methods=["POST"])(console_login_post)
    mcp.custom_route("/console/logout", methods=["POST"])(console_logout)
    mcp.custom_route("/console", methods=["GET"])(console_home)
    mcp.custom_route("/console/cards", methods=["GET"])(console_cards_get)
    mcp.custom_route("/console/cards/{card_id}/answer", methods=["POST"])(console_card_answer)
    mcp.custom_route("/console/receipts", methods=["GET"])(console_receipts_get)
    mcp.custom_route("/console/receipts/{receipt_id}/undo", methods=["POST"])(console_receipt_undo)
    mcp.custom_route("/console/audit", methods=["GET"])(console_audit_get)
