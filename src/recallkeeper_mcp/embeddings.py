from __future__ import annotations

import ipaddress
import json
import logging
import math
import os
import re
import socket
import stat
import threading
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from recallkeeper_mcp.config import EMBEDDING_MODEL, env

logger = logging.getLogger(__name__)

DEFAULT_EMBEDDING_TIMEOUT = 30.0
_MAX_RESPONSE_BYTES = 64 * 1024 * 1024
_PROVIDERS = frozenset({"fastembed", "http", "disabled"})
_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Refuse HTTP redirects so Bearer tokens and HTTPS requests are never redirected."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> None:
        raise urllib.error.HTTPError(req.full_url, code, f"Redirect refused ({code})", headers, fp)


def _scrub_secret(text: str, secret: str | None) -> str:
    if secret:
        text = text.replace(secret, "<redacted>")
    return text


def _safe_url(url: str) -> str:
    """Format URL without userinfo, query string, or fragment for logs and errors."""
    try:
        parts = urllib.parse.urlsplit(url)
    except ValueError:
        return "<invalid-url>"
    host = parts.hostname or ""
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    netloc = f"{host}:{parts.port}" if parts.port is not None else host
    return f"{parts.scheme}://{netloc}{parts.path}"


def _norm_host(raw_host: str) -> str:
    return raw_host.strip().rstrip(".").lower()


def _parse_ip(host: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    cleaned = host.strip("[]")
    if "%" in cleaned:
        cleaned = cleaned.split("%", 1)[0]
    try:
        ip = ipaddress.ip_address(cleaned)
    except ValueError:
        return None
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        return ip.ipv4_mapped
    return ip


def _is_blocked_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    return bool(ip.is_link_local or ip.is_unspecified or ip.is_multicast)


def _is_loopback_host(host: str) -> bool:
    norm = _norm_host(host)
    if norm in _LOOPBACK_HOSTS:
        return True
    ip = _parse_ip(norm)
    return ip is not None and ip.is_loopback


def _check_resolved_host(host: str, port: int) -> None:
    if _parse_ip(host) is not None:
        return
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except OSError:
        return
    for info in infos:
        addr = info[4][0]
        ip = _parse_ip(str(addr))
        if ip is not None and _is_blocked_ip(ip):
            raise RuntimeError(
                f"Blocked embedding endpoint address for {host!r} "
                "(link-local, metadata, unspecified, or multicast addresses are not allowed)"
            )


def _validate_http_url(raw_url: str | None, allow_http: bool) -> tuple[str | None, str | None]:
    url = (raw_url or "").strip()
    if not url:
        return None, "RECALLKEEPER_EMBEDDING_URL is required when provider is 'http'"
    if any(ch.isspace() or ord(ch) < 0x20 or ord(ch) == 0x7F for ch in url):
        return None, "Invalid RECALLKEEPER_EMBEDDING_URL: must not contain whitespace or control chars"
    try:
        parts = urllib.parse.urlsplit(url)
        _ = parts.port  # raises ValueError for invalid ports
    except ValueError:
        return None, "Invalid RECALLKEEPER_EMBEDDING_URL"
    scheme = parts.scheme.lower()
    if scheme not in ("http", "https"):
        return None, f"Invalid RECALLKEEPER_EMBEDDING_URL scheme {scheme!r}: expected http or https"
    if not parts.hostname:
        return None, "Invalid RECALLKEEPER_EMBEDDING_URL: missing hostname"
    if parts.username is not None or parts.password is not None:
        return None, "Invalid RECALLKEEPER_EMBEDDING_URL: embedded credentials are not allowed"
    host = _norm_host(parts.hostname)
    if not host:
        return None, "Invalid RECALLKEEPER_EMBEDDING_URL: missing hostname"
    ip = _parse_ip(host)
    if ip is not None and _is_blocked_ip(ip):
        return (
            None,
            f"Blocked RECALLKEEPER_EMBEDDING_URL address {host!r}: "
            "link-local, metadata, unspecified, and multicast addresses are not allowed",
        )
    if scheme == "http" and not _is_loopback_host(host) and not allow_http:
        return (
            None,
            "HTTP embedding URL must use https:// (except loopback localhost/127.0.0.1/::1) "
            "unless RECALLKEEPER_EMBEDDING_ALLOW_HTTP=1",
        )
    return url, None


def _parse_timeout(raw: str | None) -> tuple[float | None, str | None]:
    if raw is None or not raw.strip():
        return DEFAULT_EMBEDDING_TIMEOUT, None
    try:
        timeout = float(raw.strip())
    except ValueError:
        return None, "Invalid RECALLKEEPER_EMBEDDING_TIMEOUT: expected a positive number"
    if not math.isfinite(timeout) or timeout <= 0.0:
        return None, "Invalid RECALLKEEPER_EMBEDDING_TIMEOUT: expected a positive finite number"
    return timeout, None


def _read_api_key() -> tuple[str | None, str | None]:
    raw_key = env("EMBEDDING_API_KEY")
    if raw_key is not None and raw_key.strip():
        return raw_key.strip(), None
    raw_file = env("EMBEDDING_API_KEY_FILE")
    if raw_file is None or not raw_file.strip():
        return None, None
    path = Path(raw_file.strip()).expanduser()
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0))
    except OSError as exc:
        return None, f"Could not read RECALLKEEPER_EMBEDDING_API_KEY_FILE ({type(exc).__name__})"
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            return None, "RECALLKEEPER_EMBEDDING_API_KEY_FILE is not a regular file"
        mode = st.st_mode & 0o777
        if os.name != "nt" and (mode & 0o077):
            return (
                None,
                "RECALLKEEPER_EMBEDDING_API_KEY_FILE must be mode 600 "
                f"(not group/world readable): mode {oct(mode)}",
            )
        with os.fdopen(fd, "r", encoding="utf-8", closefd=False) as fh:
            key = fh.read(65536).strip()
    except OSError as exc:
        return None, f"Could not read RECALLKEEPER_EMBEDDING_API_KEY_FILE ({type(exc).__name__})"
    finally:
        os.close(fd)
    if not key:
        return None, "RECALLKEEPER_EMBEDDING_API_KEY_FILE is empty"
    return key, None


def _parse_embedding_vector(value: Any, *, idx: int) -> np.ndarray:
    if not isinstance(value, list) or not value:
        raise ValueError(f"Embedding at index {idx} must be a non-empty list of numbers")
    if any(isinstance(x, bool) or not isinstance(x, (int, float)) for x in value):
        raise ValueError(f"Embedding at index {idx} must contain only numeric values")
    arr = np.asarray(value, dtype=np.float32)
    if arr.ndim != 1 or arr.size == 0 or not bool(np.all(np.isfinite(arr))):
        raise ValueError(f"Embedding at index {idx} must be a finite 1-D vector")
    return arr


def _parse_http_response(raw_body: bytes, expected_count: int) -> list[np.ndarray]:
    try:
        payload = json.loads(raw_body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid JSON from embedding endpoint ({type(exc).__name__})") from None
    if not isinstance(payload, dict):
        raise ValueError("Embedding response must be a JSON object")
    data = payload.get("data")
    if not isinstance(data, list) or len(data) != expected_count:
        raise ValueError(
            f"Embedding response returned {len(data) if isinstance(data, list) else 'invalid'} "
            f"items; expected {expected_count}"
        )
    has_index = any(isinstance(item, dict) and "index" in item for item in data)
    ordered: list[Any]
    if has_index:
        slots: list[Any] = [None] * expected_count
        seen: set[int] = set()
        for item in data:
            if not isinstance(item, dict):
                raise ValueError("Embedding response item must be a JSON object")
            idx = item.get("index")
            if isinstance(idx, bool) or not isinstance(idx, int) or not 0 <= idx < expected_count:
                raise ValueError("Embedding response item has an invalid index")
            if idx in seen:
                raise ValueError("Embedding response contains duplicate index values")
            seen.add(idx)
            slots[idx] = item
        ordered = slots
    else:
        ordered = data

    vectors: list[np.ndarray] = []
    expected_dim: int | None = None
    for i, item in enumerate(ordered):
        if not isinstance(item, dict) or "embedding" not in item:
            raise ValueError(f"Embedding response item {i} is missing 'embedding'")
        vec = _parse_embedding_vector(item["embedding"], idx=i)
        if expected_dim is None:
            expected_dim = int(vec.size)
        elif int(vec.size) != expected_dim:
            raise ValueError("Embedding response returned inconsistent vector dimensions")
        vectors.append(vec)
    return vectors


class _HttpEmbeddingModel:
    """OpenAI-compatible /v1/embeddings client using Python stdlib only."""

    def __init__(
        self,
        url: str,
        model_name: str,
        *,
        api_key: str | None = None,
        timeout: float = DEFAULT_EMBEDDING_TIMEOUT,
    ) -> None:
        self._url = url
        self._safe_url = _safe_url(url)
        self._model_name = model_name
        self._api_key = api_key
        self._timeout = timeout
        self._transport: Any = None
        host = _norm_host(urllib.parse.urlsplit(url).hostname or "")
        handlers: list[urllib.request.BaseHandler] = [_NoRedirectHandler()]
        if _is_loopback_host(host):
            handlers.insert(0, urllib.request.ProxyHandler({}))
        self._opener = urllib.request.build_opener(*handlers)

    def embed(self, texts: list[str]) -> list[np.ndarray]:
        parts = urllib.parse.urlsplit(self._url)
        host = _norm_host(parts.hostname or "")
        port = parts.port or (443 if parts.scheme.lower() == "https" else 80)
        if self._transport is None:
            _check_resolved_host(host, port)
        body = json.dumps({"model": self._model_name, "input": texts}).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        req = urllib.request.Request(self._url, data=body, headers=headers, method="POST")
        try:
            with self._opener.open(req, timeout=self._timeout) as resp:
                raw = resp.read(_MAX_RESPONSE_BYTES + 1)
        except urllib.error.HTTPError as exc:
            try:
                exc.close()
            except Exception:  # noqa: BLE001 - best-effort response close
                pass
            err = f"HTTP embedding request to {self._safe_url} failed with status {exc.code}"
            raise RuntimeError(_scrub_secret(err, self._api_key)) from None
        except Exception as exc:  # noqa: BLE001 - wrap transport errors without leaking secrets
            msg = _scrub_secret(f"{type(exc).__name__}: {exc}", self._api_key)
            raise RuntimeError(f"HTTP embedding request to {self._safe_url} failed ({msg})") from None
        if len(raw) > _MAX_RESPONSE_BYTES:
            raise RuntimeError(f"HTTP embedding response from {self._safe_url} exceeded size limit")
        return _parse_http_response(raw, len(texts))


def _resolve_provider_config() -> tuple[str, str, dict[str, Any], str | None]:
    raw_provider = (env("EMBEDDING_PROVIDER") or "fastembed").strip().lower()
    model_name = (env("EMBEDDING_MODEL") or "").strip() or EMBEDDING_MODEL
    if raw_provider not in _PROVIDERS:
        return (
            raw_provider,
            model_name,
            {},
            f"Unknown RECALLKEEPER_EMBEDDING_PROVIDER {raw_provider!r}: expected fastembed, http, or disabled",
        )
    if raw_provider == "disabled":
        return "disabled", model_name, {}, "Embeddings disabled by RECALLKEEPER_EMBEDDING_PROVIDER=disabled"
    if raw_provider == "fastembed":
        return "fastembed", model_name, {}, None
    allow_http = (env("EMBEDDING_ALLOW_HTTP") or "").strip() == "1"
    url, url_err = _validate_http_url(env("EMBEDDING_URL"), allow_http)
    if url_err or url is None:
        return "http", model_name, {}, url_err
    timeout, timeout_err = _parse_timeout(env("EMBEDDING_TIMEOUT"))
    if timeout_err or timeout is None:
        return "http", model_name, {}, timeout_err
    api_key, key_err = _read_api_key()
    if key_err:
        return "http", model_name, {}, key_err
    return "http", model_name, {"url": url, "api_key": api_key, "timeout": timeout}, None


@dataclass
class EmbeddingService:
    model_name: str
    enabled: bool
    _model: object | None = None
    last_error: str | None = None
    provider: str = "fastembed"
    _embed_lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)
    _load_lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)
    _url: str | None = field(default=None, repr=False, compare=False)
    _api_key: str | None = field(default=None, repr=False, compare=False)
    _timeout: float = field(default=DEFAULT_EMBEDDING_TIMEOUT, repr=False, compare=False)

    @staticmethod
    def _new_model(local_files_only: bool) -> object:
        """The only place that imports fastembed and builds the default model."""
        from fastembed import TextEmbedding

        return TextEmbedding(model_name=EMBEDDING_MODEL, local_files_only=local_files_only)

    @classmethod
    def _build_fastembed_model(cls, model_name: str, local_files_only: bool) -> object:
        # Preserve 1-arg monkeypatching of _new_model by existing tests even with custom model_name.
        if model_name == EMBEDDING_MODEL or cls._new_model is not _DEFAULT_NEW_MODEL:
            return cls._new_model(local_files_only)
        from fastembed import TextEmbedding

        return TextEmbedding(model_name=model_name, local_files_only=local_files_only)

    @classmethod
    def _load(
        cls, allow_download: bool, model_name: str = EMBEDDING_MODEL
    ) -> tuple[object | None, str | None]:
        """Try the local cache first, then (if allowed) the network. Never raises."""
        try:
            model = cls._build_fastembed_model(model_name, local_files_only=True)
            logger.info("Embedding model loaded from local cache: %s", model_name)
            return model, None
        except Exception as exc:  # noqa: BLE001 - degrade to keyword-only search
            local_err = f"{type(exc).__name__}: {exc}"
        if not allow_download:
            logger.warning("Embeddings disabled, model not cached (%s)", local_err)
            return None, local_err
        try:
            model = cls._build_fastembed_model(model_name, local_files_only=False)
            logger.info("Embedding model loaded after download: %s", model_name)
            return model, None
        except Exception as exc:  # noqa: BLE001
            err = f"{type(exc).__name__}: {exc}"
            logger.warning("Embeddings disabled (%s)", err)
            return None, err

    @classmethod
    def create(cls, allow_download: bool = True) -> EmbeddingService:
        provider, model_name, http_cfg, cfg_err = _resolve_provider_config()
        if cfg_err is not None:
            if provider == "disabled":
                logger.info("%s", cfg_err)
            else:
                logger.warning("Embeddings disabled (%s)", cfg_err)
            return cls(
                model_name=model_name,
                enabled=False,
                _model=None,
                last_error=cfg_err,
                provider=provider,
            )
        if provider == "http":
            url = str(http_cfg["url"])
            api_key = http_cfg.get("api_key")
            timeout = float(http_cfg["timeout"])
            model = _HttpEmbeddingModel(url, model_name, api_key=api_key, timeout=timeout)
            logger.info("HTTP embedding provider configured: %s (%s)", _safe_url(url), model_name)
            return cls(
                model_name=model_name,
                enabled=True,
                _model=model,
                last_error=None,
                provider="http",
                _url=url,
                _api_key=api_key,
                _timeout=timeout,
            )
        model_obj, err = cls._load(allow_download, model_name=model_name)
        return cls(
            model_name=model_name,
            enabled=model_obj is not None,
            _model=model_obj,
            last_error=err,
            provider="fastembed",
        )

    def try_load(self, allow_download: bool) -> bool:
        """Load the model if not yet enabled. Safe to call from a background thread."""
        with self._load_lock:
            if self.enabled:
                return True
            if self.provider == "disabled":
                return False
            if self.provider == "http":
                if self._url is not None:
                    allow_http = (env("EMBEDDING_ALLOW_HTTP") or "").strip() == "1"
                    url, url_err = _validate_http_url(self._url, allow_http)
                    if url_err or url is None:
                        self.last_error = url_err
                        return False
                    api_key = self._api_key
                    timeout = self._timeout
                    if not math.isfinite(timeout) or timeout <= 0.0:
                        self.last_error = "Invalid HTTP embedding timeout"
                        return False
                else:
                    provider, model_name, http_cfg, cfg_err = _resolve_provider_config()
                    if provider != "http" or cfg_err is not None:
                        self.last_error = cfg_err
                        return False
                    self.model_name = model_name
                    url = str(http_cfg["url"])
                    api_key = http_cfg.get("api_key")
                    timeout = float(http_cfg["timeout"])
                    self._url = url
                    self._api_key = api_key
                    self._timeout = timeout
                self._model = _HttpEmbeddingModel(url, self.model_name, api_key=api_key, timeout=timeout)
                self.last_error = None
                self.enabled = True
                return True
            if self.provider != "fastembed":
                return False
            model, err = self._load(allow_download, model_name=self.model_name)
            self.last_error = err
            if model is not None:
                self._model = model
                self.enabled = True
            return self.enabled

    def embed(self, texts: list[str]) -> list[np.ndarray]:
        if not self.enabled or self._model is None or not texts:
            return []
        with self._embed_lock:
            try:
                raw_vectors = list(self._model.embed(texts))  # type: ignore[attr-defined]
            except Exception as exc:
                self.last_error = _scrub_secret(f"{type(exc).__name__}: {exc}", self._api_key)
                raise
            if len(raw_vectors) != len(texts):
                err = f"Embedding provider returned {len(raw_vectors)} vectors; expected {len(texts)}"
                self.last_error = err
                raise ValueError(err)
            out: list[np.ndarray] = []
            expected_dim: int | None = None
            for i, vec in enumerate(raw_vectors):
                arr = np.asarray(vec, dtype=np.float32).reshape(-1)
                if arr.size == 0 or not bool(np.all(np.isfinite(arr))):
                    err = f"Embedding provider returned a non-finite or empty vector at index {i}"
                    self.last_error = err
                    raise ValueError(err)
                if expected_dim is None:
                    expected_dim = int(arr.size)
                elif int(arr.size) != expected_dim:
                    err = (
                        f"Embedding provider returned inconsistent vector dimensions "
                        f"({int(arr.size)} != {expected_dim}) at index {i}"
                    )
                    self.last_error = err
                    raise ValueError(err)
                out.append(arr)
            self.last_error = None
            return out

    @property
    def dimension(self) -> int:
        model_dim = getattr(self._model, "dimension", None)
        if isinstance(model_dim, int) and not isinstance(model_dim, bool) and 1 <= model_dim <= 4096:
            return model_dim
        raw_dim = os.environ.get("RECALLKEEPER_EMBEDDING_DIM", "").strip()
        if raw_dim:
            try:
                parsed = int(raw_dim)
            except ValueError:
                raise ValueError(f"Invalid RECALLKEEPER_EMBEDDING_DIM: {raw_dim!r}") from None
            if not 1 <= parsed <= 4096:
                raise ValueError(
                    f"Invalid RECALLKEEPER_EMBEDDING_DIM {parsed}: expected 1..4096"
                )
            return parsed
        return 384

    def embed_one(self, text: str) -> np.ndarray | None:
        vecs = self.embed([text])
        return vecs[0] if vecs else None


_DEFAULT_NEW_MODEL = EmbeddingService._new_model


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    af = np.asarray(a, dtype=np.float64)
    bf = np.asarray(b, dtype=np.float64)
    denom = float(np.linalg.norm(af) * np.linalg.norm(bf))
    if denom == 0.0 or not math.isfinite(denom):
        return 0.0
    val = float(np.dot(af, bf) / denom)
    return val if math.isfinite(val) else 0.0


def pack_vector(vec: np.ndarray) -> bytes:
    return vec.astype(np.float32).tobytes()


def unpack_vector(data: bytes) -> np.ndarray:
    return np.frombuffer(data, dtype=np.float32)


_TRUTHY_ENV = frozenset({"1", "true", "yes", "on"})
_RERANK_WORD_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.\-]*")
_RERANK_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "did", "do", "does", "for",
        "from", "how", "in", "is", "it", "of", "on", "or", "the", "to", "was", "were",
        "what", "when", "where", "which", "who", "why", "with",
    }
)
_RERANK_LOCK = threading.Lock()
_RERANK_MODEL_CACHE: dict[str, object | None] = {}


def rerank_enabled() -> bool:
    """True when RECALLKEEPER_RERANK is explicitly enabled."""
    return (env("RERANK") or "").strip().lower() in _TRUTHY_ENV


def _rerank_tokens(text: str) -> list[str]:
    return [t.lower() for t in _RERANK_WORD_RE.findall(text or "")]


def _rerank_query_tokens(query: str) -> list[str]:
    raw = _rerank_tokens(query)
    filtered = [t for t in raw if t not in _RERANK_STOPWORDS]
    return filtered or raw


def _is_identifier_token(token: str, raw_query: str) -> bool:
    if any(ch.isdigit() or ch in "_-." for ch in token):
        return True
    return bool(len(token) >= 2 and re.search(rf"\b{re.escape(token.upper())}\b", raw_query))


def _late_interaction_score(query: str, q_tokens: list[str], item: dict[str, Any]) -> float:
    if not q_tokens:
        return 0.0
    content = str(item.get("content") or "")
    subject = str(item.get("subject") or "")
    raw_tags = item.get("tags") or []
    tags_text = " ".join(str(t) for t in raw_tags) if isinstance(raw_tags, (list, tuple)) else str(raw_tags)
    raw_entities = item.get("entities") or []
    ents_text = " ".join(str(e) for e in raw_entities) if isinstance(raw_entities, (list, tuple)) else str(raw_entities)
    doc_tokens = _rerank_tokens(f"{content} {subject} {tags_text}")
    doc_set = set(doc_tokens)
    meta_tokens = set(_rerank_tokens(f"{subject} {tags_text} {ents_text}"))
    raw_hay = f"{content} {subject} {tags_text} {ents_text}".lower()

    unique_q = list(dict.fromkeys(q_tokens))
    cov_sum = 0.0
    for tok in unique_q:
        if tok in doc_set or tok in meta_tokens:
            cov_sum += 1.0
        elif len(tok) >= 4 and any(dt.startswith(tok) or tok.startswith(dt) for dt in doc_set if len(dt) >= 4):
            cov_sum += 0.5
    coverage = cov_sum / len(unique_q)

    if len(q_tokens) >= 2:
        positions: dict[str, list[int]] = {}
        for idx, dt in enumerate(doc_tokens):
            positions.setdefault(dt, []).append(idx)
        bigram_sum = 0.0
        pair_count = len(q_tokens) - 1
        for a, b in zip(q_tokens, q_tokens[1:]):
            pos_a = positions.get(a)
            pos_b = positions.get(b)
            if not pos_a or not pos_b:
                continue
            if any(pb == pa + 1 for pa in pos_a for pb in pos_b):
                bigram_sum += 1.0
            elif any(1 <= pb - pa <= 4 for pa in pos_a for pb in pos_b):
                bigram_sum += 0.5
        proximity = bigram_sum / pair_count
    else:
        tok = q_tokens[0]
        proximity = 1.0 if tok in meta_tokens else (0.75 if tok in doc_set else 0.0)

    id_tokens = [tok for tok in unique_q if _is_identifier_token(tok, query)]
    if id_tokens:
        id_hits = sum(1.0 for tok in id_tokens if tok in raw_hay or tok in meta_tokens)
        exact_score = id_hits / len(id_tokens)
    else:
        exact_hits = sum(1.0 for tok in unique_q if tok in meta_tokens)
        exact_score = exact_hits / len(unique_q)

    return 0.55 * coverage + 0.25 * proximity + 0.20 * exact_score


def _normalize_scores(values: list[float]) -> list[float]:
    if not values:
        return []
    lo = min(values)
    hi = max(values)
    span = hi - lo
    if not math.isfinite(span) or span <= 1e-12:
        return [1.0 for _ in values]
    return [(v - lo) / span for v in values]


def _base_item_scores(items: list[dict[str, Any]]) -> list[float]:
    raw: list[float] = []
    for idx, item in enumerate(items):
        score = item.get("score")
        cos = item.get("cosine")
        if isinstance(score, (int, float)) and not isinstance(score, bool) and math.isfinite(float(score)):
            raw.append(float(score))
        elif isinstance(cos, (int, float)) and not isinstance(cos, bool) and math.isfinite(float(cos)):
            raw.append(max(0.0, float(cos)))
        else:
            raw.append(1.0 / (1.0 + idx))
    if not raw:
        return []
    lo = min(raw)
    hi = max(raw)
    if lo >= 0.0 and hi > 0.0:
        return [v / hi for v in raw]
    return _normalize_scores(raw)


def _load_cross_encoder(model_name: str) -> object | None:
    with _RERANK_LOCK:
        if model_name in _RERANK_MODEL_CACHE:
            return _RERANK_MODEL_CACHE[model_name]
        try:
            from fastembed.rerank.cross_encoder import TextCrossEncoder

            model: object | None = TextCrossEncoder(model_name=model_name)
        except Exception as exc:  # noqa: BLE001 - degrade cleanly to deterministic reranker
            logger.warning("Cross-encoder reranker %r unavailable (%s); using deterministic fallback", model_name, type(exc).__name__)
            model = None
        _RERANK_MODEL_CACHE[model_name] = model
        return model


def _cross_encoder_scores(model_name: str, query: str, items: list[dict[str, Any]]) -> list[float] | None:
    model = _load_cross_encoder(model_name)
    if model is None:
        return None
    docs = [str(item.get("content") or "") for item in items]
    try:
        raw = [float(s) for s in model.rerank(query, docs)]  # type: ignore[attr-defined]
    except Exception as exc:  # noqa: BLE001 - degrade cleanly to deterministic reranker
        logger.warning("Cross-encoder rerank failed (%s); using deterministic fallback", type(exc).__name__)
        return None
    if len(raw) != len(items) or not all(math.isfinite(s) for s in raw):
        return None
    return _normalize_scores(raw)


def rerank_candidates(
    query: str,
    items: list[dict[str, Any]],
    *,
    top_k: int | None = None,
    enabled: bool | None = None,
) -> list[dict[str, Any]]:
    """Optionally rerank recall candidates deterministically or via optional ONNX cross-encoder."""
    is_on = rerank_enabled() if enabled is None else bool(enabled)
    if not is_on or len(items) <= 1 or not (query or "").strip():
        return items[:top_k] if top_k is not None else list(items)
    base_norm = _base_item_scores(items)
    rerank_model = (env("RERANK_MODEL") or "").strip()
    secondary: list[float] | None = None
    if rerank_model:
        secondary = _cross_encoder_scores(rerank_model, query, items)
    if secondary is None:
        q_tokens = _rerank_query_tokens(query)
        secondary = [_late_interaction_score(query, q_tokens, item) for item in items]
    order = sorted(
        range(len(items)),
        key=lambda i: (-(0.72 * base_norm[i] + 0.28 * secondary[i]), i),
    )
    ranked = [items[i] for i in order]
    return ranked[:top_k] if top_k is not None else ranked
