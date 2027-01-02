"""FTS5 varint decoding, BM25 ranking, and keyword floor helpers for MemoryStore."""

from __future__ import annotations

from collections import OrderedDict
import json
import logging
import math
import re
from typing import TYPE_CHECKING, Any, Sequence

import numpy as np

from recallkeeper_mcp.config import RECALL_KEYWORD_MAX_DF_SHARE, RECALL_KEYWORD_MIN_DF

from recallkeeper_mcp.store_locks import _StoreMixinHost

if TYPE_CHECKING:
    from recallkeeper_mcp.vector_index import VectorSnapshot

log = logging.getLogger("recallkeeper_mcp.store")

# recall's LIKE fallback matches at most this many characters of the query.
TEXT_MATCH_CHARS = 200


_WHITESPACE = re.compile(r"\s+")

_SINGLETON_PROJECT_TAGS = ("goal", "next-step")

# FTS5's bm25 (sqlite ext/fts5/fts5_aux.c): k1, b, and the floor of a phrase's idf.
_BM25_K1 = 1.2
_BM25_B = 0.75
_BM25_MIN_IDF = 1e-6


def _fts_varints(blob: bytes) -> list[int]:
    """The SQLite varints packed in an FTS5 shadow-table value (docsize rows, averages)."""
    out: list[int] = []
    i, n = 0, len(blob)
    while i < n:
        value = 0
        for j in range(9):
            if i >= n:
                break
            byte = blob[i]
            i += 1
            if j == 8:
                value = (value << 8) | byte
                break
            value = (value << 7) | (byte & 0x7F)
            if not byte & 0x80:
                break
        out.append(value)
    return out


def _fts_row_tokens(size: bytes | None) -> int:
    """A row's length in tokens over all FTS columns, from its docsize value."""
    if not size:
        return 0
    blob = bytes(size)
    if max(blob) < 0x80:  # every column under 128 tokens: one byte each
        return sum(blob)
    return sum(_fts_varints(blob))


def _bm25_idf(rows: int, hits: int) -> float:
    """FTS5's idf of a phrase found in `hits` of `rows` rows."""
    num = rows - hits + 0.5
    den = hits + 0.5
    if rows <= 0 or hits < 0 or num <= 0.0 or den <= 0.0:
        return _BM25_MIN_IDF
    idf = math.log(num / den)
    return idf if idf > 0.0 else _BM25_MIN_IDF

def _escape_like(term: str) -> str:
    return term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _clean_utf8(text: str) -> str:
    """Replace unpaired UTF-16 surrogates so SQLite UTF-8 binding never raises."""
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return text.encode("utf-8", "replace").decode("utf-8")
    return text


_CACHE_MISSING = object()


def _lru_get(cache: dict[Any, Any], bucket: str, key: Any) -> Any:
    """Read `key` from a bounded OrderedDict bucket inside `cache`, promoting on hit."""
    store = cache.get(bucket)
    if store is None or key not in store:
        return _CACHE_MISSING
    store.move_to_end(key)
    return store[key]


def _lru_set(cache: dict[Any, Any], bucket: str, key: Any, value: Any, max_size: int) -> None:
    """Write `key` into a bounded OrderedDict bucket inside `cache`, evicting oldest entries."""
    store = cache.get(bucket)
    if store is None:
        store = OrderedDict()
        cache[bucket] = store
    store[key] = value
    store.move_to_end(key)
    while len(store) > max_size:
        store.popitem(last=False)

# Query words that never make a keyword hit "real" for the recall relevance floor. Used ONLY to
# decide whether a candidate below the semantic floor is kept; never to change the FTS query or
# the keyword ranking (stopword filtering of keyword search is deferred). A word outside this
# list must also be rare enough (the df rule in MemoryStore._real_keyword_tokens) to count.
_COMMON_GRAMMAR = """
    a an the
    i me my mine myself you your yours yourself he him his she her hers its we our ours
    they them their theirs this that these those there here some any
    is are was were be been being do does did doing done have has had having
    could would should shall might must
    what which whom whose how when where why
    of in on to for with about from by as into onto than
    and or but if so
    ll re ve
"""
# Negators match every rule written as "never ..." or "do not ...", so they say nothing about
# the topic of a query.
_COMMON_NEGATORS = "not no never nothing without cannot don doesn didn won isn aren wasn"
_COMMON_VERBS = "want wants like likes tell think know need please get make use"
_COMMON_SPANISH = "el la los las de del que en es un una y por para con se lo"
# Ordinary words that occur in bot ids or aliases (for example "doctor", "ops-lead",
# "smoke"): a person searching for them means the thing, not the bot, so they stay keywords.
_BOT_WORDS_KEPT_AS_KEYWORDS = frozenset(
    """
    agent audit bot bug code doctor import imported lead manager migration ops outlook
    owner report reporter seed smoke system zero
    """.split()
)


def _bot_name_words() -> frozenset[str]:
    """Words of registered bot ids, display names and aliases minus kept words."""
    from recallkeeper_mcp.site_profile import current_profile

    profile = current_profile()
    kept = _BOT_WORDS_KEPT_AS_KEYWORDS | frozenset(profile.keep_words)
    words: set[str] = set()
    for slug, (display, aliases) in profile.registry().items():
        for name in (slug, display, *aliases):
            words.update(re.findall(r"\w+", name.lower()))
    return frozenset(words - kept)


_BASE_COMMON_WORDS = frozenset(
    " ".join((_COMMON_GRAMMAR, _COMMON_NEGATORS, _COMMON_VERBS, _COMMON_SPANISH)).split()
)
_BOT_NAME_WORDS = _bot_name_words()

RECALL_COMMON_WORDS = _BASE_COMMON_WORDS | _BOT_NAME_WORDS


def _current_common_words() -> frozenset[str]:
    """Common words combined with the active profile's bot names minus keep_words."""
    return _BASE_COMMON_WORDS | _bot_name_words()


# A contraction ending after an apostrophe ("what's", "don't", "I'd") says nothing about the
# topic; it is dropped from the query before deciding real keywords. "O'Brien" is kept.
_CONTRACTION_ENDING = re.compile(r"(?<=\w)['\u2019](?:s|t|d|m|ll|re|ve)\b", re.IGNORECASE)


def _floor_words(query: str) -> list[str]:
    """The query words that may count as real keywords: lower case, no contraction endings,
    not in the active common words, each once. Same \\w+ tokens as the keyword search."""
    common = _current_common_words()
    text = _CONTRACTION_ENDING.sub("", query.lower())
    return [t for t in dict.fromkeys(re.findall(r"\w+", text)) if t not in common]


class StoreFtsMixin(_StoreMixinHost):
    """FTS5 keyword search, BM25 visibility-scoped ranking, and keyword-floor checks."""

    _PHRASE_CACHE_MAX = 256
    _MASK_CACHE_MAX = 64
    _STATS_ROWS_CACHE_MAX = 64
    _STATS_DF_CACHE_MAX = 256

    @staticmethod
    def _text_fallback_allowed(query: str) -> bool:
        """With embeddings on, the LIKE fallback runs only for a query that could be a partial
        word: at least 4 characters (any length for non-ASCII text such as Japanese) and one
        word of 3 or more characters that is not a common word. "the" never matches every row."""
        text = query.strip()
        if len(text) < 4 and text.isascii():
            return False
        return any(len(t) >= 3 or not t.isascii() for t in _floor_words(text))

    def _text_matches(
        self,
        query: str,
        where_sql: str,
        params: Sequence[Any],
        limit: int,
        index: VectorSnapshot | None,
        scores: np.ndarray | None,
    ) -> list[dict[str, Any]]:
        """Rows whose content contains the whole query (LIKE, ASCII case-insensitive)."""
        # SQLite refuses very long LIKE patterns ("pattern too complex"); the first
        # TEXT_MATCH_CHARS characters are plenty for a partial-word match.
        like = f"%{_escape_like(_clean_utf8(query).strip()[:TEXT_MATCH_CHARS])}%"
        rows = self._conn.execute(
            f"""
            SELECT m.* FROM memories m
            WHERE {where_sql} AND m.content LIKE ? ESCAPE '\\'
            ORDER BY m.created_at DESC, m.rowid ASC
            LIMIT ?
            """,
            (*params, like, limit),
        ).fetchall()
        out = []
        for r in rows:
            pos = index.position(r["id"]) if index is not None else None
            cos = float(scores[pos]) if pos is not None and scores is not None else None
            out.append(self._recall_item(r, None, cos, "text"))
        return out

    def _real_keyword_tokens(
        self,
        query: str,
        active: str,
        params: Sequence[Any],
        viewer: str | None = None,
        client_id: str = "fleet",
    ) -> list[str]:
        """Query words that make a keyword hit "real" for the floor: not a common word, and in
        at most max(RECALL_KEYWORD_MIN_DF, 15%) of the caller's active rows. The document
        frequency is counted with the FTS index itself (same tokenizer and stemming as the
        keyword search) over the rows the caller may see, and cached until the data changes."""
        tokens = _floor_words(query) + self._entity_named_bot_words(
            query, viewer=viewer, client_id=client_id
        )
        if not tokens:
            return []
        cache = self._stats_cache()
        scope = (active, tuple(params))
        total = _lru_get(cache, "rows-count", scope)
        if total is _CACHE_MISSING:
            total = int(
                self._conn.execute(
                    f"SELECT COUNT(*) FROM memories m WHERE {active}", tuple(params)
                ).fetchone()[0]
            )
            _lru_set(cache, "rows-count", scope, total, self._STATS_ROWS_CACHE_MAX)
        max_df = max(float(RECALL_KEYWORD_MIN_DF), RECALL_KEYWORD_MAX_DF_SHARE * total)
        out = []
        for token in tokens:
            df_key = (scope, token)
            df = _lru_get(cache, "df-count", df_key)
            if df is _CACHE_MISSING:
                df = int(
                    self._conn.execute(
                        "SELECT COUNT(*) FROM (SELECT 1 FROM memories_fts "
                        "JOIN memories m ON m.rowid = memories_fts.rowid "
                        f"WHERE memories_fts MATCH ? AND {active} LIMIT ?)",
                        (f'"{token}"', *params, int(max_df) + 1),
                    ).fetchone()[0]
                )
                _lru_set(cache, "df-count", df_key, df, self._STATS_DF_CACHE_MAX)
            if df <= max_df:
                out.append(token)
        return out

    def _entity_named_bot_words(
        self, query: str, viewer: str | None = None, client_id: str = "fleet"
    ) -> list[str]:
        """R3-c K: query words that are bot names (so RECALL_COMMON_WORDS drops them) but also
        a whole word of the name or an alias of a PERSON entity other than the owner, and not
        a word of the owner's own names: a person named like a bot ("Amos" the uncle and
        "amos" the bot). Things and orgs do not count (seed entities carry words such as
        "recallkeeper"), and a family name shared with the owner does not. They may count as real
        keywords; the document-frequency rule of _real_keyword_tokens still applies, over the
        caller's rows, so a name on most rows is still common. Unreadable person entities are
        skipped so they cannot create an existence side-channel."""
        from recallkeeper_mcp.site_profile import current_profile

        owner_ent = current_profile().owner_entity
        bot_words = _bot_name_words()
        text = _CONTRACTION_ENDING.sub("", query.lower())
        words = [t for t in dict.fromkeys(re.findall(r"\w+", text)) if t in bot_words]
        if not words:
            return []
        names: set[str] = set()
        owner: set[str] = set()
        for r in self._conn.execute("SELECT id, type, name, aliases FROM entities WHERE type = 'person'"):
            if r["id"] != owner_ent and not self._can_view_entity(r["id"], viewer, client_id):
                continue
            found = {w for n in [r["name"], *json.loads(r["aliases"] or "[]")]
                     for w in re.findall(r"\w+", n.lower())}
            (owner if r["id"] == owner_ent else names).update(found)
        return [t for t in words if t in names - owner]

    def _real_keyword_ids(
        self,
        query: str,
        ids: list[str],
        active: str,
        params: Sequence[Any],
        viewer: str | None = None,
        client_id: str = "fleet",
    ) -> set[str]:
        """The ids (among `ids`) that match at least one real keyword of the query."""
        if not ids:
            return set()
        tokens = self._real_keyword_tokens(query, active, params, viewer=viewer, client_id=client_id)
        if not tokens:
            return set()
        match = " OR ".join(f'"{t}"' for t in tokens)
        found: set[str] = set()
        for start in range(0, len(ids), 500):
            chunk = ids[start : start + 500]
            marks = ",".join("?" * len(chunk))
            found.update(
                r[0]
                for r in self._conn.execute(
                    "SELECT m.id FROM memories_fts JOIN memories m ON m.rowid = memories_fts.rowid "
                    f"WHERE memories_fts MATCH ? AND m.id IN ({marks})",
                    (match, *chunk),
                )
            )
        return found

    @staticmethod
    def _fts_phrases(query: str) -> list[str]:
        """The query's words, in order and with repeats: each is one FTS phrase."""
        return re.findall(r"\w+", _clean_utf8(query).lower())

    @staticmethod
    def _fts_query(query: str) -> str | None:
        tokens = StoreFtsMixin._fts_phrases(query)
        if not tokens:
            return None
        return " OR ".join(f'"{t}"' for t in tokens)

    def _fts_cache(self) -> dict[Any, Any]:
        """A cache for values that depend only on the memories table and its FTS index (row
        sizes, term counts, row masks). Every change to a memories row rewrites its FTS entry
        (the triggers fire on any UPDATE), and every write to the FTS index rewrites the index's
        structure record, so the cache is emptied when that record or the averages record
        changes. Writes elsewhere (vectors, review flags, the audit) keep it. Inside a write unit
        nothing is kept (the FTS index flushes at commit). Caller holds the lock and passes the
        returned dict to the helpers for one query."""
        if self._tx_depth > 0 or self._conn.in_transaction:
            return {}
        key = tuple(
            bytes(r[0] or b"")
            for r in self._conn.execute("SELECT block FROM memories_fts_data WHERE id IN (1, 10) ORDER BY id")
        )
        cc = self._conn_cache()
        if key != cc.get("fts_key"):
            cc["fts_data"] = {}
            cc["fts_key"] = key
        return cc["fts_data"]

    def _fts_index_totals(self, cache: dict[Any, Any]) -> tuple[int, float] | None:
        """(rows, average row length in tokens) of the whole FTS index, as FTS5's bm25 reads
        them (the averages record), or None when the record cannot be read. Used only to
        recover term counts from bm25 (see _phrase_tf)."""
        if "fts-index" not in cache:
            totals = None
            row = self._conn.execute("SELECT block FROM memories_fts_data WHERE id = 1").fetchone()
            if row is not None and row[0]:
                values = _fts_varints(bytes(row[0]))
                if len(values) >= 2 and values[0] > 0:
                    totals = (values[0], sum(values[1:]) / values[0])
            cache["fts-index"] = totals
        return cache["fts-index"]

    def _fts_sizes(self, cache: dict[Any, Any]) -> tuple[np.ndarray, np.ndarray]:
        """(sizes, present): each row's length in tokens over all FTS columns, and whether it
        has an FTS row, both indexed by rowid."""
        hit = cache.get("fts-sizes")
        if hit is None:
            ids_text, hex_text, n_rows = self._conn.execute(
                "SELECT group_concat(id), group_concat(hex(sz), ''), COUNT(*) FROM "
                "(SELECT id, sz FROM memories_fts_docsize ORDER BY id)"
            ).fetchone()
            mem_top = int(
                self._conn.execute("SELECT COALESCE(MAX(rowid), 0) FROM memories").fetchone()[0]
            )
            if n_rows:
                rowids = np.array(ids_text.split(","), dtype=np.int64)
                top = max(mem_top, int(rowids.max()))
            else:
                rowids = np.zeros(0, dtype=np.int64)
                top = mem_top
            sizes = np.zeros(top + 1, dtype=np.float64)
            present = np.zeros(top + 1, dtype=bool)
            if n_rows:
                present[rowids] = True
                data = np.frombuffer(bytes.fromhex(hex_text or ""), dtype=np.uint8)
                if data.size == 3 * n_rows and (data.size == 0 or int(data.max()) < 0x80):
                    # Three columns, each under 128 tokens: one varint byte per column.
                    sizes[rowids] = data.reshape(-1, 3).astype(np.int64).sum(axis=1)
                else:
                    for rowid, size in self._conn.execute("SELECT id, sz FROM memories_fts_docsize"):
                        rid = int(rowid)
                        if 0 <= rid < sizes.shape[0]:
                            sizes[rid] = _fts_row_tokens(size)
            hit = cache["fts-sizes"] = (sizes, present)
        return hit

    def _rowid_mask(
        self, cache: dict[Any, Any], where_sql: str, params: Sequence[Any], length: int
    ) -> np.ndarray:
        """A mask over rowids 0 to length - 1 that is False exactly for the rows that
        fail `where_sql` (alias m); rowids with no row stay True, so combine it with `present`.
        SQL lists the failing rows, usually few (hidden, forgotten or replaced)."""
        key = ("rowid-mask", where_sql, tuple(params), length)
        mask = _lru_get(cache, "rowid-masks", key)
        if mask is _CACHE_MISSING:
            mask = np.ones(length, dtype=bool)
            failing = [
                r[0]
                for r in self._conn.execute(
                    f"SELECT m.rowid FROM memories m WHERE (CASE WHEN {where_sql} THEN 0 ELSE 1 END) = 1",
                    tuple(params),
                )
            ]
            failing = [r for r in failing if r < length]
            if failing:
                mask[np.array(failing, dtype=np.int64)] = False
            _lru_set(cache, "rowid-masks", key, mask, self._MASK_CACHE_MAX)
        return mask

    def _phrase_counts(self, phrase: str, rowids: list[int]) -> dict[int, int]:
        """How often the phrase occurs in each given row (all columns), counted from FTS5's
        highlight markers. The slow, exact fallback of _phrase_tf."""
        out: dict[int, int] = {}
        mark = "\x01"
        for start in range(0, len(rowids), 500):
            chunk = rowids[start : start + 500]
            marks = ",".join("?" * len(chunk))
            for r in self._conn.execute(
                "SELECT memories_fts.rowid, highlight(memories_fts, 0, char(1), char(2)), "
                "highlight(memories_fts, 1, char(1), char(2)), "
                "highlight(memories_fts, 2, char(1), char(2)), m.content, m.subject, m.tags "
                "FROM memories_fts JOIN memories m ON m.rowid = memories_fts.rowid "
                f"WHERE memories_fts MATCH ? AND memories_fts.rowid IN ({marks})",
                (f'"{phrase}"', *chunk),
            ):
                marked = sum((v or "").count(mark) for v in r[1:4])
                plain = sum((v or "").count(mark) for v in r[4:7])
                out[int(r[0])] = marked - plain
        return out

    def _phrase_tf(self, cache: dict[Any, Any], phrase: str) -> tuple[np.ndarray, np.ndarray]:
        """(rowids, counts): every row of the whole index that holds the phrase, in rowid
        order, with how often it holds it. The count is recovered from SQLite's own bm25 for the
        one phrase (the formula solved for the count, with the whole-index statistics it used);
        when a count does not come out whole, the phrase is counted again with highlight().
        Either way the count is a property of the row alone."""
        store = cache.setdefault("phrase-tf", {})
        hit = store.get(phrase)
        if hit is not None:
            return hit
        ids_text, ranks_text, n = self._conn.execute(
            "SELECT group_concat(r), group_concat(s), COUNT(*) FROM (SELECT rowid AS r, "
            "bm25(memories_fts) AS s FROM memories_fts WHERE memories_fts MATCH ? ORDER BY rowid)",
            (f'"{phrase}"',),
        ).fetchone()
        if not n:
            hit = (np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float64))
        else:
            rowids = np.array(ids_text.split(","), dtype=np.int64)
            ranks = np.array(ranks_text.split(","), dtype=np.float64)
            counts = None
            totals = self._fts_index_totals(cache)
            sizes = self._fts_sizes(cache)[0]
            if (
                totals is not None
                and totals[0] >= int(n)
                and totals[1] > 0.0
                and rowids.size == ranks.size
                and int(rowids.max()) < sizes.shape[0]
            ):
                g_idf = _bm25_idf(totals[0], int(n))
                s = -ranks / g_idf
                norm = _BM25_K1 * (1 - _BM25_B + _BM25_B * sizes[rowids] / totals[1])
                denom = _BM25_K1 + 1.0 - s
                with np.errstate(divide="ignore", invalid="ignore"):
                    f = s * norm / denom
                whole = np.rint(f)
                if bool(np.all((s > 0) & (denom > 0) & (whole >= 1) & (np.abs(f - whole) <= 1e-4 * whole))):
                    counts = whole
            if counts is None:
                found = self._phrase_counts(phrase, rowids.tolist())
                counts = np.array([found.get(int(r), 0) for r in rowids], dtype=np.float64)
            hit = (rowids, counts)
        if len(store) >= self._PHRASE_CACHE_MAX:
            store.clear()
        store[phrase] = hit
        return hit

    def _keyword_ranked(
        self,
        phrases: list[str],
        where_sql: str,
        where_params: Sequence[Any],
        visible_sql: str,
        visible_params: Sequence[Any],
        k: int,
    ) -> list[str]:
        """Keyword hits for a viewer who may not see every row: ids best first, at most k.

        The score is FTS5's bm25 (same tokenizer, same phrases, k1 1.2, b 0.75, the same idf
        with its floor), but its statistics (row count, average row length, and how many rows
        hold each phrase) are counted over the rows the viewer may see, in every state, not over
        the whole index. So a viewer gets exactly the ranking it would get if the rows it may not
        see did not exist; SQLite's bm25() counts them. `where_sql` (alias m) picks the rows
        that may be returned (state, visibility and filters). Ties go to the older row (lower
        rowid). Term counts come from _phrase_tf."""
        cache = self._fts_cache()
        sizes, present = self._fts_sizes(cache)
        length = sizes.shape[0]
        visible = self._rowid_mask(cache, f"1 = 1{visible_sql}", visible_params, length) & present
        n_rows = int(np.count_nonzero(visible))
        n_tokens = float(sizes[visible].sum())
        if n_rows == 0 or n_tokens == 0:
            return []
        avgdl = n_tokens / n_rows
        # A filter on entity links reads another table, which the FTS cache does not follow.
        wanted_cache = self._stats_cache() if "memory_entities" in where_sql else cache
        wanted = self._rowid_mask(wanted_cache, where_sql, where_params, length)
        total = np.zeros(sizes.shape[0], dtype=np.float64)
        matched = np.zeros(sizes.shape[0], dtype=bool)
        terms: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for phrase in dict.fromkeys(phrases):
            rowids, counts = self._phrase_tf(cache, phrase)
            if rowids.size and int(rowids[-1]) >= length:
                # A row committed by another process after the sizes were read: not part of
                # this snapshot (the next call sees it, as the FTS records changed).
                inside = rowids < length
                rowids, counts = rowids[inside], counts[inside]
            if not rowids.size:
                continue
            seen = int(np.count_nonzero(visible[rowids]))
            keep = wanted[rowids]
            rows, f = rowids[keep], counts[keep]
            if rows.size:
                idf = _bm25_idf(n_rows, seen)
                dl = sizes[rows]
                terms[phrase] = (rows, idf * ((f * (_BM25_K1 + 1.0)) / (f + _BM25_K1 * (1 - _BM25_B + _BM25_B * dl / avgdl))))
        for phrase in phrases:  # every phrase, repeats too, in query order, as bm25() sums them
            if phrase in terms:
                rows, part = terms[phrase]
                total[rows] += part
                matched[rows] = True
        cand = np.flatnonzero(matched)
        if cand.size == 0:
            return []
        order = cand[np.lexsort((cand, -total[cand]))][:k]
        top = [int(r) for r in order]
        marks = ",".join("?" * len(top))
        ids = dict(self._conn.execute(f"SELECT rowid, id FROM memories WHERE rowid IN ({marks})", top).fetchall())
        return [ids[r] for r in top if r in ids]

    _FTS_TRIGGERS = (
        """CREATE TRIGGER IF NOT EXISTS memories_fts_insert AFTER INSERT ON memories BEGIN
            INSERT INTO memories_fts(rowid, content, subject, tags)
            VALUES (new.rowid, new.content, COALESCE(new.subject,''), new.tags);
        END""",
        """CREATE TRIGGER IF NOT EXISTS memories_fts_delete AFTER DELETE ON memories BEGIN
            INSERT INTO memories_fts(memories_fts, rowid, content, subject, tags)
            VALUES ('delete', old.rowid, old.content, COALESCE(old.subject,''), old.tags);
        END""",
        """CREATE TRIGGER IF NOT EXISTS memories_fts_update AFTER UPDATE ON memories BEGIN
            INSERT INTO memories_fts(memories_fts, rowid, content, subject, tags)
            VALUES ('delete', old.rowid, old.content, COALESCE(old.subject,''), old.tags);
            INSERT INTO memories_fts(rowid, content, subject, tags)
            VALUES (new.rowid, new.content, COALESCE(new.subject,''), new.tags);
        END""",
    )

    def _ensure_fts_triggers(self) -> None:
        def missing() -> bool:
            existing = {
                row[0]
                for row in self._conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='trigger' AND name LIKE 'memories_fts_%'"
                )
            }
            return "memories_fts_insert" not in existing

        if not missing():
            return
        with self._write_transaction():
            # Re-check under the write lock: another process may have created them.
            if missing():
                for ddl in self._FTS_TRIGGERS:
                    self._conn.execute(ddl)
                self._rebuild_fts()

    def _rebuild_fts(self) -> None:
        count = self._conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
        if count:
            self._conn.execute("INSERT INTO memories_fts(memories_fts) VALUES('rebuild')")

