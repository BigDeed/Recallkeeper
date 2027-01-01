"""The site profile: everything about one install that is personal to its owner.

The code ships with neutral defaults and names nobody. Who the owner is, which bots write to
this memory, which of them may read medical and id rows, and which people and things exist
before the first memory is stored all come from one local file:

    <data dir>/profile.toml          (or the path in RECALLKEEPER_PROFILE)

The file lives beside the database and is never part of the source tree. A missing file is
normal: the built-in defaults below apply. A file that cannot be parsed stops the program with
one plain sentence, because guessing at who may see restricted rows is worse than not starting.

    [owner]
    id = "owner"            # the owner's author id and entity id
    name = "Sam"            # how server-written text refers to the owner
    aliases = ["sam", "samantha"]
    entity = "owner"        # optional; defaults to id

    [bots.helper]
    name = "Helper"
    aliases = ["helper-bot"]
    privileged = false      # true: may read medical and id rows on the primary token

    [entities.car]
    name = "The car"
    type = "thing"          # person, thing or org
    aliases = ["hatchback"]
    description = "The family car."

    [compat]
    # Only for an install upgraded from a version that spelled the provenance value
    # owner_words differently: bots and policy files that still send the old spelling are
    # read as owner_words. A new install never needs this.
    owner_words_aliases = ["old_spelling"]

The profile is read once, when the package is first imported. Restart the server after
changing it.
"""

from __future__ import annotations

import os
import re
import secrets
import sys
import threading
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:
    import re._parser as _re_parser
except ImportError:  # pragma: no cover - Python <3.11 fallback
    import sre_parse as _re_parser

PROFILE_FILE_NAME = "profile.toml"
PROFILE_ENV = "PROFILE"

DEFAULT_OWNER_ID = "owner"
DEFAULT_OWNER_NAME = "the owner"
# Ids that always exist, whatever the profile says. `system` is the non-bot writer (imports,
# the seed load, migrations, the audit job); `recallkeeper` is the server's own voice;
# `assistant` gives a client that was never registered something valid to write as.
SYSTEM_BOT = "system"
SERVER_BOT = "recallkeeper"
GENERIC_BOT = "assistant"
RESERVED_BOT_IDS = frozenset({SYSTEM_BOT, SERVER_BOT})
ENTITY_TYPES = ("person", "thing", "org")
PRINCIPAL_ROLES = ("admin", "approver", "member", "service")

_SLUG = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
_PROJECT_SLUG = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")


class ProfileError(ValueError):
    """The profile file exists but cannot be used."""


@dataclass(frozen=True)
class BotSpec:
    slug: str
    name: str
    aliases: tuple[str, ...] = ()
    privileged: bool = False


@dataclass(frozen=True)
class EntitySpec:
    slug: str
    name: str
    type: str
    aliases: tuple[str, ...] = ()
    description: str = ""


@dataclass(frozen=True)
class PrincipalSpec:
    slug: str
    name: str
    role: str = "member"
    teams: tuple[str, ...] = ()
    projects: tuple[str, ...] = ()


@dataclass(frozen=True)
class TeamSpec:
    slug: str
    name: str
    projects: tuple[str, ...] = ()
    approvers: tuple[str, ...] = ()


@dataclass(frozen=True)
class SiteProfile:
    owner_id: str = DEFAULT_OWNER_ID
    owner_name: str = DEFAULT_OWNER_NAME
    owner_aliases: tuple[str, ...] = ()
    owner_entity: str = DEFAULT_OWNER_ID
    bots: tuple[BotSpec, ...] = ()
    entities: tuple[EntitySpec, ...] = ()
    owner_words_aliases: tuple[str, ...] = ()
    keep_words: tuple[str, ...] = ()
    dlp_patterns: tuple[tuple[str, re.Pattern[str]], ...] = ()
    principals: tuple[PrincipalSpec, ...] = ()
    teams: tuple[TeamSpec, ...] = ()
    internal_words: tuple[str, ...] = ()
    confidential_words: tuple[str, ...] = ()
    restricted_words: tuple[str, ...] = ()
    path: Path | None = field(default=None, compare=False)
    classification_patterns: tuple[tuple[str, re.Pattern[str]], ...] = field(
        default=(), init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        compiled: list[tuple[str, re.Pattern[str]]] = []
        for tier, words in (
            ("restricted", self.restricted_words),
            ("confidential", self.confidential_words),
            ("internal", self.internal_words),
        ):
            if words:
                pat = re.compile(
                    r"(?<![a-z0-9])(?:" + "|".join(re.escape(w) for w in words) + r")(?![a-z0-9])",
                    re.IGNORECASE,
                )
                compiled.append((tier, pat))
        object.__setattr__(self, "classification_patterns", tuple(compiled))

    def teams_for_project(self, project: str) -> tuple[str, ...]:
        """Sorted team slugs that list `project`."""
        target = project.strip().lower()
        if not target:
            return ()
        return tuple(sorted(t.slug for t in self.teams if target in t.projects))

    def registry(self) -> dict[str, tuple[str, tuple[str, ...]]]:
        """slug -> (display name, extra aliases) for every valid author id."""
        owner_display = self.owner_name if self.owner_name != DEFAULT_OWNER_NAME else "Owner"
        owner_aliases = tuple(dict.fromkeys((*self.owner_aliases, "owner")))
        reg: dict[str, tuple[str, tuple[str, ...]]] = {
            self.owner_id: (owner_display, owner_aliases),
            SERVER_BOT: ("Recallkeeper", ("neuralink",)),
            GENERIC_BOT: ("Assistant", ()),
        }
        for bot in self.bots:
            reg[bot.slug] = (bot.name, bot.aliases)
        reg[SYSTEM_BOT] = ("System", ("import", "imported", "seed", "migration", "audit"))
        return reg

    def privileged_viewers(self) -> frozenset[str]:
        """Author ids that see every row on the primary token: the owner, the server itself,
        and each bot the profile marks privileged."""
        return frozenset(
            {self.owner_id, SERVER_BOT, *(b.slug for b in self.bots if b.privileged)}
        )

    def owner_attribution_names(self) -> tuple[str, ...]:
        """Names that, written before "said" or "decided", attribute a statement to the owner.

        Only a configured name counts. The neutral default ("the owner") is a description,
        not a name a bot would quote, so an install without a profile attributes nothing by
        text alone.
        """
        if self.owner_name == DEFAULT_OWNER_NAME:
            return ()
        return (self.owner_name,)


def _str(table: str, key: str, value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ProfileError(f"{table}.{key} must be a non-empty string")
    return value.strip()


def _str_tuple(table: str, key: str, value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, list) or not all(isinstance(v, str) and v.strip() for v in value):
        raise ProfileError(f"{table}.{key} must be a list of non-empty strings")
    return tuple(v.strip() for v in value)


def _slug(table: str, value: str) -> str:
    if not _SLUG.match(value):
        raise ProfileError(
            f"{table}: id {value!r} must be lowercase letters and digits joined by hyphens"
        )
    return value


def _unknown(table: str, data: dict[str, Any], allowed: set[str]) -> None:
    extra = sorted(set(data) - allowed)
    if extra:
        raise ProfileError(f"{table}: unknown keys {extra}")


def _keep_words(value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, list):
        raise ProfileError("search.keep_words must be a list of lowercase word tokens")
    words: list[str] = []
    for item in value:
        if (
            not isinstance(item, str)
            or not item
            or any(ch.isspace() for ch in item)
            or item != item.lower()
            or not re.fullmatch(r"\w+", item)
        ):
            raise ProfileError(
                "search.keep_words must be a list of non-empty lowercase word tokens"
            )
        words.append(item)
    return tuple(dict.fromkeys(words))


_REPEAT_OPS = (_re_parser.MAX_REPEAT, _re_parser.MIN_REPEAT)


def _branch_first(items: Any, ignore_case: bool) -> set[object] | None:
    """Conservative leading-atom set for a regex branch; None means any/unknown."""
    for op, av in items:
        if op == _re_parser.AT:
            continue
        if op == _re_parser.LITERAL:
            return {chr(av).lower() if ignore_case else chr(av)}
        if op == _re_parser.IN:
            if av and av[0][0] == _re_parser.NEGATE:
                return None
            out: set[object] = set()
            for sub_op, sub_av in av:
                if sub_op == _re_parser.LITERAL:
                    out.add(chr(sub_av).lower() if ignore_case else chr(sub_av))
                elif sub_op == _re_parser.RANGE:
                    lo, hi = sub_av
                    if hi - lo > 128:
                        return None
                    for code in range(lo, hi + 1):
                        out.add(chr(code).lower() if ignore_case else chr(code))
                else:
                    return None
            return out
        if op == _re_parser.SUBPATTERN:
            return _branch_first(av[3], ignore_case)
        if op == _re_parser.BRANCH:
            merged: set[object] = set()
            for br in av[1]:
                first = _branch_first(br, ignore_case)
                if first is None:
                    return None
                merged.update(first)
            return merged
        if op in (*_REPEAT_OPS, _re_parser.POSSESSIVE_REPEAT):
            if av[0] == 0:
                return None
            return _branch_first(av[2], ignore_case)
        return None
    return None


def _check_regex_safety(raw_regex: str, table: str) -> None:
    """Reject obvious catastrophic-backtracking patterns in operator-supplied DLP regexes.

    Custom DLP patterns come from the operator-owned profile.toml (trusted config boundary).
    This static AST check catches nested variable/unbounded quantifiers, bounded exponential
    optional/branching repeats, consecutive overlapping unbounded repeats, and overlapping
    alternations inside repeats; it is not a formal ReDoS proof for arbitrary regexes.
    """
    try:
        parsed = _re_parser.parse(raw_regex)
    except (re.error, RecursionError) as exc:
        raise ProfileError(f"{table}.regex is not a valid regex: {exc}") from None
    ignore_case = bool(parsed.state.flags & re.IGNORECASE)

    def walk(sub: Any, outer_max: int, in_unbounded: bool) -> None:
        consec_unbounded = 0
        prev_first: set[object] | None = None
        for op, av in sub:
            if op in _REPEAT_OPS:
                min_c, max_c, inner = av
                is_unbounded = max_c == _re_parser.MAXREPEAT
                is_variable = max_c > min_c and max_c > 1
                is_optional_or_var = max_c > min_c
                if (is_variable and in_unbounded) or (is_unbounded and outer_max > 1):
                    raise ProfileError(
                        f"{table}.regex must not nest variable or unbounded quantifiers"
                    )
                if is_optional_or_var and outer_max >= 4:
                    choices = (max_c - min_c + 1) if not is_unbounded else 2
                    if choices ** min(outer_max, 32) > 256:
                        raise ProfileError(
                            f"{table}.regex must not nest bounded optional/variable repeats with large bounds"
                        )
                if is_unbounded:
                    cur_first = _branch_first(inner, ignore_case)
                    if consec_unbounded > 0 and (
                        prev_first is None or cur_first is None or bool(prev_first & cur_first)
                    ):
                        consec_unbounded += 1
                    else:
                        consec_unbounded = 1
                    if prev_first is None or cur_first is None:
                        prev_first = None
                    else:
                        prev_first = prev_first | cur_first
                    if consec_unbounded >= 3:
                        raise ProfileError(
                            f"{table}.regex must not chain consecutive overlapping unbounded repeats"
                        )
                else:
                    consec_unbounded = 0
                    prev_first = None
                walk(inner, max(outer_max, max_c), in_unbounded or is_unbounded)
            elif op == _re_parser.POSSESSIVE_REPEAT:
                consec_unbounded = 0
                prev_first = None
                walk(av[2], outer_max, in_unbounded)
            elif op == _re_parser.SUBPATTERN:
                consec_unbounded = 0
                prev_first = None
                walk(av[3], outer_max, in_unbounded)
            elif op == _re_parser.BRANCH:
                consec_unbounded = 0
                prev_first = None
                branches = av[1]
                if (in_unbounded or outer_max >= 4) and len(branches) > 1:
                    seen_chars: set[object] = set()
                    for br in branches:
                        first = _branch_first(br, ignore_case)
                        if first is None or (seen_chars & first):
                            raise ProfileError(
                                f"{table}.regex must not use overlapping alternatives inside a repeat"
                            )
                        seen_chars.update(first)
                for br in branches:
                    walk(br, outer_max, in_unbounded)
            elif op in (_re_parser.ASSERT, _re_parser.ASSERT_NOT):
                consec_unbounded = 0
                prev_first = None
                walk(av[1], 1, False)
            elif op == _re_parser.GROUPREF_EXISTS:
                consec_unbounded = 0
                prev_first = None
                walk(av[1], outer_max, in_unbounded)
                if av[2] is not None:
                    walk(av[2], outer_max, in_unbounded)
            else:
                consec_unbounded = 0
                prev_first = None

    walk(parsed, 1, False)


def _dlp_patterns(value: Any) -> tuple[tuple[str, re.Pattern[str]], ...]:
    """Validate operator-configured [[dlp.patterns]] entries (trusted profile.toml boundary)."""
    if value is None:
        return ()
    if not isinstance(value, list):
        raise ProfileError("dlp.patterns must be a list of tables")
    out: list[tuple[str, re.Pattern[str]]] = []
    for i, entry in enumerate(value):
        table = f"dlp.patterns[{i}]"
        if not isinstance(entry, dict):
            raise ProfileError(f"[{table}] must be a table")
        _unknown(table, entry, {"label", "regex"})
        label = _str(table, "label", entry.get("label"))
        raw_regex = entry.get("regex")
        if not isinstance(raw_regex, str) or not raw_regex:
            raise ProfileError(f"{table}.regex must be a non-empty string")
        _check_regex_safety(raw_regex, table)
        try:
            compiled = re.compile(raw_regex)
        except re.error as exc:
            raise ProfileError(f"{table}.regex is not a valid regex: {exc}") from None
        if compiled.search("") is not None:
            raise ProfileError(f"{table}.regex must not match an empty string")
        out.append((label, compiled))
    return tuple(out)


def _project_tuple(table: str, key: str, value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, list):
        raise ProfileError(f"{table}.{key} must be a list of project slugs")
    out: list[str] = []
    for item in value:
        if not isinstance(item, str) or not _PROJECT_SLUG.fullmatch(item.strip().lower()):
            raise ProfileError(
                f"{table}.{key}: invalid project {item!r}"
            )
        out.append(item.strip().lower())
    return tuple(dict.fromkeys(out))


def _slug_tuple(table: str, key: str, value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, list):
        raise ProfileError(f"{table}.{key} must be a list of slugs")
    out: list[str] = []
    for item in value:
        if not isinstance(item, str):
            raise ProfileError(f"{table}.{key} must be a list of slugs")
        out.append(_slug(f"{table}.{key}", item.strip()))
    return tuple(dict.fromkeys(out))


def _classification_words(key: str, value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, list) or not all(isinstance(v, str) and v.strip() for v in value):
        raise ProfileError(f"classification.{key} must be a list of non-empty strings")
    return tuple(dict.fromkeys(v.strip().lower() for v in value))


def parse_profile(data: dict[str, Any], path: Path | None = None) -> SiteProfile:
    """Strictly turn parsed TOML into a profile. Unknown keys are errors, not ignored."""
    _unknown(
        "profile",
        data,
        {"owner", "bots", "entities", "compat", "search", "dlp", "principals", "teams", "classification"},
    )

    compat = data.get("compat", {})
    if not isinstance(compat, dict):
        raise ProfileError("[compat] must be a table")
    _unknown("compat", compat, {"owner_words_aliases"})
    owner_words_aliases = _str_tuple("compat", "owner_words_aliases", compat.get("owner_words_aliases"))
    for alias in owner_words_aliases:
        if alias in ("owner_words", "bot_inferred", "imported"):
            raise ProfileError(f"compat.owner_words_aliases: {alias!r} is a current provenance value")

    search = data.get("search", {})
    if not isinstance(search, dict):
        raise ProfileError("[search] must be a table")
    _unknown("search", search, {"keep_words"})
    keep_words = _keep_words(search.get("keep_words"))

    dlp = data.get("dlp", {})
    if not isinstance(dlp, dict):
        raise ProfileError("[dlp] must be a table")
    _unknown("dlp", dlp, {"patterns"})
    dlp_patterns = _dlp_patterns(dlp.get("patterns"))

    classification = data.get("classification", {})
    if not isinstance(classification, dict):
        raise ProfileError("[classification] must be a table")
    _unknown("classification", classification, {"internal_words", "confidential_words", "restricted_words"})
    internal_words = _classification_words("internal_words", classification.get("internal_words"))
    confidential_words = _classification_words(
        "confidential_words", classification.get("confidential_words")
    )
    restricted_words = _classification_words(
        "restricted_words", classification.get("restricted_words")
    )

    owner = data.get("owner", {})
    if not isinstance(owner, dict):
        raise ProfileError("[owner] must be a table")
    _unknown("owner", owner, {"id", "name", "aliases", "entity"})
    owner_id = _slug("owner", _str("owner", "id", owner["id"])) if "id" in owner else DEFAULT_OWNER_ID
    if owner_id in RESERVED_BOT_IDS or owner_id == GENERIC_BOT:
        raise ProfileError(f"owner.id {owner_id!r} is a built-in id")
    owner_name = _str("owner", "name", owner["name"]) if "name" in owner else DEFAULT_OWNER_NAME
    owner_entity = (
        _slug("owner.entity", _str("owner", "entity", owner["entity"])) if "entity" in owner else owner_id
    )

    bots_raw = data.get("bots", {})
    if not isinstance(bots_raw, dict):
        raise ProfileError("[bots] must be a table of tables")
    bots: list[BotSpec] = []
    for slug, body in bots_raw.items():
        table = f"bots.{slug}"
        _slug(table, slug)
        if slug in RESERVED_BOT_IDS or slug == owner_id:
            raise ProfileError(f"{table}: {slug!r} is a built-in id and cannot be redefined")
        if not isinstance(body, dict):
            raise ProfileError(f"[{table}] must be a table")
        _unknown(table, body, {"name", "aliases", "privileged"})
        privileged = body.get("privileged", False)
        if not isinstance(privileged, bool):
            raise ProfileError(f"{table}.privileged must be true or false")
        bots.append(
            BotSpec(
                slug=slug,
                name=_str(table, "name", body["name"]) if "name" in body else slug,
                aliases=_str_tuple(table, "aliases", body.get("aliases")),
                privileged=privileged,
            )
        )

    ents_raw = data.get("entities", {})
    if not isinstance(ents_raw, dict):
        raise ProfileError("[entities] must be a table of tables")
    entities: list[EntitySpec] = []
    for slug, body in ents_raw.items():
        table = f"entities.{slug}"
        _slug(table, slug)
        if not isinstance(body, dict):
            raise ProfileError(f"[{table}] must be a table")
        _unknown(table, body, {"name", "type", "aliases", "description"})
        etype = _str(table, "type", body.get("type", "thing"))
        if etype not in ENTITY_TYPES:
            raise ProfileError(f"{table}.type must be one of {', '.join(ENTITY_TYPES)}")
        description = body.get("description", "")
        if not isinstance(description, str):
            raise ProfileError(f"{table}.description must be a string")
        entities.append(
            EntitySpec(
                slug=slug,
                name=_str(table, "name", body["name"]) if "name" in body else slug,
                type=etype,
                aliases=_str_tuple(table, "aliases", body.get("aliases")),
                description=description.strip(),
            )
        )

    principals_raw = data.get("principals", {})
    if not isinstance(principals_raw, dict):
        raise ProfileError("[principals] must be a table of tables")
    principals: list[PrincipalSpec] = []
    for slug, body in principals_raw.items():
        table = f"principals.{slug}"
        _slug(table, slug)
        if not isinstance(body, dict):
            raise ProfileError(f"[{table}] must be a table")
        _unknown(table, body, {"name", "role", "teams", "projects"})
        role = _str(table, "role", body.get("role", "member"))
        if role not in PRINCIPAL_ROLES:
            raise ProfileError(f"{table}.role must be one of {', '.join(PRINCIPAL_ROLES)}")
        principals.append(
            PrincipalSpec(
                slug=slug,
                name=_str(table, "name", body["name"]) if "name" in body else slug,
                role=role,
                teams=_slug_tuple(table, "teams", body.get("teams")),
                projects=_project_tuple(table, "projects", body.get("projects")),
            )
        )

    teams_raw = data.get("teams", {})
    if not isinstance(teams_raw, dict):
        raise ProfileError("[teams] must be a table of tables")
    teams: list[TeamSpec] = []
    for slug, body in teams_raw.items():
        table = f"teams.{slug}"
        _slug(table, slug)
        if not isinstance(body, dict):
            raise ProfileError(f"[{table}] must be a table")
        _unknown(table, body, {"name", "projects", "approvers"})
        teams.append(
            TeamSpec(
                slug=slug,
                name=_str(table, "name", body["name"]) if "name" in body else slug,
                projects=_project_tuple(table, "projects", body.get("projects")),
                approvers=_str_tuple(table, "approvers", body.get("approvers")),
            )
        )

    profile = SiteProfile(
        owner_id=owner_id,
        owner_name=owner_name,
        owner_aliases=_str_tuple("owner", "aliases", owner.get("aliases")),
        owner_entity=owner_entity,
        bots=tuple(bots),
        entities=tuple(entities),
        owner_words_aliases=owner_words_aliases,
        keep_words=keep_words,
        dlp_patterns=dlp_patterns,
        principals=tuple(principals),
        teams=tuple(teams),
        internal_words=internal_words,
        confidential_words=confidential_words,
        restricted_words=restricted_words,
        path=path,
    )
    _check_aliases(profile)
    return profile


def _norm(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", value.strip().lower()).strip("-")


def _check_aliases(profile: SiteProfile) -> None:
    """Two ids may not answer to the same name: a write would be filed under the wrong author."""
    seen: dict[str, str] = {}
    for slug, (display, extra) in profile.registry().items():
        for name in (slug, display, *extra):
            key = _norm(name)
            if not key:
                raise ProfileError(
                    f"The name {name!r} for {slug!r} must contain at least one letter or digit"
                )
            other = seen.setdefault(key, slug)
            if other != slug:
                raise ProfileError(
                    f"The name {name!r} belongs to both {other!r} and {slug!r}; give each id its own names"
                )


def profile_path() -> Path:
    """Where this install's profile is read from."""
    from recallkeeper_mcp.config import default_data_dir, env

    explicit = (env(PROFILE_ENV) or "").strip()
    if explicit:
        return Path(explicit).expanduser()
    data_dir = Path(env("DATA_DIR") or default_data_dir()).expanduser()
    return data_dir / PROFILE_FILE_NAME


def load_profile(path: Path | None = None) -> SiteProfile:
    """Read the profile at `path` (default: this install's). A missing file is the default."""
    path = path or profile_path()
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        return SiteProfile()
    except OSError as exc:
        raise ProfileError(f"Cannot read the profile {path}: {exc}") from None
    try:
        data = tomllib.loads(raw.decode("utf-8"))
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as exc:
        raise ProfileError(f"The profile {path} is not valid TOML: {exc}") from None
    try:
        return parse_profile(data, path)
    except ProfileError as exc:
        raise ProfileError(f"The profile {path} is not valid. {exc}") from None


def _toml_str(value: str) -> str:
    out: list[str] = ['"']
    for ch in value:
        code = ord(ch)
        if ch == "\\":
            out.append("\\\\")
        elif ch == '"':
            out.append('\\"')
        elif ch == "\b":
            out.append("\\b")
        elif ch == "\t":
            out.append("\\t")
        elif ch == "\n":
            out.append("\\n")
        elif ch == "\f":
            out.append("\\f")
        elif ch == "\r":
            out.append("\\r")
        elif code < 0x20 or code == 0x7F:
            out.append(f"\\u{code:04x}")
        else:
            out.append(ch)
    out.append('"')
    return "".join(out)


def write_private_atomic(path: Path, text: str) -> None:
    """Write UTF-8 text atomically via a private (0600) sibling temp file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    fd = -1
    for _ in range(32):
        candidate = path.parent / f".{path.name}.{os.getpid()}.{secrets.token_hex(6)}.tmp"
        try:
            fd = os.open(str(candidate), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            continue
        tmp_path = candidate
        break
    if tmp_path is None:
        raise OSError(f"Could not create a temporary file beside {path}")
    replaced = False
    fchmod = getattr(os, "fchmod", None)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            if os.name != "nt" and fchmod is not None:
                fchmod(fh.fileno(), 0o600)
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
        replaced = True
    finally:
        if not replaced:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass


def _toml_list(values: tuple[str, ...]) -> str:
    return "[" + ", ".join(_toml_str(v) for v in values) + "]"


def render_profile(profile: SiteProfile) -> str:
    """The profile as TOML text (the standard library reads TOML but does not write it)."""
    lines = [
        "# Recallkeeper site profile. Personal to this install: keep it beside the database,",
        "# out of any source repository. Restart the server after changing it.",
        "",
        "[owner]",
        f"id = {_toml_str(profile.owner_id)}",
    ]
    if profile.owner_name != DEFAULT_OWNER_NAME:
        lines.append(f"name = {_toml_str(profile.owner_name)}")
    if profile.owner_aliases:
        lines.append(f"aliases = {_toml_list(profile.owner_aliases)}")
    if profile.owner_entity != profile.owner_id:
        lines.append(f"entity = {_toml_str(profile.owner_entity)}")
    for bot in profile.bots:
        lines += ["", f"[bots.{bot.slug}]", f"name = {_toml_str(bot.name)}"]
        if bot.aliases:
            lines.append(f"aliases = {_toml_list(bot.aliases)}")
        if bot.privileged:
            lines.append("privileged = true")
    for ent in profile.entities:
        lines += [
            "",
            f"[entities.{ent.slug}]",
            f"name = {_toml_str(ent.name)}",
            f"type = {_toml_str(ent.type)}",
        ]
        if ent.aliases:
            lines.append(f"aliases = {_toml_list(ent.aliases)}")
        if ent.description:
            lines.append(f"description = {_toml_str(ent.description)}")
    if profile.owner_words_aliases:
        lines += ["", "[compat]", f"owner_words_aliases = {_toml_list(profile.owner_words_aliases)}"]
    if profile.keep_words:
        lines += ["", "[search]", f"keep_words = {_toml_list(profile.keep_words)}"]
    for label, pattern in profile.dlp_patterns:
        lines += [
            "",
            "[[dlp.patterns]]",
            f"label = {_toml_str(label)}",
            f"regex = {_toml_str(pattern.pattern)}",
        ]
    for principal in profile.principals:
        lines += ["", f"[principals.{principal.slug}]", f"name = {_toml_str(principal.name)}"]
        if principal.role != "member":
            lines.append(f"role = {_toml_str(principal.role)}")
        if principal.teams:
            lines.append(f"teams = {_toml_list(principal.teams)}")
        if principal.projects:
            lines.append(f"projects = {_toml_list(principal.projects)}")
    for team in profile.teams:
        lines += ["", f"[teams.{team.slug}]", f"name = {_toml_str(team.name)}"]
        if team.projects:
            lines.append(f"projects = {_toml_list(team.projects)}")
        if team.approvers:
            lines.append(f"approvers = {_toml_list(team.approvers)}")
    if profile.internal_words or profile.confidential_words or profile.restricted_words:
        lines += ["", "[classification]"]
        if profile.internal_words:
            lines.append(f"internal_words = {_toml_list(profile.internal_words)}")
        if profile.confidential_words:
            lines.append(f"confidential_words = {_toml_list(profile.confidential_words)}")
        if profile.restricted_words:
            lines.append(f"restricted_words = {_toml_list(profile.restricted_words)}")
    return "\n".join(lines) + "\n"


def write_profile(profile: SiteProfile, path: Path) -> None:
    """Write the profile privately (mode 600 where the platform has modes)."""
    text = render_profile(profile)
    parse_profile(tomllib.loads(text))  # never write a file that would not load
    write_private_atomic(path, text)


def with_bot(
    profile: SiteProfile,
    slug: str,
    name: str | None = None,
    aliases: tuple[str, ...] = (),
    privileged: bool = False,
) -> SiteProfile:
    """A copy of `profile` with one more bot. Raises ProfileError when the id or one of its
    names is already taken, so an existing bot is never silently redefined."""
    from dataclasses import replace

    _slug(f"bots.{slug}", slug)
    if slug in profile.registry():
        raise ProfileError(f"{slug!r} is already a bot id")
    bot = BotSpec(slug=slug, name=(name or slug).strip() or slug, aliases=aliases, privileged=privileged)
    updated = replace(profile, bots=(*profile.bots, bot))
    _check_aliases(updated)
    return updated


def _stat_key(path: Path) -> tuple[Path, int, int] | None:
    resolved = path.resolve()
    try:
        st = resolved.stat()
    except OSError:
        return None
    return (resolved, st.st_mtime_ns, st.st_size)


_PROFILE_LOCK = threading.RLock()

# Read at import, and atomically swappable via reload_profile().
PROFILE: SiteProfile = load_profile()
OWNER_ID: str = PROFILE.owner_id
OWNER_ENTITY: str = PROFILE.owner_entity
_PROFILE_STAT: tuple[Path, int, int] | None = (
    _stat_key(PROFILE.path) if PROFILE.path is not None else None
)


def current_profile() -> SiteProfile:
    """Return the currently active SiteProfile snapshot."""
    with _PROFILE_LOCK:
        return PROFILE


def reload_profile(path: Path | None = None, *, force: bool = False) -> SiteProfile:
    """Reload the profile if changed on disk (or when force=True), keeping last good on error."""
    global PROFILE, OWNER_ID, OWNER_ENTITY, _PROFILE_STAT
    target = path if path is not None else profile_path()
    with _PROFILE_LOCK:
        stat_now = _stat_key(target)
        if not force and stat_now is not None and stat_now == _PROFILE_STAT:
            return PROFILE
        if stat_now is None:
            if PROFILE.path is not None:
                raise ProfileError(f"Profile file is missing: {target}")
            if not force and _PROFILE_STAT is None:
                return PROFILE
        updated = load_profile(target)
        if updated.path is None and PROFILE.path is not None:
            raise ProfileError(f"Profile file is missing: {target}")
        from recallkeeper_mcp import bots

        bots.refresh_registry(updated)
        PROFILE = updated
        OWNER_ID = updated.owner_id
        OWNER_ENTITY = updated.owner_entity
        _PROFILE_STAT = stat_now
        ask_mod = sys.modules.get("recallkeeper_mcp.ask")
        if ask_mod is not None:
            for cache_name in ("note_values", "_singular_words", "_item_words"):
                cached_fn = getattr(ask_mod, cache_name, None)
                clear = getattr(cached_fn, "cache_clear", None)
                if callable(clear):
                    clear()
        return PROFILE
