"""Canonical bot ids for this install.

Every write must name its author with one of these slugs. Known aliases (display
names, case, spacing and hyphen variants) are normalized to the slug. Unknown
values are rejected with a message that lists the valid ids.

The list is not in the code. The built-in ids (the owner, `recallkeeper`, `assistant` and
`system`) always exist; every other bot comes from the site profile (see site_profile.py),
where `recallkeeper bot-add` and `recallkeeper init` write them.
"""

from __future__ import annotations

import re
import threading

from recallkeeper_mcp.site_profile import SiteProfile, current_profile

_LOCK = threading.RLock()

# slug -> (display name, extra aliases). The slug and the display name are always aliases.
REGISTRY: dict[str, tuple[str, tuple[str, ...]]] = current_profile().registry()


def _norm(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", value.strip().lower()).strip("-")


def _build_aliases(reg: dict[str, tuple[str, tuple[str, ...]]]) -> dict[str, str]:
    aliases: dict[str, str] = {}
    for slug, (display, extra) in reg.items():
        for name in (slug, display, *extra):
            key = _norm(name)
            if key:
                aliases[key] = slug
    return aliases


_ALIASES: dict[str, str] = _build_aliases(REGISTRY)
_PRIVILEGED: frozenset[str] = current_profile().privileged_viewers()

# Slugs this bot was stored under before the rename. Read paths match these as well as the
# current slug, so old rows stay visible to their author and to a privileged viewer.
LEGACY_AUTHOR_ALIASES: dict[str, tuple[str, ...]] = {"recallkeeper": ("neuralink",)}


def refresh_registry(profile: SiteProfile) -> None:
    """Update REGISTRY, alias lookup, and privileged viewers atomically under _LOCK."""
    global _PRIVILEGED
    new_reg = profile.registry()
    new_aliases = _build_aliases(new_reg)
    new_privileged = profile.privileged_viewers()
    with _LOCK:
        stale = [k for k in REGISTRY if k not in new_reg]
        REGISTRY.update(new_reg)
        for k in stale:
            del REGISTRY[k]
        stale_aliases = [k for k in _ALIASES if k not in new_aliases]
        _ALIASES.update(new_aliases)
        for k in stale_aliases:
            del _ALIASES[k]
        _PRIVILEGED = new_privileged


def valid_ids() -> list[str]:
    with _LOCK:
        return sorted(REGISTRY)


def canonical_bot(value: str | None) -> str | None:
    """Return the canonical slug for a known id or alias, else None."""
    if value is None:
        return None
    key = _norm(value)
    if not key:
        return None
    with _LOCK:
        return _ALIASES.get(key)


def require_bot(value: str | None, field: str = "source_bot") -> str:
    """Normalize a known alias to its slug or raise ValueError listing valid ids."""
    canon = canonical_bot(value)
    if canon is None:
        raise ValueError(
            f"Unknown {field} {value!r}. Valid ids: {', '.join(valid_ids())}. "
            "Known aliases such as display names and case variants are normalized automatically. "
            "The owner adds a new bot with: recallkeeper bot-add <id>"
        )
    return canon


def author_match_slugs(bot: str) -> list[str]:
    """Every stored `source_bot` slug that means this bot.

    Rows written before the rename carry the old slug ("neuralink") for the same bot that is
    now "recallkeeper". A read that filters by author must match both, or an upgraded install
    would stop showing the owner their own old rows.
    """
    slugs = [bot]
    for legacy in LEGACY_AUTHOR_ALIASES.get(bot, ()):
        slugs.append(legacy)
    return slugs


def registry_listing() -> list[dict[str, object]]:
    with _LOCK:
        items = sorted(REGISTRY.items())
        privileged = _PRIVILEGED
    return [
        {
            "id": slug,
            "name": display,
            "aliases": sorted({k for a in (display, *extra) if (k := _norm(a))} - {slug}),
            "privileged": slug in privileged,
        }
        for slug, (display, extra) in items
    ]
