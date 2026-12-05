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

from recallkeeper_mcp.site_profile import PROFILE

# slug -> (display name, extra aliases). The slug and the display name are always aliases.
REGISTRY: dict[str, tuple[str, tuple[str, ...]]] = PROFILE.registry()


def _norm(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", value.strip().lower()).strip("-")


_ALIASES: dict[str, str] = {}
for _slug, (_display, _extra) in REGISTRY.items():
    for _name in (_slug, _display, *_extra):
        _ALIASES[_norm(_name)] = _slug

# Slugs this bot was stored under before the rename. Read paths match these as well as the
# current slug, so old rows stay visible to their author and to a privileged viewer.
LEGACY_AUTHOR_ALIASES: dict[str, tuple[str, ...]] = {"recallkeeper": ("neuralink",)}


def valid_ids() -> list[str]:
    return sorted(REGISTRY)


def canonical_bot(value: str | None) -> str | None:
    """Return the canonical slug for a known id or alias, else None."""
    if value is None:
        return None
    return _ALIASES.get(_norm(value))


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
    privileged = PROFILE.privileged_viewers()
    return [
        {
            "id": slug,
            "name": display,
            "aliases": sorted({_norm(a) for a in (display, *extra)} - {slug}),
            "privileged": slug in privileged,
        }
        for slug, (display, extra) in sorted(REGISTRY.items())
    ]
