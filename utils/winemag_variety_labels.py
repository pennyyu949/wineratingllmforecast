"""Human-readable WineMag ``variety`` labels for dashboards and maps."""
from __future__ import annotations

# Keys are case-folded WineMag ``variety`` strings; values are display labels.
_VARIETY_DISPLAY_NAMES: dict[str, str] = {
    "g-s-m": "Grenache-Syrah-Mourvèdre (G-S-M)",
    "portuguese red": "Portuguese Red Blends",
}

# Synonyms merged for counts, charts, map colors, and recommendation matching.
_VARIETY_GROUP_CANONICAL: dict[str, str] = {
    "shiraz": "Syrah",
    "syrah": "Syrah",
    "tinta de toro": "Tempranillo",
    "monastrell": "Mourvèdre",
    "portuguese red": "Portuguese Red Blends",
    # California Meritage is a Bordeaux-style red blend; the Meritage trademark
    # is used only by Association members, so non-members label the same wines
    # as Bordeaux-style Red Blend.
    "meritage": "Bordeaux-style Red Blend",
}


def variety_group_key(variety: str) -> str:
    """Canonical grape name for aggregation (Shiraz/Syrah → Syrah). Slice keys stay unchanged."""
    v = str(variety or "").strip()
    if not v:
        return v
    return _VARIETY_GROUP_CANONICAL.get(v.casefold(), v)


def varieties_same_grape(a: str, b: str) -> bool:
    return variety_group_key(a) == variety_group_key(b)


def variety_display_label(variety: str) -> str:
    """Human-readable UI label; internal slice keys stay unchanged."""
    v = str(variety or "").strip()
    if not v:
        return v
    alias = _VARIETY_DISPLAY_NAMES.get(v.casefold())
    if alias:
        return alias
    if v.casefold() in _VARIETY_GROUP_CANONICAL:
        return variety_group_key(v)
    return v
