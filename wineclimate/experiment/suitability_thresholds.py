"""Shared 2080 growth-suitability bands and actionable-alternative rule (dashboard + post-process)."""
from __future__ import annotations

from typing import Literal

# growth_suitability at 2080 for the current validate variety (0–1)
SUITABILITY_SUITABLE_MIN = 0.55
SUITABILITY_MARGINAL_MIN = 0.40
ALT_SUITABILITY_UPLIFT_MIN = 0.12

# Alias used by poor-slice reconciliation (same as marginal floor).
POOR_ORIGINAL_SUITABILITY_BELOW = SUITABILITY_MARGINAL_MIN


def varieties_match(a: str, b: str) -> bool:
    from utils.winemag_variety_labels import varieties_same_grape

    if varieties_same_grape(a, b):
        return True
    return str(a or "").strip().casefold() == str(b or "").strip().casefold()


def is_actionable_2080_alternative(
    growth_suitability: float | None,
    current_variety: str,
    alt_variety: str | None,
    alt_score: float | None = None,
    *,
    no_distinct_alternative: bool = False,
) -> bool:
    """
    True when the UI should show a switch away from the current validate variety.

    Actionable when the recommended variety differs from current and either:
    - current variety is marginal/poor at 2080 (gs < 0.55), or
    - recommended variety is materially better (alt_score >= gs + 0.12).
    """
    if no_distinct_alternative:
        return False
    alt = str(alt_variety or "").strip()
    if not alt or varieties_match(current_variety, alt):
        return False
    if growth_suitability is None:
        return False
    gs = float(growth_suitability)
    if gs < SUITABILITY_SUITABLE_MIN:
        return True
    if alt_score is not None and float(alt_score) >= gs + ALT_SUITABILITY_UPLIFT_MIN:
        return True
    return False


def recommendation_mode_2080(
    growth_suitability: float | None,
    current_variety: str,
    recommended_variety: str | None,
    recommended_score: float | None = None,
    *,
    no_distinct_alternative: bool = False,
) -> Literal["retain", "switch"]:
    if is_actionable_2080_alternative(
        growth_suitability,
        current_variety,
        recommended_variety,
        recommended_score,
        no_distinct_alternative=no_distinct_alternative,
    ):
        return "switch"
    return "retain"
