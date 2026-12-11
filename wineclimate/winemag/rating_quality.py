"""WineMag 0–100 score → editorial quality tier (Classic … Acceptable)."""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class WinemagRatingQuality:
    min_score: int
    max_score: int
    label: str
    description: str

    @property
    def score_range(self) -> str:
        return f"{self.min_score}–{self.max_score}"


# Wine Spectator / WineMag editorial scale (highest tier first for lookup).
WINEMAG_RATING_QUALITY_TIERS: tuple[WinemagRatingQuality, ...] = (
    WinemagRatingQuality(98, 100, "Classic", "The Pinnacle of quality"),
    WinemagRatingQuality(94, 97, "Superb", "A great achievement"),
    WinemagRatingQuality(90, 93, "Excellent", "Highly recommended"),
    WinemagRatingQuality(87, 89, "Very Good", "Often good value; well recommended"),
    WinemagRatingQuality(83, 86, "Good", "Suitable for everyday consumption, often good value"),
    WinemagRatingQuality(80, 82, "Acceptable", "Can be employed in casual, less-critical circumstances"),
)


def classify_winemag_rating(rating: float | None) -> WinemagRatingQuality | None:
    """Map a WineMag 0–100 score to its editorial quality tier, if in 80–100."""
    if rating is None:
        return None
    try:
        r = float(rating)
    except (TypeError, ValueError):
        return None
    if pd.isna(r):
        return None
    for tier in WINEMAG_RATING_QUALITY_TIERS:
        if tier.min_score <= r <= tier.max_score:
            return tier
    return None


def format_winemag_quality_short(rating: float | None) -> str:
    """One-line label for tables and metrics (e.g. ``Excellent — Highly recommended``)."""
    tier = classify_winemag_rating(rating)
    if tier is None:
        return "—"
    return f"{tier.label} — {tier.description}"


def winemag_quality_reference_table() -> pd.DataFrame:
    """Reference table for dashboard / docs."""
    return pd.DataFrame(
        [
            {
                "Score": t.score_range,
                "Quality": t.label,
                "Meaning": t.description,
            }
            for t in WINEMAG_RATING_QUALITY_TIERS
        ]
    )


def annotate_winemag_quality_columns(
    df: pd.DataFrame,
    rating_columns: list[str],
    *,
    suffix: str = " (WineMag quality)",
) -> pd.DataFrame:
    """Append one quality column per numeric rating column."""
    out = df.copy()
    for col in rating_columns:
        if col not in out.columns:
            continue
        out[f"{col}{suffix}"] = pd.to_numeric(out[col], errors="coerce").map(format_winemag_quality_short)
    return out
