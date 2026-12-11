"""Per-review historical ratings for a validate slice (dashboard scatter)."""
from __future__ import annotations

import pandas as pd


def slice_historical_ratings(
    hist_df: pd.DataFrame,
    country: str,
    province: str,
    variety: str,
) -> pd.DataFrame:
    """One row per WineMag review: ``year``, ``rating`` (0–100) for a validate slice."""
    sub = hist_df[
        (hist_df["Country"].astype(str).str.strip() == country.strip())
        & (hist_df["Province"].astype(str).str.strip() == province.strip())
        & (hist_df["Variety"].astype(str).str.strip() == variety.strip())
    ].copy()
    if sub.empty or "Rating" not in sub.columns:
        return pd.DataFrame(columns=["year", "rating"])
    sub["year"] = pd.to_numeric(sub["Year"], errors="coerce")
    sub["rating"] = pd.to_numeric(sub["Rating"], errors="coerce")
    sub = sub.dropna(subset=["year", "rating"])
    if sub.empty:
        return pd.DataFrame(columns=["year", "rating"])
    out = sub[["year", "rating"]].copy()
    out["year"] = out["year"].astype(int)
    return out.sort_values(["year", "rating"]).reset_index(drop=True)
