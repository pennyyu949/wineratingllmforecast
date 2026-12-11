"""WineMag points aggregated by vintage year."""
from __future__ import annotations

import pandas as pd


def yearly_rating_summary(df: pd.DataFrame) -> pd.DataFrame:
    if "points" not in df.columns:
        return pd.DataFrame()
    sub = df[["parsed_year", "points"]].copy()
    sub["parsed_year"] = pd.to_numeric(sub["parsed_year"], errors="coerce")
    sub["points"] = pd.to_numeric(sub["points"], errors="coerce")
    sub = sub.dropna(subset=["parsed_year", "points"])
    if sub.empty:
        return pd.DataFrame()
    sub["parsed_year"] = sub["parsed_year"].astype(int)
    out = (
        sub.groupby("parsed_year", sort=True)["points"]
        .agg(n="count", mean="mean", median="median", min="min", max="max")
        .reset_index()
        .rename(columns={"parsed_year": "year"})
    )
    for col in ("mean", "median", "min", "max"):
        out[col] = out[col].round(2)
    out["n"] = out["n"].astype(int)
    return out
