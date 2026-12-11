"""Climate forcings for all forecast target years (LLM predicts ratings for every year)."""
from __future__ import annotations

import pandas as pd

from wineclimate.data.world.align_future import align_future_to_catalog, future_climate_for_slice
from wineclimate.data.world.climate_blob import climate_blob_from_row, interpolate_climate_blobs
from wineclimate.data.world.loaders import load_future_climate, load_historical_climate


def _province_historical_climate_by_year(
    hist_df: pd.DataFrame,
    country: str,
    province: str,
) -> dict[int, dict]:
    """Province-level mean monthly climate across varieties (historical CSV rows)."""
    sub = hist_df[
        (hist_df["Country"].astype(str).str.strip() == country.strip())
        & (hist_df["Province"].astype(str).str.strip() == province.strip())
    ]
    if sub.empty:
        return {}
    month_cols = [c for c in sub.columns if "_month" in str(c)]
    if not month_cols:
        return {}
    out: dict[int, dict] = {}
    for yr, grp in sub.groupby("Year", sort=True):
        if pd.isna(yr):
            continue
        row = grp[month_cols].mean(numeric_only=True)
        out[int(yr)] = climate_blob_from_row(row)
    return out


def climate_for_target_years(
    country: str,
    province: str,
    ssp: str,
    years: list[int],
    *,
    future_df: pd.DataFrame | None = None,
    historical_df: pd.DataFrame | None = None,
) -> dict[int, dict]:
    """
    Return monthly climate blobs for each target year (used as Meteorologist input).

    2017–2080: SSP future CSV rows when present. Years before the first CSV knot (if any):
    GS climate along the scenario path from the latest historical year toward that knot.
    **Ratings** for every target year remain LLM predictions.
    """
    fut_df = future_df if future_df is not None else align_future_to_catalog(load_future_climate(ssp))
    hist_df = historical_df if historical_df is not None else load_historical_climate(ssp)

    future_all = future_climate_for_slice(fut_df, country, province, years=None)
    hist_all = _province_historical_climate_by_year(hist_df, country, province)

    if not future_all:
        return {y: v for y, v in hist_all.items() if y in years}

    future_years = sorted(future_all.keys())
    y_future_lo = min(future_years)
    hist_years = sorted(hist_all.keys())
    y_hist_hi = hist_years[-1] if hist_years else None

    result: dict[int, dict] = {}
    for y in sorted(years):
        if y in future_all:
            result[y] = future_all[y]
            continue
        if y_hist_hi is not None and y < y_future_lo and y > y_hist_hi:
            span = float(y_future_lo - y_hist_hi)
            w = (float(y) - float(y_hist_hi)) / span if span > 0 else 0.0
            result[y] = interpolate_climate_blobs(
                hist_all[y_hist_hi],
                future_all[y_future_lo],
                weight_b=w,
            )
            continue
        bridged = False
        for y0, y1 in zip(future_years, future_years[1:]):
            if y0 < y < y1:
                span = float(y1 - y0)
                w = (float(y) - float(y0)) / span if span > 0 else 0.0
                result[y] = interpolate_climate_blobs(future_all[y0], future_all[y1], weight_b=w)
                bridged = True
                break
        if bridged:
            continue
        if y_hist_hi is not None and y <= y_hist_hi and y in hist_all:
            result[y] = hist_all[y]
    return result
