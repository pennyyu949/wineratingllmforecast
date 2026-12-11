"""Yearly aggregates and trend labels for validate slices only."""
from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd

from wineclimate.data.world.climate_units import (
    growing_season_mean_huss_kgkg,
    growing_season_mean_rsds_wm2,
    growing_season_total_prec_mm,
)
from wineclimate.data.world.filter import filter_to_validate_slices
from wineclimate.data.world.hemisphere import growing_months_for_country
from wineclimate.winemag.rating_aggregate import yearly_slice_rating_mean

TrendLabel = Literal["steady", "grow", "down"]

MONTH_COL_PREFIXES = ("temperature_month", "precipitation_month", "wind_month", "rsds_month", "humidity_month")

# |slope| per year-index vs pooled province std; base scaled by region/local variability.
TREND_EPSILON_BASE = 0.12
_METRIC_REF_SCALE: dict[str, float] = {
    "rating": 4.0,
    "gs_temp": 0.35,
    "gs_prec": 80.0,
    "gs_rsds": 12.0,
    "gs_huss": 0.0008,
}
_EPSILON_REGION_CLAMP = (0.55, 2.2)
_EPSILON_LOCAL_CLAMP = (0.7, 1.3)


def growing_season_mean_temp(row: pd.Series, country: str) -> float:
    months = growing_months_for_country(country)
    vals = []
    for m in months:
        col = f"temperature_month{m:02d}"
        if col in row.index:
            v = row[col]
            if pd.notna(v):
                vals.append(float(v))
    return float(np.nanmean(vals)) if vals else float("nan")


def _series_variability_scale(series: pd.Series) -> float:
    v = pd.to_numeric(series, errors="coerce").dropna().astype(float)
    if len(v) < 2:
        return float(np.nanmean(np.abs(v.values))) + 1e-9 if len(v) else 1.0
    std = float(np.std(v.values, ddof=1))
    if std > 1e-9:
        return std
    return float(np.nanmean(np.abs(v.values))) + 1e-9


def province_metric_scales(
    hist_df: pd.DataFrame,
    catalog: pd.DataFrame,
    country: str,
    province: str,
) -> dict[str, float]:
    """Pooled inter-annual std at province level (all validate varieties in slice)."""
    c, p = country.strip(), province.strip()
    slices = catalog[(catalog["country"].astype(str).str.strip() == c) & (catalog["province"].astype(str).str.strip() == p)]
    temps: list[float] = []
    precs: list[float] = []
    rsds: list[float] = []
    huss: list[float] = []
    ratings: list[float] = []
    for _, row in slices.iterrows():
        ydf = aggregate_yearly_for_slice(hist_df, c, p, str(row["variety"]))
        if ydf.empty:
            continue
        temps.extend(ydf["gs_mean_temp_c"].dropna().astype(float).tolist())
        precs.extend(ydf["gs_total_prec_mm"].dropna().astype(float).tolist())
        if "gs_mean_rsds_wm2" in ydf.columns:
            rsds.extend(ydf["gs_mean_rsds_wm2"].dropna().astype(float).tolist())
        if "gs_mean_huss_kgkg" in ydf.columns:
            huss.extend(ydf["gs_mean_huss_kgkg"].dropna().astype(float).tolist())
        ratings.extend(ydf["rating_mean"].dropna().astype(float).tolist())

    def _std(vals: list[float], metric: str) -> float:
        ref = _METRIC_REF_SCALE[metric]
        if len(vals) < 2:
            return ref
        return float(max(np.std(vals, ddof=1), ref * 0.25))

    return {
        "rating": _std(ratings, "rating"),
        "gs_temp": _std(temps, "gs_temp"),
        "gs_prec": _std(precs, "gs_prec"),
        "gs_rsds": _std(rsds, "gs_rsds"),
        "gs_huss": _std(huss, "gs_huss"),
    }


def effective_epsilon(
    metric: str,
    series: pd.Series,
    province_scales: dict[str, float],
    *,
    epsilon_base: float = TREND_EPSILON_BASE,
) -> float:
    ref = _METRIC_REF_SCALE.get(metric, 1.0)
    p_scale = province_scales.get(metric, ref)
    s_scale = _series_variability_scale(series)
    lo_r, hi_r = _EPSILON_REGION_CLAMP
    lo_l, hi_l = _EPSILON_LOCAL_CLAMP
    region_factor = float(np.clip(p_scale / ref, lo_r, hi_r))
    local_factor = float(np.clip(s_scale / (p_scale + 1e-9), lo_l, hi_l))
    return epsilon_base * region_factor * local_factor


def classify_trend(
    series: pd.Series,
    *,
    metric: str = "rating",
    province_scales: dict[str, float] | None = None,
    epsilon_base: float = TREND_EPSILON_BASE,
) -> TrendLabel:
    s = pd.to_numeric(series, errors="coerce").dropna()
    if len(s) < 3:
        return "steady"
    years = np.arange(len(s), dtype=float)
    slope = np.polyfit(years, s.values, 1)[0]
    local_scale = _series_variability_scale(s)
    if province_scales:
        prov_scale = province_scales.get(metric, local_scale)
        scale = 0.5 * local_scale + 0.5 * prov_scale
    else:
        scale = local_scale
    rel = slope / (scale + 1e-9)
    eps = (
        effective_epsilon(metric, s, province_scales, epsilon_base=epsilon_base)
        if province_scales
        else epsilon_base
    )
    if rel > eps:
        return "grow"
    if rel < -eps:
        return "down"
    return "steady"


def aggregate_yearly_for_slice(
    hist_df: pd.DataFrame,
    country: str,
    province: str,
    variety: str,
) -> pd.DataFrame:
    sub = hist_df[
        (hist_df["Country"].astype(str).str.strip() == country.strip())
        & (hist_df["Province"].astype(str).str.strip() == province.strip())
        & (hist_df["Variety"].astype(str).str.strip() == variety.strip())
    ].copy()
    if sub.empty:
        return pd.DataFrame()

    sub["Year"] = pd.to_numeric(sub["Year"], errors="coerce")
    sub = sub.dropna(subset=["Year"])
    rows = []
    for yr, grp in sub.groupby("Year", sort=True):
        row = grp.iloc[0]
        y = int(yr)
        temps = grp.apply(lambda r: growing_season_mean_temp(r, country), axis=1)
        precs = grp.apply(lambda r: growing_season_total_prec_mm(r, country, y), axis=1)
        rsds = grp.apply(lambda r: growing_season_mean_rsds_wm2(r, country), axis=1)
        huss = grp.apply(lambda r: growing_season_mean_huss_kgkg(r, country), axis=1)
        ratings = pd.to_numeric(grp["Rating"], errors="coerce")
        rows.append(
            {
                "year": y,
                "n_samples": len(grp),
                "rating_mean": yearly_slice_rating_mean(ratings),
                "rating_std": float(ratings.std()) if len(ratings) > 1 else 0.0,
                "gs_mean_temp_c": float(temps.mean()),
                "gs_total_prec_mm": float(precs.mean()),
                "gs_mean_rsds_wm2": float(rsds.mean()),
                "gs_mean_huss_kgkg": float(huss.mean()),
            }
        )
    return pd.DataFrame(rows)


def monthly_rating_correlations(hist_df: pd.DataFrame, country: str, province: str, variety: str) -> list[dict]:
    sub = hist_df[
        (hist_df["Country"].astype(str).str.strip() == country.strip())
        & (hist_df["Province"].astype(str).str.strip() == province.strip())
        & (hist_df["Variety"].astype(str).str.strip() == variety.strip())
    ].copy()
    if len(sub) < 5:
        return []
    sub["Rating"] = pd.to_numeric(sub["Rating"], errors="coerce")
    out = []
    for m in range(1, 13):
        tcol = f"temperature_month{m:02d}"
        pcol = f"precipitation_month{m:02d}"
        tc = sub[tcol].corr(sub["Rating"]) if tcol in sub.columns else np.nan
        pc = sub[pcol].corr(sub["Rating"]) if pcol in sub.columns else np.nan
        out.append(
            {
                "month": m,
                "temp_corr_with_rating": None if pd.isna(tc) else float(tc),
                "prec_corr_with_rating": None if pd.isna(pc) else float(pc),
            }
        )
    return out


def build_trends(
    yearly: pd.DataFrame,
    *,
    country: str = "",
    province: str = "",
    hist_df: pd.DataFrame | None = None,
    catalog: pd.DataFrame | None = None,
) -> dict[str, str]:
    steady = {
        "rating": "steady",
        "gs_temp": "steady",
        "gs_prec": "steady",
        "gs_rsds": "steady",
        "gs_huss": "steady",
    }
    if yearly.empty:
        return steady
    province_scales: dict[str, float] | None = None
    if country and province and hist_df is not None and catalog is not None:
        province_scales = province_metric_scales(hist_df, catalog, country, province)

    def _trend(col: str, metric: str) -> str:
        if col not in yearly.columns:
            return "steady"
        return classify_trend(yearly[col], metric=metric, province_scales=province_scales)

    return {
        "rating": _trend("rating_mean", "rating"),
        "gs_temp": _trend("gs_mean_temp_c", "gs_temp"),
        "gs_prec": _trend("gs_total_prec_mm", "gs_prec"),
        "gs_rsds": _trend("gs_mean_rsds_wm2", "gs_rsds"),
        "gs_huss": _trend("gs_mean_huss_kgkg", "gs_huss"),
    }


def filtered_historical(hist_all: pd.DataFrame, catalog: pd.DataFrame) -> pd.DataFrame:
    return filter_to_validate_slices(hist_all, catalog)
