"""Build validate-slice EnvSim calibration documents for RAG."""
from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from utils.winemag_geo_centroids import province_centroid, province_elevation_m

# EnvSim vector: lat, lon, elevation_km, climate means (5), trends (3) = 11 dims
ENVSIM_FEATURE_DIM = 11
from wineclimate.data.world.aggregate_yearly import aggregate_yearly_for_slice, build_trends
from wineclimate.data.world.catalog import load_validate_catalog
from wineclimate.data.world.filter import filter_to_validate_slices
from wineclimate.data.world.loaders import load_historical_climate

logger = logging.getLogger(__name__)

_TREND_VAL = {"steady": 0.0, "grow": 1.0, "down": -1.0}


def _recent_means(yearly_df: pd.DataFrame, n: int = 5) -> dict[str, float]:
    if yearly_df.empty:
        return {}
    tail = yearly_df.sort_values("year").tail(n)
    out: dict[str, float] = {}
    for col in (
        "rating_mean",
        "gs_mean_temp_c",
        "gs_total_prec_mm",
        "gs_mean_rsds_wm2",
        "gs_mean_huss_kgkg",
    ):
        if col in tail.columns:
            v = pd.to_numeric(tail[col], errors="coerce").dropna()
            if len(v):
                out[col] = float(v.mean())
    return out


def slice_summary_text(
    country: str,
    province: str,
    variety: str,
    yearly_df: pd.DataFrame,
    trends: dict[str, str],
    n_samples: int,
    *,
    elevation_m: float | None = None,
) -> str:
    means = _recent_means(yearly_df)
    lines = [
        f"Validate slice: {country} / {province} / {variety} (N={n_samples} reviews).",
        f"Trends: rating={trends.get('rating')}, gs_temp={trends.get('gs_temp')}, "
        f"gs_prec={trends.get('gs_prec')}, gs_rsds={trends.get('gs_rsds')}, "
        f"gs_huss={trends.get('gs_huss')}.",
    ]
    if means:
        parts = [f"{k}≈{v:.4g}" for k, v in means.items()]
        lines.append("Recent-year means: " + ", ".join(parts) + ".")
    if not yearly_df.empty:
        yr_span = f"{int(yearly_df['year'].min())}-{int(yearly_df['year'].max())}"
        lines.append(f"Years covered: {yr_span} ({len(yearly_df)} annual points).")
    elev = elevation_m if elevation_m is not None else province_elevation_m(country, province)
    if elev is not None:
        label = "Elevation" if elevation_m is not None else "Province elevation (approx)"
        lines.append(f"{label}: {elev:.0f} m.")
    return " ".join(lines)


def _elevation_km(country: str, province: str, elevation_m: float | None = None) -> float:
    elev = elevation_m
    if elev is None:
        elev = province_elevation_m(country, province)
    if elev is None or not np.isfinite(elev):
        return float("nan")
    return float(elev) / 1000.0


def slice_feature_vector(
    country: str,
    province: str,
    yearly_df: pd.DataFrame,
    trends: dict[str, str],
    *,
    elevation_m: float | None = None,
) -> np.ndarray:
    coord = province_centroid(country, province)
    lat = float(coord[0]) if coord else 0.0
    lon = float(coord[1]) if coord else 0.0
    means = _recent_means(yearly_df)
    return np.array(
        [
            lat,
            lon,
            _elevation_km(country, province, elevation_m),
            means.get("rating_mean", np.nan),
            means.get("gs_mean_temp_c", np.nan),
            means.get("gs_total_prec_mm", np.nan),
            means.get("gs_mean_rsds_wm2", np.nan),
            means.get("gs_mean_huss_kgkg", np.nan),
            _TREND_VAL.get(str(trends.get("rating", "steady")), 0.0),
            _TREND_VAL.get(str(trends.get("gs_temp", "steady")), 0.0),
            _TREND_VAL.get(str(trends.get("gs_prec", "steady")), 0.0),
        ],
        dtype=float,
    )


def build_slice_documents(
    *,
    ssp: str = "ssp126",
    catalog: pd.DataFrame | None = None,
    hist_df: pd.DataFrame | None = None,
) -> list[dict[str, Any]]:
    cat = catalog if catalog is not None else load_validate_catalog()
    hist_all = hist_df if hist_df is not None else load_historical_climate(ssp)
    hist = filter_to_validate_slices(hist_all, cat)
    docs: list[dict[str, Any]] = []
    for _, row in cat.iterrows():
        country = str(row["country"]).strip()
        province = str(row["province"]).strip()
        variety = str(row["variety"]).strip()
        n_samples = int(row["n_samples"])
        try:
            yearly_df = aggregate_yearly_for_slice(hist, country, province, variety)
            trends = build_trends(
                yearly_df, country=country, province=province, hist_df=hist, catalog=cat
            )
        except Exception as e:
            logger.warning("slice index skip %s/%s/%s: %s", country, province, variety, e)
            continue
        text = slice_summary_text(country, province, variety, yearly_df, trends, n_samples)
        feat = slice_feature_vector(country, province, yearly_df, trends)
        docs.append(
            {
                "text": text,
                "pathway": "envsim",
                "source": f"slice:{country}:{province}:{variety}",
                "tags": [country, province, variety.lower()],
                "slice_key": (country, province, variety),
                "feature_vector": feat.tolist(),
                "evidence_n": n_samples,
            }
        )
    logger.info("Built %s slice envsim (calibration) documents", len(docs))
    return docs


def province_env_vector(country: str, province: str, hist_df: pd.DataFrame) -> np.ndarray | None:
    """Province-mean environmental vector for literature study sites (no variety)."""
    from wineclimate.data.world.aggregate_yearly import (
        growing_season_mean_huss_kgkg,
        growing_season_mean_rsds_wm2,
        growing_season_mean_temp,
        growing_season_total_prec_mm,
    )

    c = str(country).strip()
    p = str(province or "").strip()
    sub = hist_df[hist_df["Country"].astype(str).str.strip() == c]
    if p:
        sub = sub[sub["Province"].astype(str).str.strip() == p]
    if sub.empty or "Year" not in sub.columns:
        return None
    sub = sub.copy()
    sub["Year"] = pd.to_numeric(sub["Year"], errors="coerce")
    sub = sub.dropna(subset=["Year"])
    yearly_rows: list[dict[str, float]] = []
    for yr, grp in sub.groupby("Year", sort=True):
        y = int(yr)
        temps = grp.apply(lambda r: growing_season_mean_temp(r, c), axis=1)
        precs = grp.apply(lambda r: growing_season_total_prec_mm(r, c, y), axis=1)
        rsds = grp.apply(lambda r: growing_season_mean_rsds_wm2(r, c), axis=1)
        huss = grp.apply(lambda r: growing_season_mean_huss_kgkg(r, c), axis=1)
        yearly_rows.append(
            {
                "year": y,
                "rating_mean": float("nan"),
                "gs_mean_temp_c": float(temps.mean()),
                "gs_total_prec_mm": float(precs.mean()),
                "gs_mean_rsds_wm2": float(rsds.mean()),
                "gs_mean_huss_kgkg": float(huss.mean()),
            }
        )
    if not yearly_rows:
        return None
    yearly_df = pd.DataFrame(yearly_rows)
    steady = {k: "steady" for k in ("rating", "gs_temp", "gs_prec")}
    return slice_feature_vector(c, p, yearly_df, steady, elevation_m=province_elevation_m(c, p))
