"""Holdout slice catalog and blind historical mode (validation.md protocol)."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pandas as pd

import wineclimate.agents.structurer_core as structurer_core
import wineclimate.data.world.catalog as catalog_module
from wineclimate.data.world.loaders import load_historical_climate
from wineclimate.paths import project_root
from wineclimate.winemag.rating_aggregate import yearly_slice_rating_mean

HOLDOUT_EVAL_YEARS = (2017, 2018, 2019, 2020)

DEFAULT_HOLDOUT_ACTUAL_CSV = (
    project_root()
    / "datasets"
    / "world"
    / "winemag_dashboard_filtered_rows_with_climate_ssp126_with_holdout.csv"
)
DEFAULT_SLICE_CSV = (
    project_root() / "outputs" / "figures" / "nature_rating_change_worldmap_data.csv"
)


def install_blind_historical_mode() -> None:
    """Structurer/catalog reads historical CSV with 2017–2020 ratings excluded."""
    os.environ["WINEMAG_USE_HOLDOUT_HISTORICAL"] = "0"
    cache: dict[str, pd.DataFrame] = {}

    def load_blind_historical(ssp: str = "ssp126", *, prefer_holdout: bool | None = None) -> pd.DataFrame:
        key = str(ssp).strip().lower()
        if key not in cache:
            frame = load_historical_climate(key, prefer_holdout=False)
            years = pd.to_numeric(frame["Year"], errors="coerce")
            cache[key] = frame.loc[~years.isin(HOLDOUT_EVAL_YEARS)].reset_index(drop=True)
        return cache[key].copy()

    catalog_module.load_historical_climate = load_blind_historical
    structurer_core.load_historical_climate = load_blind_historical
    for func_name in ("load_statistical_validate_catalog", "load_slice_catalog", "load_validate_catalog"):
        func = getattr(catalog_module, func_name, None)
        if hasattr(func, "cache_clear"):
            func.cache_clear()


def _load_experiment_slices(path: Path) -> pd.DataFrame:
    data = pd.read_csv(path, usecols=["country", "province", "variety"])
    return data.drop_duplicates().sort_values(["country", "province", "variety"]).reset_index(drop=True)


def _load_actual_holdout(path: Path, slices: pd.DataFrame) -> pd.DataFrame:
    usecols = ["Country", "Province", "Variety", "Year", "Rating"]
    raw = pd.read_csv(path, usecols=usecols, low_memory=False)
    for col in ("Country", "Province", "Variety"):
        raw[col] = raw[col].fillna("").astype(str).str.strip()
    raw["Year"] = pd.to_numeric(raw["Year"], errors="coerce")
    raw["Rating"] = pd.to_numeric(raw["Rating"], errors="coerce")
    raw = raw.loc[raw["Year"].isin(HOLDOUT_EVAL_YEARS) & raw["Rating"].notna()].copy()

    keys = slices.rename(columns={"country": "Country", "province": "Province", "variety": "Variety"})
    raw = raw.merge(keys, on=["Country", "Province", "Variety"], how="inner")

    rows: list[dict[str, Any]] = []
    for (country, province, variety, year), grp in raw.groupby(
        ["Country", "Province", "Variety", "Year"], sort=True
    ):
        rows.append(
            {
                "country": country,
                "province": province,
                "variety": variety,
                "year": int(year),
                "n_reviews": int(len(grp)),
                "actual_mean": float(yearly_slice_rating_mean(grp["Rating"])),
            }
        )
    return pd.DataFrame(rows)


def collect_holdout_slices(
    slice_csv: Path | None = None,
    actual_csv: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Experiment slices intersected with 2017–2020 holdout review rows."""
    slice_path = slice_csv or DEFAULT_SLICE_CSV
    actual_path = actual_csv or DEFAULT_HOLDOUT_ACTUAL_CSV
    slices = _load_experiment_slices(slice_path)
    actual = _load_actual_holdout(actual_path, slices)
    covered = (
        actual[["country", "province", "variety"]]
        .drop_duplicates()
        .sort_values(["country", "province", "variety"])
        .reset_index(drop=True)
    )
    return covered, actual


def observed_ratings_for_slice(
    actual: pd.DataFrame,
    country: str,
    province: str,
    variety: str,
    *,
    years: tuple[int, ...] = HOLDOUT_EVAL_YEARS,
) -> dict[int, float]:
    sub = actual.loc[
        (actual["country"] == country)
        & (actual["province"] == province)
        & (actual["variety"] == variety)
        & (actual["year"].isin(years))
    ]
    return {int(r["year"]): float(r["actual_mean"]) for _, r in sub.iterrows()}


def holdout_coverage_summary(covered: pd.DataFrame, actual: pd.DataFrame) -> dict[str, int]:
    return {
        "n_slices": int(len(covered)),
        "n_slice_years": int(len(actual)),
        "n_reviews": int(actual["n_reviews"].sum()) if not actual.empty else 0,
        "n_comparisons": int(len(actual) * 3),
    }


def load_eval_year_climate(
    country: str,
    province: str,
    variety: str,
    *,
    years: tuple[int, ...] = HOLDOUT_EVAL_YEARS,
    ssp: str = "ssp126",
) -> dict[int, tuple[float, float]]:
    """Observed GS temp/prec for eval vintages (ratings excluded; climate from holdout CSV)."""
    from wineclimate.data.world.aggregate_yearly import aggregate_yearly_for_slice

    frame = load_historical_climate(ssp, prefer_holdout=True)
    ydf = aggregate_yearly_for_slice(frame, country, province, variety)
    if ydf.empty:
        return {}
    out: dict[int, tuple[float, float]] = {}
    for _, row in ydf.iterrows():
        yr = int(row["year"])
        if yr not in years:
            continue
        temp = row.get("gs_mean_temp_c")
        prec = row.get("gs_total_prec_mm")
        if temp is None or prec is None or pd.isna(temp) or pd.isna(prec):
            continue
        out[yr] = (float(temp), float(prec))
    return out
