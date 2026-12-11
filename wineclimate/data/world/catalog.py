"""Validate-pair catalog (Country x Province x Variety, N>=100)."""
from __future__ import annotations

from functools import lru_cache
from typing import Literal

import pandas as pd

from wineclimate.winemag.constants import EXCLUDED_WINEMAG_COUNTRIES, MIN_SAMPLES_PER_SLICE
from wineclimate.winemag.constants import HOLDOUT_YEARS
from wineclimate.winemag.filters import is_excluded_variety
from wineclimate.winemag.prepare import prepare_winemag_frame
from wineclimate.data.world.loaders import load_historical_climate

SliceCatalogScope = Literal["statistical", "experiment"]


def slice_key(country: str, province: str, variety: str) -> tuple[str, str, str]:
    return (
        str(country or "").strip(),
        str(province or "").strip(),
        str(variety or "").strip(),
    )


# Manual Wine Enthusiast search: no 2017–2020 reviews for this validate slice (skip re-scrape).
KNOWN_NO_HOLDOUT_SLICES: frozenset[tuple[str, str, str]] = frozenset(
    {
        ("France", "Loire Valley", "Cabernet Sauvignon"),
        ("New Zealand", "Marlborough", "Cabernet Sauvignon"),
        ("Chile", "Casablanca Valley", "Cabernet Sauvignon"),
    }
)


def is_known_no_holdout_slice(country: str, province: str, variety: str) -> bool:
    return slice_key(country, province, variety) in KNOWN_NO_HOLDOUT_SLICES


def exclude_known_no_holdout_slices(cat: pd.DataFrame) -> pd.DataFrame:
    """Drop slices documented as having no findable holdout on Wine Enthusiast."""
    if cat.empty:
        return cat
    keys = cat.apply(
        lambda r: slice_key(r["country"], r["province"], r["variety"]),
        axis=1,
    )
    return cat.loc[~keys.isin(KNOWN_NO_HOLDOUT_SLICES)].reset_index(drop=True)


def _hist_to_prep(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["country"] = out["Country"].fillna("").astype(str).str.strip()
    out["province"] = out["Province"].fillna("").astype(str).str.strip()
    out["region_1"] = out.get("Region", out["province"]).fillna("").astype(str).str.strip()
    out["variety"] = out["Variety"].fillna("").astype(str).str.strip()
    if "Name" in out.columns:
        yr = out["Year"].fillna("").astype(str) if "Year" in out.columns else ""
        out["title"] = out["Name"].fillna("").astype(str) + " " + yr
    else:
        out["title"] = out.get("Year", "").astype(str)
    if "Rating" in out.columns:
        out["points"] = pd.to_numeric(out["Rating"], errors="coerce")
    return out


def build_validate_catalog(
    *,
    ssp: str = "ssp126",
    min_samples: int = MIN_SAMPLES_PER_SLICE,
) -> pd.DataFrame:
    raw = load_historical_climate(ssp)
    prep = prepare_winemag_frame(_hist_to_prep(raw))
    g = (
        prep.groupby(["_country", "province", "_var"], sort=False)
        .agg(
            n_samples=("_var", "size"),
            region_display=("_reg_display", "first"),
            region_key=("_reg", "first"),
            yr_min=("_yr", "min"),
            yr_max=("_yr", "max"),
        )
        .reset_index()
    )
    g = g[g["n_samples"] >= min_samples].copy()
    g = g.rename(columns={"_country": "country", "_var": "variety"})
    g = g[~g["variety"].map(is_excluded_variety)].copy()
    return g.sort_values(["country", "province", "variety"]).reset_index(drop=True)


@lru_cache(maxsize=4)
def load_statistical_validate_catalog(*, ssp: str = "ssp126") -> pd.DataFrame:
    """All country×province×variety with N≥100 (audit / diagnostics only)."""
    return build_validate_catalog(ssp=ssp)


@lru_cache(maxsize=4)
def load_slice_catalog(
    scope: SliceCatalogScope = "experiment",
    *,
    ssp: str = "ssp126",
) -> pd.DataFrame:
    """
    Unified slice list by scope.

    - ``statistical``: N≥100 on prepared historical CSV only.
    - ``experiment``: statistical + ``filter_catalog_for_experiment`` (data-quality gate).

    Dashboard, batch, predict gate, and holdout ingest use ``experiment``.
    """
    base = build_validate_catalog(ssp=ssp)
    if scope == "statistical":
        return base
    if scope == "experiment":
        from wineclimate.experiment.slice_eligibility import filter_catalog_for_experiment

        return filter_catalog_for_experiment(base, ssp=ssp)
    raise ValueError(f"Unknown slice catalog scope: {scope!r}")


@lru_cache(maxsize=4)
def load_validate_catalog(*, ssp: str = "ssp126") -> pd.DataFrame:
    """
    Default validate catalog for experiments, dashboard, and holdout ingest.

    Same as ``load_slice_catalog("experiment")`` — not the raw N≥100 statistical list.
    """
    return load_slice_catalog("experiment", ssp=ssp)


def attach_holdout_row_counts(
    catalog: pd.DataFrame,
    *,
    ssp: str = "ssp126",
    years: tuple[int, ...] = HOLDOUT_YEARS,
) -> pd.DataFrame:
    """Add ``holdout_n``: row count per slice in ``years`` on the historical climate CSV."""
    if catalog.empty:
        out = catalog.copy()
        out["holdout_n"] = pd.Series(dtype=int)
        return out

    hist = load_historical_climate(ssp)
    y = pd.to_numeric(hist["Year"], errors="coerce")
    hold = hist[y.isin(list(years))].copy()
    if hold.empty:
        out = catalog.copy()
        out["holdout_n"] = 0
        return out

    g = (
        hold.groupby(
            [
                hold["Country"].astype(str).str.strip(),
                hold["Province"].astype(str).str.strip(),
                hold["Variety"].astype(str).str.strip(),
            ],
            sort=False,
        )
        .size()
        .reset_index(name="holdout_n")
    )
    g.columns = ["country", "province", "variety", "holdout_n"]
    out = catalog.merge(g, on=["country", "province", "variety"], how="left")
    out["holdout_n"] = out["holdout_n"].fillna(0).astype(int)
    return out


def filter_catalog_slices(
    catalog: pd.DataFrame,
    *,
    countries: tuple[str, ...] | None = None,
    provinces: tuple[str, ...] | None = None,
    varieties: tuple[str, ...] | None = None,
) -> pd.DataFrame:
    """Restrict a catalog frame to exact country / province / variety strings."""
    cat = catalog.copy()
    if countries:
        allow = {c.strip() for c in countries if str(c).strip()}
        cat = cat[cat["country"].astype(str).str.strip().isin(allow)].copy()
    if provinces:
        allow_p = {p.strip() for p in provinces if str(p).strip()}
        cat = cat[cat["province"].astype(str).str.strip().isin(allow_p)].copy()
    if varieties:
        allow_v = {v.strip() for v in varieties if str(v).strip()}
        cat = cat[cat["variety"].astype(str).str.strip().isin(allow_v)].copy()
    return cat.reset_index(drop=True)


def load_holdout_scrape_targets(
    *,
    ssp: str = "ssp126",
    only_missing_holdout: bool = True,
    years: tuple[int, ...] = HOLDOUT_YEARS,
    countries: tuple[str, ...] | None = None,
    provinces: tuple[str, ...] | None = None,
    varieties: tuple[str, ...] | None = None,
) -> pd.DataFrame:
    """
    Targets for Playwright holdout fetch.

    Base = experiment catalog (same as dashboard / batch). When
    ``only_missing_holdout=True`` (default), keep slices with **zero** rows in
    ``years`` on the historical CSV — operational filter so re-scrape skips slices
    that already have 2017–2020 reviews (e.g. US Pinot Noir).

    ``countries`` / ``provinces`` / ``varieties`` narrow the result (same semantics
    as ``load_validate_pair_targets``).
    """
    cat = attach_holdout_row_counts(load_validate_catalog(ssp=ssp), ssp=ssp, years=years)
    if only_missing_holdout:
        cat = cat[cat["holdout_n"] <= 0].copy()
    cat = exclude_known_no_holdout_slices(cat)
    cat = filter_catalog_slices(
        cat,
        countries=countries,
        provinces=provinces,
        varieties=varieties,
    )
    return cat.reset_index(drop=True)


def is_validate_slice(country: str, province: str, variety: str, catalog: pd.DataFrame | None = None) -> bool:
    c, p, v = slice_key(country, province, variety)
    if c in EXCLUDED_WINEMAG_COUNTRIES:
        return False
    cat = catalog if catalog is not None else load_validate_catalog()
    if cat.empty:
        return False
    mask = (
        (cat["country"].astype(str).str.strip() == c)
        & (cat["province"].astype(str).str.strip() == p)
        & (cat["variety"].astype(str).str.strip() == v)
    )
    return bool(mask.any())


def province_keys_from_catalog(catalog: pd.DataFrame | None = None) -> pd.DataFrame:
    cat = catalog if catalog is not None else load_validate_catalog()
    return cat[["country", "province"]].drop_duplicates().reset_index(drop=True)
