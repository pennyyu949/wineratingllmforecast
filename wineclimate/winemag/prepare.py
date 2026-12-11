"""WineMag frame preparation (filters, region keys, variety merge)."""
from __future__ import annotations

import pandas as pd

from utils.winemag_text_clusters import apply_canonical_maps, build_region1_canonical_map, build_variety_canonical_map
from wineclimate.winemag.constants import (
    DEFAULT_VARIETY_MERGE_THRESHOLD,
    EXCLUDED_WINEMAG_COUNTRIES,
    REGION_MERGE_HIGH,
    REGION_MERGE_LOW,
)
from wineclimate.winemag.filters import drop_other_province_and_non_red
from wineclimate.winemag.regions import province_level_region_display, province_level_region_key, year_from_title


def prepare_raw_frame(df: pd.DataFrame) -> pd.DataFrame:
    need = {"country", "province", "region_1", "variety", "title"}
    missing = need - set(df.columns)
    if missing:
        raise ValueError(f"CSV missing columns: {sorted(missing)}")
    out = drop_other_province_and_non_red(df)
    country = out["country"].fillna("").astype(str).str.strip()
    out = out.loc[~country.isin(EXCLUDED_WINEMAG_COUNTRIES)].copy()
    out["_country"] = out["country"].fillna("").astype(str).str.strip()
    out["_reg"] = [
        province_level_region_key(c, p, r1) for c, p, r1 in zip(out["country"], out["province"], out["region_1"])
    ]
    out["_reg_display"] = [
        province_level_region_display(p, r1) for p, r1 in zip(out["province"], out["region_1"])
    ]
    out["_yr"] = pd.to_numeric(out["title"].map(year_from_title), errors="coerce")
    out["_var"] = out["variety"].fillna("").astype(str).str.strip()
    return out.loc[out["_var"].ne("") & out["_var"].str.lower().ne("nan")].copy()


def prepare_winemag_frame(
    df: pd.DataFrame,
    *,
    variety_threshold: float = DEFAULT_VARIETY_MERGE_THRESHOLD,
) -> pd.DataFrame:
    rmap = build_region1_canonical_map(df, low=REGION_MERGE_LOW, high=REGION_MERGE_HIGH)
    vthr = float(variety_threshold)
    vmap = build_variety_canonical_map(df, threshold=vthr) if vthr > 0 else {}
    return prepare_raw_frame(apply_canonical_maps(df, region1_map=rmap or None, variety_map=vmap or None))
