"""Validate-pair catalog and province summary tables."""
from __future__ import annotations

import pandas as pd

from utils.winemag_variety_labels import variety_display_label
from wineclimate.winemag.constants import MIN_SAMPLES_PER_SLICE


def catalog_from_prepared(prep: pd.DataFrame, min_samples: int = MIN_SAMPLES_PER_SLICE) -> pd.DataFrame:
    cat = (
        prep.groupby(["_country", "_reg", "_var"], sort=False)
        .agg(
            n_samples=("_var", "size"),
            yr_min=("_yr", "min"),
            yr_max=("_yr", "max"),
            region_display=("_reg_display", "first"),
        )
        .reset_index()
        .rename(columns={"_country": "country", "_reg": "region", "_var": "variety"})
    )
    cat = cat[cat["n_samples"] >= min_samples].copy()
    if cat.empty:
        return cat
    for col in ("yr_min", "yr_max"):
        cat[col] = pd.to_numeric(cat[col], errors="coerce")
        cat[col] = cat[col].apply(lambda x: int(x) if pd.notna(x) else None)
    return cat.sort_values(
        ["country", "region", "n_samples", "variety"],
        ascending=[True, True, False, True],
    ).reset_index(drop=True)


def format_province_varieties(grp: pd.DataFrame) -> str:
    parts: list[str] = []
    for _, row in grp.sort_values("n_samples", ascending=False).iterrows():
        v = variety_display_label(str(row["variety"]).strip())
        n = int(row["n_samples"])
        parts.append(f"{v} ({n:,})")
    return ", ".join(parts)


def whole_world_province_varieties_table(cat: pd.DataFrame, prep: pd.DataFrame) -> pd.DataFrame:
    if cat.empty:
        return pd.DataFrame(
            columns=[
                "country",
                "province",
                "region_key",
                "lat",
                "lon",
                "validate_pairs",
                "samples_in_pairs",
                "varieties",
            ]
        )
    prov_meta = (
        prep.groupby(["_country", "_reg"], sort=False)
        .agg(province=("province", "first"))
        .reset_index()
        .rename(columns={"_country": "country", "_reg": "region_key"})
    )
    keys = cat[["country", "region"]].drop_duplicates().rename(columns={"region": "region_key"})
    base = keys.merge(prov_meta, on=["country", "region_key"], how="left")
    pair_stats = (
        cat.groupby(["country", "region"], sort=False)
        .agg(validate_pairs=("variety", "size"), samples_in_pairs=("n_samples", "sum"))
        .reset_index()
        .rename(columns={"region": "region_key"})
    )
    base = base.merge(pair_stats, on=["country", "region_key"], how="left")
    from utils.winemag_geo_centroids import province_centroid

    varieties_col: list[str] = []
    lats: list[float | None] = []
    lons: list[float | None] = []
    for _, row in base.iterrows():
        grp = cat[(cat["country"] == row["country"]) & (cat["region"] == row["region_key"])]
        varieties_col.append(format_province_varieties(grp))
        coord = province_centroid(str(row["country"]), str(row["province"]))
        lats.append(coord[0] if coord else None)
        lons.append(coord[1] if coord else None)
    out = base.assign(varieties=varieties_col, lat=lats, lon=lons)
    return out.sort_values(["country", "province"], ascending=[True, True]).reset_index(drop=True)[
        ["country", "province", "region_key", "lat", "lon", "validate_pairs", "samples_in_pairs", "varieties"]
    ]


def build_validate_provinces_table(prep: pd.DataFrame, cat: pd.DataFrame) -> pd.DataFrame:
    return whole_world_province_varieties_table(cat, prep)
