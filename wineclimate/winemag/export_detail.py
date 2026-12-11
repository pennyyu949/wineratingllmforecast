"""Row-level CSV export for dashboard-style WineMag prep (with province centroids)."""
from __future__ import annotations

import pandas as pd

from utils.winemag_geo_centroids import province_centroid
from wineclimate.winemag.catalog import catalog_from_prepared
from wineclimate.winemag.constants import MIN_SAMPLES_PER_SLICE


def _centroid_lookup_for_pairs(pairs: pd.DataFrame) -> dict[tuple[str, str], tuple[float | None, float | None]]:
    out: dict[tuple[str, str], tuple[float | None, float | None]] = {}
    for c, p in zip(
        pairs["_country"].astype(str).str.strip(),
        pairs["province"].fillna("").astype(str).str.strip(),
    ):
        key = (c, p)
        if key in out:
            continue
        hit = province_centroid(c, p)
        out[key] = (float(hit[0]), float(hit[1])) if hit else (None, None)
    return out


def build_row_level_export(
    prep: pd.DataFrame,
    *,
    validate_pairs_only: bool = False,
    min_samples: int = MIN_SAMPLES_PER_SLICE,
) -> pd.DataFrame:
    """
    Build a flat table from ``prepare_winemag_frame`` output.

    Country / Variety use dashboard keys; ``Region`` is the display label (``_reg_display``,
    no ``Country —`` prefix). Latitude / Longitude are province centroids (same source as the world map).
    """
    if prep.empty:
        return pd.DataFrame(
            columns=[
                "Country",
                "Province",
                "Region",
                "Latitude",
                "Longitude",
                "Variety",
                "Year",
                "Price",
                "Rating",
                "Name",
            ]
        )

    work = prep
    if validate_pairs_only:
        cat = catalog_from_prepared(work, min_samples=min_samples)
        if cat.empty:
            return pd.DataFrame(
                columns=[
                    "Country",
                    "Province",
                    "Region",
                    "Latitude",
                    "Longitude",
                    "Variety",
                    "Year",
                    "Price",
                    "Rating",
                    "Name",
                ]
            )
        keys = cat[["country", "region", "variety"]].rename(
            columns={"country": "_country", "region": "_reg", "variety": "_var"}
        )
        work = work.merge(keys, on=["_country", "_reg", "_var"], how="inner")

    lut = _centroid_lookup_for_pairs(work)
    ck = work["_country"].astype(str).str.strip()
    pk = work["province"].fillna("").astype(str).str.strip()
    latlons = [lut.get((c, p), (None, None)) for c, p in zip(ck, pk)]
    lats = [a for a, _ in latlons]
    lons = [b for _, b in latlons]

    idx = work.index
    rating = (
        pd.to_numeric(work["points"], errors="coerce")
        if "points" in work.columns
        else pd.Series(pd.NA, index=idx, dtype="Float64")
    )
    price = (
        pd.to_numeric(work["price"], errors="coerce")
        if "price" in work.columns
        else pd.Series(pd.NA, index=idx, dtype="Float64")
    )
    name = work["title"].fillna("").astype(str) if "title" in work.columns else pd.Series("", index=idx)

    year = pd.to_numeric(work["_yr"], errors="coerce")
    try:
        year_out = year.round().astype("Int64")
    except (TypeError, ValueError):
        year_out = year

    out = pd.DataFrame(
        {
            "Country": ck,
            "Province": pk,
            "Region": work["_reg_display"].astype(str)
            if "_reg_display" in work.columns
            else work["_reg"].astype(str),
            "Latitude": lats,
            "Longitude": lons,
            "Variety": work["_var"].astype(str),
            "Year": year_out,
            "Price": price,
            "Rating": rating,
            "Name": name,
        }
    )

    if "designation" in work.columns:
        out["Designation"] = work["designation"].fillna("").astype(str)
    if "winery" in work.columns:
        out["Winery"] = work["winery"].fillna("").astype(str)

    cols = ["Country", "Province", "Region", "Latitude", "Longitude", "Variety", "Year", "Price", "Rating", "Name"]
    extras = [c for c in ("Designation", "Winery") if c in out.columns]
    return out[cols + extras].reset_index(drop=True)
