"""
Winery location table: normalize raw CSV columns, classify coordinate sources, helpers for plotting.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import List, Optional, Tuple

import pandas as pd

from config import LLM_GEO_SUBREGION_HINTS

PROJECT_ROOT = Path(__file__).resolve().parent.parent
GEO_CACHE_DIR = PROJECT_ROOT / "datasets" / "geo_cache"

# Raw climate CSV: wineries sharing the same (lat,lon) representative point vs unique.
SOURCE_DISTINCT = "distinct_cell"
SOURCE_SHARED_COORDINATE = "shared_coordinate"
_LEGACY_SHARED = "grid_cell"  # old cache files only


def is_shared_coordinate_source(val: object) -> bool:
    """True if this row's raw representative point is shared with other wineries in the region."""
    v = str(val or "").strip()
    return v in (SOURCE_SHARED_COORDINATE, _LEGACY_SHARED)


def macro_region_slug(macro_region: str) -> str:
    return macro_region.lower().replace(" ", "_").replace("-", "_")


def geo_cache_path(macro_region: str) -> Path:
    return GEO_CACHE_DIR / f"{macro_region_slug(macro_region)}_winery_coords.csv"


def normalize_winery_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Align column names across regions (Rioja uses winery/wine; others Winery/Name)."""
    out = df.copy()
    colmap = {}
    lower = {c.lower(): c for c in out.columns}
    if "Winery" not in out.columns and "winery" in lower:
        colmap[lower["winery"]] = "Winery"
    if "country" in lower and "Country" not in out.columns:
        colmap[lower["country"]] = "country"
    if "Country" in out.columns and "country" not in out.columns:
        out = out.rename(columns={"Country": "country"})
    if colmap:
        out = out.rename(columns=colmap)
    if "region" not in out.columns and "Region" in out.columns:
        out = out.rename(columns={"Region": "region"})
    return out


def sample_wine_name_hints(g: pd.DataFrame, max_names: int = 6, max_chars: int = 480) -> str:
    """
    Collect a few unique cuvée / wine listing titles per winery for LLM context.
    Uses `Name` (most regions) or `wine` (e.g. Rioja) when present.
    """
    col = None
    if "Name" in g.columns:
        col = "Name"
    elif "wine" in g.columns:
        col = "wine"
    if col is None:
        return ""
    s = g[col].dropna().astype(str).str.strip()
    s = s[s != ""]
    seen: set[str] = set()
    parts: List[str] = []
    for x in s:
        if x in seen:
            continue
        seen.add(x)
        parts.append(x)
        if len(parts) >= max_names:
            break
    if not parts:
        return ""
    out = " | ".join(parts)
    if len(out) > max_chars:
        out = out[: max_chars - 3].rstrip() + "..."
    return out


def _rep_lat_lon(g: pd.DataFrame) -> Tuple[float, float]:
    lat = pd.to_numeric(g["Latitude"], errors="coerce")
    lon = pd.to_numeric(g["Longitude"], errors="coerce")
    mlat = lat.dropna().median()
    mlon = lon.dropna().median()
    return float(mlat), float(mlon)


def build_winery_geo_table_for_region(
    macro_region: str,
    data_dir: Path,
    ssp: str = "ssp245",
) -> pd.DataFrame:
    """
    One row per Winery with representative lat/lon and source classification.

    source:
      - distinct_cell: this winery's (lat,lon) pair is unique among wineries in the region
      - shared_coordinate: same representative (lat,lon) as at least one other winery (climate grid / duplicate).
        Legacy CSVs may still use the old label "grid_cell"; is_shared_coordinate_source() accepts both.
    """
    csv_path = data_dir / f"wine_data_{ssp}_with_variety.csv"
    if not csv_path.exists():
        csv_path = PROJECT_ROOT / data_dir / f"wine_data_{ssp}_with_variety.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"No data file for {macro_region}: {csv_path}")

    df = normalize_winery_columns(pd.read_csv(csv_path))
    if "Winery" not in df.columns:
        raise ValueError(f"{csv_path}: missing Winery/winery column")
    if "Latitude" not in df.columns or "Longitude" not in df.columns:
        raise ValueError(f"{csv_path}: missing Latitude/Longitude")

    df = df[df["Winery"].notna() & (df["Winery"].astype(str).str.strip() != "")]
    rows: List[dict] = []
    for winery, g in df.groupby("Winery", dropna=False):
        n_rows = len(g)
        lat, lon = _rep_lat_lon(g)
        if math.isnan(lat) or math.isnan(lon):
            continue
        sub = g["region"].dropna().astype(str).mode()
        sub_region = (sub.iloc[0] if len(sub) else "").strip()
        macro_st = str(macro_region).strip()
        hint = LLM_GEO_SUBREGION_HINTS.get(macro_region)
        if hint and (not sub_region or sub_region.lower() == macro_st.lower()):
            sub_region = hint
        ctry = g["country"].dropna().astype(str).mode() if "country" in g.columns else pd.Series(dtype=str)
        country = ctry.iloc[0] if len(ctry) else ""
        rows.append(
            {
                "macro_region": macro_region,
                "Winery": str(winery).strip(),
                "sub_region": sub_region,
                "country": country,
                "n_rows": n_rows,
                "lat": lat,
                "lon": lon,
                "wine_name_hints": sample_wine_name_hints(g),
            }
        )

    t = pd.DataFrame(rows)
    if t.empty:
        return t

    t["lat"] = t["lat"].round(6)
    t["lon"] = t["lon"].round(6)
    pair_counts = t.groupby(["lat", "lon"], observed=True).size()
    t["source"] = [
        SOURCE_DISTINCT
        if int(pair_counts.loc[(la, lo)]) == 1
        else SOURCE_SHARED_COORDINATE
        for la, lo in zip(t["lat"], t["lon"])
    ]
    return t.sort_values(["source", "Winery"]).reset_index(drop=True)


def load_combined_geo_tables(cache_dir: Optional[Path] = None) -> pd.DataFrame:
    """Load and concatenate all per-region geo cache CSVs."""
    cache_dir = cache_dir or GEO_CACHE_DIR
    if not cache_dir.is_dir():
        return pd.DataFrame()

    parts = []
    for p in sorted(cache_dir.glob("*_winery_coords.csv")):
        if p.name == "all_regions_winery_coords.csv":
            continue
        parts.append(pd.read_csv(p))
    if not parts:
        return pd.DataFrame()
    return pd.concat(parts, ignore_index=True)


def deterministic_jitter(lat: float, lon: float, key: str, eps: float = 0.04) -> Tuple[float, float]:
    """Stable micro-offset for overlapping markers (degrees, ~few km)."""
    h = hashlib.sha256(key.encode("utf-8")).digest()
    u = int.from_bytes(h[:4], "big") / 2**32 - 0.5
    v = int.from_bytes(h[4:8], "big") / 2**32 - 0.5
    return lat + eps * u, lon + eps * v


def marker_size(
    n_rows: int,
    *,
    min_s: float = 26.0,
    max_s: float = 380.0,
    calibrate_at_n: int = 6000,
) -> float:
    """
    Matplotlib scatter area `s` from sample count `n_rows`.

    Maps sqrt(log1p(n)) linearly from n=1 -> min_s to n≈calibrate_at_n -> max_s so wineries
    with more observations read clearly larger on the map.
    """
    n = max(1, int(n_rows))
    t = math.sqrt(math.log1p(n))
    t_lo = math.sqrt(math.log1p(1))
    cap = max(calibrate_at_n, 2)
    t_hi = math.sqrt(math.log1p(cap))
    span = max(t_hi - t_lo, 1e-9)
    u = (t - t_lo) / span
    u = max(0.0, min(1.0, u))
    return float(min_s + u * (max_s - min_s))
