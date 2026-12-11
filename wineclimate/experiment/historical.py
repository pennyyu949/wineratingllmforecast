"""Historical climate–quality evidence: coverage, composition, nonlinear response.

This module reconstructs the missing evidence chain before future SSP
projections: vintage coverage, composition-adjusted rating indices, a
two-way panel climate response (region×variety FE plus vintage-year FE),
variety-specific thermal-range heterogeneity, and out-of-time baselines.

The analysis unit is the region×variety combination × vintage year.
Quality ratings are treated as a *response* to climate, not as a climate
indicator. Jones windows are a heterogeneity analysis, not the main model.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from wineclimate.data.world.aggregate_yearly import growing_season_mean_temp
from wineclimate.data.world.climate_units import (
    growing_season_max_month_temp_c,
    growing_season_mean_huss_kgkg,
    growing_season_mean_rsds_wm2,
    growing_season_min_month_prec_mm,
    growing_season_n_months_ge_temp,
    growing_season_total_prec_mm,
)
from wineclimate.winemag.constants import HOLDOUT_YEARS, VAL_2425_YEARS
from wineclimate.winemag.rating_aggregate import yearly_slice_rating_mean

# Jones (2005, Climatic Change) GST classes collapsed to three groups for tests
# of opposite-signed responses in already-warm vs still-cool *regions*.
# Variety-specific analysis uses Jones (2012) cultivar windows instead.
COOL_GST_MAX_C = 16.0
WARM_GST_MIN_C = 19.0
CLIMATE_CLASSES = ("cool", "moderate", "warm")
VARIETY_MATURITY_CLASSES = ("cool", "intermediate", "warm", "hot")
SUITABILITY_BANDS = ("below", "in_band", "above")
DEFAULT_PREMIUM_ENVELOPE_C = (13.0, 21.0)

# Cultivars absent from the Jones (2012) JSON, plus blend envelopes.
# Bands follow grape_variety_info.py and Jones-style GST maturity classes.
_EXTRA_VARIETY_WINDOWS: dict[str, tuple[float, float, str]] = {
    "syrah": (18.0, 24.0, "hot"),
    "shiraz": (18.0, 24.0, "hot"),
    "zinfandel": (17.0, 22.0, "hot"),
    "tempranillo": (15.0, 20.0, "intermediate"),
    "sangiovese": (16.0, 22.0, "warm"),
    "malbec": (16.0, 20.0, "warm"),
    "pinotage": (17.0, 22.0, "warm"),
    "carmenère": (17.0, 20.0, "warm"),
    "carmenere": (17.0, 20.0, "warm"),
    "gamay": (14.0, 16.0, "cool"),
    "barbera": (16.0, 19.0, "warm"),
    "grenache": (17.0, 22.0, "hot"),
    "garnacha": (17.0, 22.0, "hot"),
    "mourvèdre": (17.0, 22.0, "hot"),
    "mourvedre": (17.0, 22.0, "hot"),
    "monastrell": (17.0, 22.0, "hot"),
    "petit verdot": (17.0, 21.0, "hot"),
    "petite sirah": (17.0, 22.0, "hot"),
    "petite syrah": (17.0, 22.0, "hot"),
    "primitivo": (17.0, 22.0, "hot"),
    "aglianico": (16.0, 21.0, "warm"),
    "montepulciano": (16.0, 20.0, "warm"),
    "nero d'avola": (17.0, 22.0, "hot"),
    "corvina, rondinella, molinara": (16.0, 20.0, "warm"),
    "blaufränkisch": (15.0, 18.0, "intermediate"),
    "blaufrankisch": (15.0, 18.0, "intermediate"),
    "mencía": (15.0, 18.0, "intermediate"),
    "mencia": (15.0, 18.0, "intermediate"),
    "touriga nacional": (16.0, 20.0, "warm"),
    "portuguese red blends": (15.0, 20.0, "intermediate"),
    "portuguese red": (15.0, 20.0, "intermediate"),
    "bordeaux-style red blend": (16.2, 19.6, "warm"),
    "rhône-style red blend": (17.0, 22.0, "hot"),
    "rhone-style red blend": (17.0, 22.0, "hot"),
    "g-s-m": (17.0, 22.0, "hot"),
    "tempranillo blend": (15.0, 20.0, "intermediate"),
    "red blend": (15.0, 21.0, "warm"),
}
_VARIETY_WINDOW_ALIASES: dict[str, str] = {
    "tinta de toro": "tempranillo",
    "tempranillo blend": "tempranillo",
    "meritage": "bordeaux-style red blend",
    "portuguese red": "portuguese red blends",
}

PAIR_COLS = ("country", "province", "variety")
DEFAULT_MIN_REVIEWS_PER_PAIR_YEAR = 3
DEFAULT_MIN_BALANCED_YEARS = 8
DEFAULT_TRAIN_BEFORE_YEAR = min(HOLDOUT_YEARS)
HISTORICAL_CSV_USECOLS = (
    "Country",
    "Province",
    "Variety",
    "Year",
    "Rating",
    "Price",
    "Winery",
    *[f"temperature_month{m:02d}" for m in range(1, 13)],
    *[f"precipitation_month{m:02d}" for m in range(1, 13)],
    *[f"rsds_month{m:02d}" for m in range(1, 13)],
    *[f"humidity_month{m:02d}" for m in range(1, 13)],
)


_BLEND_TOKENS = (
    "blend",
    "meritage",
    "g-s-m",
    "gsm",
    "portuguese red",
    "corvina",
    "rondinella",
    "molinara",
)


def is_blend_variety(variety: str) -> bool:
    """True for unnamed blends; Jones windows apply to named cultivars."""
    text = str(variety or "").casefold()
    return any(token in text for token in _BLEND_TOKENS)


def pair_key(country: str, province: str, variety: str) -> str:
    return f"{str(country).strip()}|{str(province).strip()}|{str(variety).strip()}"


# Meritage stays distinct from Bordeaux-style Red Blend so the publication
# universe is 73 display pairs (78 catalog slices after regional/grape merges).
_PUBLICATION_VARIETY_KEEP = frozenset({"meritage"})
_GS_PANEL_COLS: tuple[str, ...] = (
    "gs_mean_temp_c",
    "gs_total_prec_mm",
    "gs_mean_rsds_wm2",
    "gs_mean_huss_kgkg",
    "gs_max_month_temp_c",
    "gs_min_month_prec_mm",
    "gs_n_months_ge_25c",
    "gs_n_months_ge_30c",
)


def publication_variety_label(variety: str) -> str:
    """Display grape name used as the publication pair key (73-pair universe)."""
    from utils.winemag_variety_labels import variety_display_label, variety_group_key

    v = str(variety or "").strip()
    if v.casefold() in _PUBLICATION_VARIETY_KEEP:
        return v
    return variety_display_label(variety_group_key(v))


def apply_publication_display_keys(frame: pd.DataFrame) -> pd.DataFrame:
    """Collapse catalog slices to publication region×variety keys (73 pairs)."""
    from utils.winemag_region_labels import province_display_label

    if frame.empty:
        return frame
    out = frame.copy()
    if "province" in out.columns and "country" in out.columns:
        out["province"] = [
            province_display_label(country, province)
            for country, province in zip(out["country"], out["province"])
        ]
    if "variety" in out.columns:
        out["variety"] = [publication_variety_label(v) for v in out["variety"]]
    if {"country", "province", "variety"} <= set(out.columns):
        out["pair"] = [
            pair_key(country, province, variety)
            for country, province, variety in zip(out["country"], out["province"], out["variety"])
        ]
    return out


def aggregate_publication_gs_climate(climate: pd.DataFrame) -> pd.DataFrame:
    """Mean GS climate after publication region labels (e.g. Chile Central Valley)."""
    if climate.empty or {"country", "province", "year"} - set(climate.columns):
        return climate
    labeled = apply_publication_display_keys(climate)
    value_cols = [
        col
        for col in labeled.columns
        if col not in {"country", "province", "year", "variety", "pair"}
    ]
    if not value_cols:
        return labeled.drop_duplicates(["country", "province", "year"], ignore_index=True)
    return labeled.groupby(["country", "province", "year"], as_index=False)[value_cols].mean(numeric_only=True)


def _finite_mean(values: pd.Series) -> float:
    vals = pd.to_numeric(values, errors="coerce")
    vals = vals[np.isfinite(vals)]
    return float(vals.mean()) if len(vals) else float("nan")


def climate_class_from_gst(temp_c: float | None) -> str | None:
    """Map growing-season temperature to cool / moderate / warm *regions*."""
    if temp_c is None or not np.isfinite(float(temp_c)):
        return None
    t = float(temp_c)
    if t < COOL_GST_MAX_C:
        return "cool"
    if t >= WARM_GST_MIN_C:
        return "warm"
    return "moderate"


def _class_from_climate_preference(pref: str) -> str:
    text = str(pref or "").casefold()
    if "hot" in text:
        return "hot"
    if text.startswith("cool"):
        return "cool"
    if "warm" in text:
        return "warm"
    if "intermediate" in text:
        return "intermediate"
    return "warm"


@lru_cache(maxsize=1)
def _jones_cultivar_windows() -> dict[str, tuple[float, float, str]]:
    try:
        from wineclimate.prompt_bank import load_jones_maturity_json

        data = load_jones_maturity_json()
    except FileNotFoundError:
        return {}
    out: dict[str, tuple[float, float, str]] = {}
    for cult in data.get("cultivars") or []:
        name = str(cult.get("name") or "").strip()
        t0, t1 = cult.get("t_min_premium"), cult.get("t_max_premium")
        if not name or t0 is None or t1 is None:
            continue
        cls = str(cult.get("maturity_class") or "intermediate").strip().casefold()
        if cls not in VARIETY_MATURITY_CLASSES:
            cls = _class_from_climate_preference(cls)
        out[name.casefold()] = (float(t0), float(t1), cls)
    return out


def _jones_premium_envelope() -> tuple[float, float]:
    try:
        from wineclimate.prompt_bank import load_jones_maturity_json

        env = (load_jones_maturity_json().get("global_envelopes") or {}).get("premium_wine") or {}
        t0, t1 = env.get("t_min"), env.get("t_max")
        if t0 is not None and t1 is not None:
            return float(t0), float(t1)
    except FileNotFoundError:
        pass
    return DEFAULT_PREMIUM_ENVELOPE_C


def _grape_info_window(name: str) -> tuple[float, float, str] | None:
    try:
        from utils.grape_variety_info import GRAPE_VARIETY_INFO
    except Exception:
        return None
    key = next((k for k in GRAPE_VARIETY_INFO if k.casefold() == name.casefold()), None)
    if key is None:
        return None
    info = GRAPE_VARIETY_INFO[key]
    rng = info.get("optimal_temp_range")
    if not rng or len(rng) != 2:
        return None
    return float(rng[0]), float(rng[1]), _class_from_climate_preference(str(info.get("climate_preference") or ""))


def variety_premium_window(variety: str) -> dict[str, Any]:
    """Jones (2012) premium GST window for a WineMag variety name.

    Lookup order: variety-group alias → Jones cultivar JSON → extra literature
    bands → grape_variety_info exact names → Jones global premium envelope.
    Unknown cultivars keep the 13–21 °C envelope rather than being dropped.
    """
    from utils.winemag_variety_labels import variety_group_key

    raw = str(variety or "").strip()
    group = variety_group_key(raw) if raw else raw
    key = _VARIETY_WINDOW_ALIASES.get(group.casefold(), group.casefold())
    source = "envelope"
    named = False
    window = None
    jones = _jones_cultivar_windows()
    if key in jones:
        window = jones[key]
        source = "jones_2012"
        named = True
    elif key in _EXTRA_VARIETY_WINDOWS:
        window = _EXTRA_VARIETY_WINDOWS[key]
        source = "literature_extra"
        named = True
    else:
        grape = _grape_info_window(group) or _grape_info_window(raw)
        if grape is not None:
            window = grape
            source = "grape_variety_info"
            named = True
    if window is None:
        t_min, t_max = _jones_premium_envelope()
        cls = "intermediate"
        named = False
        source = "jones_premium_envelope"
    else:
        t_min, t_max, cls = window
    t_mid = 0.5 * (float(t_min) + float(t_max))
    return {
        "variety_group": group or raw,
        "opt_t_min": float(t_min),
        "opt_t_max": float(t_max),
        "opt_t_mid": float(t_mid),
        "variety_maturity_class": cls if cls in VARIETY_MATURITY_CLASSES else "intermediate",
        "window_source": source,
        "named_window": named,
        "is_blend": is_blend_variety(raw) or is_blend_variety(group),
        "cultivar_window": bool(named) and not (is_blend_variety(raw) or is_blend_variety(group)),
    }


def suitability_band(gst_c: float | None, t_min: float, t_max: float) -> str | None:
    if gst_c is None or not np.isfinite(float(gst_c)):
        return None
    t = float(gst_c)
    if t < float(t_min):
        return "below"
    if t > float(t_max):
        return "above"
    return "in_band"


def attach_variety_climate(panel: pd.DataFrame) -> pd.DataFrame:
    """Attach Jones variety windows and GST-versus-optimum columns."""
    if panel.empty:
        return panel
    out = panel.copy()
    if "variety" not in out.columns:
        return out
    cache: dict[str, dict[str, Any]] = {}
    windows = []
    for name in out["variety"].astype(str):
        if name not in cache:
            cache[name] = variety_premium_window(name)
        windows.append(cache[name])
    win = pd.DataFrame(windows, index=out.index)
    for col in (
        "variety_group",
        "opt_t_min",
        "opt_t_max",
        "opt_t_mid",
        "variety_maturity_class",
        "window_source",
        "named_window",
        "is_blend",
        "cultivar_window",
    ):
        out[col] = win[col]
    gst = pd.to_numeric(out.get("gs_mean_temp_c"), errors="coerce")
    out["gst_vs_opt"] = gst - pd.to_numeric(out["opt_t_mid"], errors="coerce")
    out["suitability_band"] = [
        suitability_band(t, lo, hi)
        for t, lo, hi in zip(gst, out["opt_t_min"], out["opt_t_max"])
    ]
    pair_gst = pd.to_numeric(out.get("pair_temp_mean"), errors="coerce") if "pair_temp_mean" in out.columns else gst
    out["pair_suitability_band"] = [
        suitability_band(t, lo, hi)
        for t, lo, hi in zip(pair_gst, out["opt_t_min"], out["opt_t_max"])
    ]
    return out


def normalize_review_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Canonical lower-case identity columns plus numeric year/rating/price."""
    if df.empty:
        return pd.DataFrame(columns=["country", "province", "variety", "year", "rating", "price", "winery"])
    out = df.copy()
    rename = {}
    for src, dst in (
        ("Country", "country"),
        ("Province", "province"),
        ("Variety", "variety"),
        ("Year", "year"),
        ("Rating", "rating"),
        ("Price", "price"),
        ("Winery", "winery"),
    ):
        if src in out.columns and dst not in out.columns:
            rename[src] = dst
    if rename:
        out = out.rename(columns=rename)
    missing = {"country", "province", "variety", "year", "rating"} - set(out.columns)
    if missing:
        raise ValueError(f"Review frame missing columns: {sorted(missing)}")
    for col in ("country", "province", "variety"):
        out[col] = out[col].fillna("").astype(str).str.strip()
    out["year"] = pd.to_numeric(out["year"], errors="coerce")
    out["rating"] = pd.to_numeric(out["rating"], errors="coerce")
    if "price" in out.columns:
        out["price"] = pd.to_numeric(out["price"], errors="coerce")
    else:
        out["price"] = np.nan
    if "winery" in out.columns:
        out["winery"] = out["winery"].fillna("").astype(str).str.strip()
    else:
        out["winery"] = ""
    out = out.loc[out["country"].ne("") & out["province"].ne("") & out["variety"].ne("")]
    out = out.dropna(subset=["year", "rating"])
    out["year"] = out["year"].astype(int)
    out["pair"] = [pair_key(c, p, v) for c, p, v in zip(out["country"], out["province"], out["variety"])]
    return out.reset_index(drop=True)


def filter_to_pairs(df: pd.DataFrame, catalog: pd.DataFrame | None) -> pd.DataFrame:
    """Keep rows whose country/province/variety is in ``catalog`` (if given)."""
    if catalog is None or catalog.empty or df.empty:
        return df
    keys = catalog[["country", "province", "variety"]].drop_duplicates().copy()
    for col in ("country", "province", "variety"):
        keys[col] = keys[col].fillna("").astype(str).str.strip()
        if col in df.columns:
            df = df.copy()
            df[col] = df[col].fillna("").astype(str).str.strip()
    return df.merge(keys, on=["country", "province", "variety"], how="inner").reset_index(drop=True)


def herfindahl(shares: pd.Series) -> float:
    vals = pd.to_numeric(shares, errors="coerce").dropna().astype(float)
    if vals.empty:
        return float("nan")
    total = float(vals.sum())
    if total <= 0:
        return float("nan")
    p = vals / total
    return float((p * p).sum())


def yearly_coverage(reviews: pd.DataFrame) -> pd.DataFrame:
    """Vintage-year coverage: counts, composition concentration, price."""
    if reviews.empty:
        return pd.DataFrame(
            columns=[
                "year",
                "n_reviews",
                "n_pairs",
                "n_provinces",
                "n_countries",
                "n_varieties",
                "n_wineries",
                "mean_rating",
                "median_price",
                "top_country",
                "top_country_share",
                "top_variety",
                "top_variety_share",
                "top_province",
                "top_province_share",
                "herfindahl_country",
                "herfindahl_variety",
            ]
        )
    rows: list[dict[str, Any]] = []
    for year, grp in reviews.groupby("year", sort=True):
        n = int(len(grp))
        country_counts = grp["country"].value_counts()
        variety_counts = grp["variety"].value_counts()
        province_counts = grp["province"].value_counts()
        top_country = str(country_counts.index[0]) if not country_counts.empty else ""
        top_variety = str(variety_counts.index[0]) if not variety_counts.empty else ""
        top_province = str(province_counts.index[0]) if not province_counts.empty else ""
        winery = grp["winery"].replace("", np.nan).dropna()
        rows.append(
            {
                "year": int(year),
                "n_reviews": n,
                "n_pairs": int(grp["pair"].nunique()) if "pair" in grp.columns else int(
                    grp.groupby(["country", "province", "variety"]).ngroups
                ),
                "n_provinces": int(grp["province"].nunique()),
                "n_countries": int(grp["country"].nunique()),
                "n_varieties": int(grp["variety"].nunique()),
                "n_wineries": int(winery.nunique()),
                "mean_rating": float(grp["rating"].mean()),
                "median_price": float(grp["price"].median()) if grp["price"].notna().any() else float("nan"),
                "top_country": top_country,
                "top_country_share": float(country_counts.iloc[0] / n) if n else float("nan"),
                "top_variety": top_variety,
                "top_variety_share": float(variety_counts.iloc[0] / n) if n else float("nan"),
                "top_province": top_province,
                "top_province_share": float(province_counts.iloc[0] / n) if n else float("nan"),
                "herfindahl_country": herfindahl(country_counts),
                "herfindahl_variety": herfindahl(variety_counts),
            }
        )
    return pd.DataFrame(rows)


def recommend_analysis_start_year(
    coverage: pd.DataFrame,
    *,
    min_reviews: int = 200,
    min_pairs: int = 20,
    max_top_country_share: float = 0.55,
    window: int = 5,
    persist_through: int = 2010,
) -> dict[str, Any]:
    """First year whose forward window is broad enough to support a climate series.

    Does **not** default to 1980. Early vintages dominated by a few regions are
    reported as candidates but not selected until coverage is stable.
    """
    if coverage.empty:
        return {
            "start_year": None,
            "reason": "no coverage rows",
            "candidates": {},
        }
    cov = coverage.sort_values("year").copy()
    years = cov["year"].astype(int).tolist()
    by_year = cov.set_index("year")
    candidates: dict[int, dict[str, Any]] = {}
    for y in (1980, 1990, 1995, 2000, 2005):
        if y in by_year.index:
            row = by_year.loc[y]
            candidates[y] = {
                "n_reviews": int(row["n_reviews"]),
                "n_pairs": int(row["n_pairs"]),
                "top_country_share": float(row["top_country_share"]),
            }

    def year_ok(row: pd.Series) -> bool:
        return (
            float(row["n_reviews"]) >= min_reviews
            and float(row["n_pairs"]) >= min_pairs
            and float(row["top_country_share"]) <= max_top_country_share
        )

    def window_ok(start: int) -> bool:
        if start not in by_year.index or not year_ok(by_year.loc[start]):
            return False
        sub = cov.loc[cov["year"].between(start, start + window - 1)]
        if len(sub) < min(window, 3):
            return False
        if float(sub["n_reviews"].mean()) < min_reviews:
            return False
        if float(sub["n_pairs"].mean()) < min_pairs:
            return False
        if float(sub["top_country_share"].mean()) > max_top_country_share:
            return False
        if persist_through and start < persist_through:
            later = cov.loc[cov["year"].between(start, persist_through)]
            if later.empty:
                return False
            if float(later["n_reviews"].median()) < min_reviews * 0.5:
                return False
        return True

    chosen = None
    for y in years:
        if window_ok(int(y)):
            chosen = int(y)
            break
    reason = (
        f"first year with {window}-year mean n_reviews≥{min_reviews}, "
        f"n_pairs≥{min_pairs}, top-country share≤{max_top_country_share}"
        if chosen is not None
        else "no year met coverage thresholds"
    )
    return {"start_year": chosen, "reason": reason, "candidates": candidates}


def growing_season_climate_lookup(reviews: pd.DataFrame) -> pd.DataFrame:
    """One GS climate row per country × province × year (from monthly columns)."""
    need = {"country", "province", "year"}
    if reviews.empty or need - set(reviews.columns):
        return pd.DataFrame(
            columns=[
                "country",
                "province",
                "year",
                "gs_mean_temp_c",
                "gs_total_prec_mm",
                "gs_mean_rsds_wm2",
                "gs_mean_huss_kgkg",
                "gs_max_month_temp_c",
                "gs_min_month_prec_mm",
                "gs_n_months_ge_25c",
                "gs_n_months_ge_30c",
            ]
        )
    keys = reviews.drop_duplicates(["country", "province", "year"]).copy()
    rows: list[dict[str, Any]] = []
    for _, row in keys.iterrows():
        country = str(row["country"])
        year = int(row["year"])
        rows.append(
            {
                "country": country,
                "province": str(row["province"]),
                "year": year,
                "gs_mean_temp_c": growing_season_mean_temp(row, country),
                "gs_total_prec_mm": growing_season_total_prec_mm(row, country, year),
                "gs_mean_rsds_wm2": growing_season_mean_rsds_wm2(row, country),
                "gs_mean_huss_kgkg": growing_season_mean_huss_kgkg(row, country),
                "gs_max_month_temp_c": growing_season_max_month_temp_c(row, country),
                "gs_min_month_prec_mm": growing_season_min_month_prec_mm(row, country, year),
                "gs_n_months_ge_25c": growing_season_n_months_ge_temp(row, country, 25.0),
                "gs_n_months_ge_30c": growing_season_n_months_ge_temp(row, country, 30.0),
            }
        )
    return pd.DataFrame(rows)


def build_pair_year_panel(
    reviews: pd.DataFrame,
    climate: pd.DataFrame | None = None,
    *,
    min_reviews: int = DEFAULT_MIN_REVIEWS_PER_PAIR_YEAR,
) -> pd.DataFrame:
    """Region×variety×vintage panel: mean rating, climate, price."""
    if reviews.empty:
        return pd.DataFrame()
    grouped = reviews.groupby(["country", "province", "variety", "year"], sort=True)
    rows: list[dict[str, Any]] = []
    for (country, province, variety, year), grp in grouped:
        n = int(len(grp))
        if n < min_reviews:
            continue
        rating_mean = yearly_slice_rating_mean(grp["rating"])
        if rating_mean is None:
            continue
        price = pd.to_numeric(grp["price"], errors="coerce")
        rec: dict[str, Any] = {
                "country": country,
                "province": province,
                "variety": variety,
                "year": int(year),
                "pair": pair_key(country, province, variety),
                "n_reviews": n,
                "rating_mean": float(rating_mean),
                "price_median": float(price.median()) if price.notna().any() else float("nan"),
                "n_wineries": int(grp["winery"].replace("", np.nan).dropna().nunique()),
            }
        for col in _GS_PANEL_COLS:
            if col in grp.columns:
                rec[col] = _finite_mean(grp[col])
        rows.append(rec)
    panel = pd.DataFrame(rows)
    if panel.empty:
        return panel
    has_gs = "gs_mean_temp_c" in panel.columns and panel["gs_mean_temp_c"].notna().any()
    if not has_gs:
        clim = climate if climate is not None else growing_season_climate_lookup(reviews)
        if not clim.empty:
            panel = panel.merge(clim, on=["country", "province", "year"], how="left")
    return panel.reset_index(drop=True)


def add_pair_anomalies(
    panel: pd.DataFrame,
    *,
    start_year: int | None = None,
    end_year: int | None = None,
    baseline_years: Iterable[int] | None = None,
) -> pd.DataFrame:
    """Within-pair rating and climate anomalies plus climate class."""
    if panel.empty:
        return panel
    out = panel.copy()
    if start_year is not None:
        out = out.loc[out["year"] >= int(start_year)]
    if end_year is not None:
        out = out.loc[out["year"] <= int(end_year)]
    out = out.copy()
    out["log_price"] = np.log(pd.to_numeric(out.get("price_median"), errors="coerce").clip(lower=1.0))
    baseline = set(int(y) for y in baseline_years) if baseline_years is not None else None

    def _pair_stats(grp: pd.DataFrame) -> pd.Series:
        src = grp.loc[grp["year"].isin(baseline)] if baseline is not None else grp
        if src.empty:
            src = grp
        w = src["n_reviews"].astype(float)
        def wmean(col: str) -> float:
            if col not in src.columns:
                return float("nan")
            vals = pd.to_numeric(src[col], errors="coerce")
            mask = vals.notna() & np.isfinite(vals)
            if not mask.any():
                return float("nan")
            ww = w.loc[mask]
            if ww.sum() <= 0:
                return float(vals.loc[mask].mean())
            return float(np.average(vals.loc[mask], weights=ww))

        gst = wmean("gs_mean_temp_c")
        return pd.Series(
            {
                "pair_rating_mean": wmean("rating_mean"),
                "pair_temp_mean": gst,
                "pair_prec_mean": wmean("gs_total_prec_mm"),
                "pair_rsds_mean": wmean("gs_mean_rsds_wm2"),
                "pair_huss_mean": wmean("gs_mean_huss_kgkg"),
                "pair_hot_month_mean": wmean("gs_max_month_temp_c"),
                "pair_dry_month_mean": wmean("gs_min_month_prec_mm"),
                "pair_price_mean": wmean("price_median"),
                "pair_log_price_mean": wmean("log_price") if "log_price" in src.columns else float("nan"),
                "pair_winery_mean": wmean("n_wineries"),
                "pair_n_years": int(grp["year"].nunique()),
                "climate_class": climate_class_from_gst(gst),
            }
        )

    stats = out.groupby("pair", sort=False).apply(_pair_stats, include_groups=False).reset_index()
    out = out.merge(stats, on="pair", how="left")
    out["rating_anomaly"] = out["rating_mean"] - out["pair_rating_mean"]
    out["temp_anomaly"] = out["gs_mean_temp_c"] - out["pair_temp_mean"]
    out["prec_anomaly"] = out["gs_total_prec_mm"] - out["pair_prec_mean"]
    if "gs_mean_rsds_wm2" in out.columns:
        out["rsds_anomaly"] = out["gs_mean_rsds_wm2"] - out["pair_rsds_mean"]
    else:
        out["rsds_anomaly"] = np.nan
    if "gs_mean_huss_kgkg" in out.columns:
        out["huss_anomaly"] = out["gs_mean_huss_kgkg"] - out["pair_huss_mean"]
    else:
        out["huss_anomaly"] = np.nan
    if "gs_max_month_temp_c" in out.columns and "pair_hot_month_mean" in out.columns:
        out["hot_month_anomaly"] = pd.to_numeric(out["gs_max_month_temp_c"], errors="coerce") - pd.to_numeric(
            out["pair_hot_month_mean"], errors="coerce"
        )
    else:
        out["hot_month_anomaly"] = np.nan
    if "gs_min_month_prec_mm" in out.columns and "pair_dry_month_mean" in out.columns:
        out["dry_month_anomaly"] = pd.to_numeric(out["gs_min_month_prec_mm"], errors="coerce") - pd.to_numeric(
            out["pair_dry_month_mean"], errors="coerce"
        )
    else:
        out["dry_month_anomaly"] = np.nan
    out["temp_x_prec"] = pd.to_numeric(out.get("temp_anomaly"), errors="coerce") * pd.to_numeric(
        out.get("prec_anomaly"), errors="coerce"
    )
    out["price_anomaly"] = out["price_median"] - out["pair_price_mean"]
    if "n_wineries" in out.columns:
        out["winery_anomaly"] = pd.to_numeric(out["n_wineries"], errors="coerce") - out["pair_winery_mean"]
    else:
        out["winery_anomaly"] = np.nan
    if "pair_log_price_mean" in out.columns:
        out["log_price_anomaly"] = pd.to_numeric(out["log_price"], errors="coerce") - pd.to_numeric(
            out["pair_log_price_mean"], errors="coerce"
        )
    else:
        out["log_price_anomaly"] = np.nan
    return attach_variety_climate(out.reset_index(drop=True))


def pair_fixed_weights(panel: pd.DataFrame, *, reference_years: Iterable[int] | None = None) -> pd.Series:
    """Fixed pair weights from reference-window review counts (sums to 1)."""
    src = panel
    if reference_years is not None:
        years = set(int(y) for y in reference_years)
        src = panel.loc[panel["year"].isin(years)]
        if src.empty:
            src = panel
    counts = src.groupby("pair")["n_reviews"].sum().astype(float)
    total = float(counts.sum())
    if total <= 0:
        return counts * 0.0
    return counts / total


def composition_adjusted_index(
    panel: pd.DataFrame,
    *,
    weights: pd.Series | None = None,
    reference_years: Iterable[int] | None = None,
    n_boot: int = 0,
    seed: int = 1,
) -> pd.DataFrame:
    """Fixed-weight average of within-pair rating (and temperature) anomalies.

    Missing pair-years contribute zero anomaly (pair stays at its own mean),
    so the reconstructed rating series holds region×variety composition fixed.
    """
    if panel.empty or "rating_anomaly" not in panel.columns:
        return pd.DataFrame(
            columns=[
                "year",
                "n_observed_pairs",
                "n_reviews",
                "raw_mean_rating",
                "raw_mean_lo",
                "raw_mean_hi",
                "adjusted_rating",
                "adjusted_lo",
                "adjusted_hi",
                "rating_anomaly",
                "temp_anomaly",
                "gs_mean_temp_c",
            ]
        )
    w = weights if weights is not None else pair_fixed_weights(panel, reference_years=reference_years)
    w = w.reindex(panel["pair"].unique()).fillna(0.0)
    w = w / w.sum() if float(w.sum()) > 0 else w
    pair_means = panel.groupby("pair")["pair_rating_mean"].first()
    pair_temps = panel.groupby("pair")["pair_temp_mean"].first()
    rows: list[dict[str, Any]] = []
    for year, grp in panel.groupby("year", sort=True):
        observed = grp.drop_duplicates("pair").set_index("pair")
        anomaly = w * 0.0
        temp_anom = w * 0.0
        overlap = observed.index.intersection(w.index)
        if len(overlap):
            anomaly.loc[overlap] = observed.loc[overlap, "rating_anomaly"].astype(float)
            temp_anom.loc[overlap] = pd.to_numeric(
                observed.loc[overlap, "temp_anomaly"], errors="coerce"
            ).fillna(0.0)
        adj_anom = float((w * anomaly).sum())
        adj_temp = float((w * temp_anom).sum())
        adj_rating = float((w * pair_means.reindex(w.index).fillna(pair_means.mean())).sum() + adj_anom)
        adj_gst = float((w * pair_temps.reindex(w.index).fillna(pair_temps.mean())).sum() + adj_temp)
        raw = float(np.average(grp["rating_mean"], weights=grp["n_reviews"]))
        rows.append(
            {
                "year": int(year),
                "n_observed_pairs": int(observed.shape[0]),
                "n_reviews": int(grp["n_reviews"].sum()),
                "raw_mean_rating": raw,
                "adjusted_rating": adj_rating,
                "rating_anomaly": adj_anom,
                "temp_anomaly": adj_temp,
                "gs_mean_temp_c": adj_gst,
            }
        )
    out = pd.DataFrame(rows)
    if int(n_boot) <= 0 or panel.empty or "pair" not in panel.columns or out.empty:
        if not out.empty:
            out["raw_mean_lo"] = np.nan
            out["raw_mean_hi"] = np.nan
            out["adjusted_lo"] = np.nan
            out["adjusted_hi"] = np.nan
        return out
    grouped = {str(p): g for p, g in panel.groupby(panel["pair"].astype(str))}
    pairs = np.array(list(grouped))
    rng = np.random.default_rng(seed)
    raw_draws: dict[int, list[float]] = {int(y): [] for y in out["year"]}
    adj_draws: dict[int, list[float]] = {int(y): [] for y in out["year"]}
    for _ in range(int(n_boot)):
        draw = rng.choice(pairs, size=len(pairs), replace=True)
        chunks = []
        for i, p in enumerate(draw):
            g = grouped[str(p)].copy()
            g["pair"] = f"{p}#{i}"
            chunks.append(g)
        boot = pd.concat(chunks, ignore_index=True)
        boot_w = pair_fixed_weights(boot, reference_years=reference_years)
        boot_idx = composition_adjusted_index(boot, weights=boot_w, reference_years=reference_years, n_boot=0)
        for _, row in boot_idx.iterrows():
            year = int(row["year"])
            if year in raw_draws:
                raw_draws[year].append(float(row["raw_mean_rating"]))
                adj_draws[year].append(float(row["adjusted_rating"]))
    out["raw_mean_lo"] = [float(np.percentile(raw_draws[int(y)], 2.5)) if raw_draws[int(y)] else np.nan for y in out["year"]]
    out["raw_mean_hi"] = [float(np.percentile(raw_draws[int(y)], 97.5)) if raw_draws[int(y)] else np.nan for y in out["year"]]
    out["adjusted_lo"] = [float(np.percentile(adj_draws[int(y)], 2.5)) if adj_draws[int(y)] else np.nan for y in out["year"]]
    out["adjusted_hi"] = [float(np.percentile(adj_draws[int(y)], 97.5)) if adj_draws[int(y)] else np.nan for y in out["year"]]
    return out


def balanced_panel_pairs(
    panel: pd.DataFrame,
    *,
    start_year: int,
    end_year: int,
    min_years: int = DEFAULT_MIN_BALANCED_YEARS,
) -> list[str]:
    """Pairs observed in both early and late thirds of the window, with enough years."""
    sub = panel.loc[panel["year"].between(int(start_year), int(end_year))]
    if sub.empty:
        return []
    span = int(end_year) - int(start_year) + 1
    early_hi = int(start_year) + max(span // 3, 1) - 1
    late_lo = int(end_year) - max(span // 3, 1) + 1
    keep: list[str] = []
    for pair, grp in sub.groupby("pair"):
        years = set(int(y) for y in grp["year"])
        if len(years) < min_years:
            continue
        if not any(y <= early_hi for y in years):
            continue
        if not any(y >= late_lo for y in years):
            continue
        keep.append(str(pair))
    return keep


def _ols(X: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    n, k = X.shape
    beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    sse = float(resid @ resid)
    sst = float(((y - y.mean()) ** 2).sum())
    sigma2 = sse / max(n - k, 1)
    try:
        xtx_inv = np.linalg.inv(X.T @ X)
    except np.linalg.LinAlgError:
        xtx_inv = np.linalg.pinv(X.T @ X)
    se = np.sqrt(np.maximum(np.diag(xtx_inv) * sigma2, 0.0))
    r2 = 1.0 - sse / sst if sst > 0 else float("nan")
    return {
        "beta": beta,
        "se": se,
        "resid": resid,
        "sse": sse,
        "n": n,
        "k": k,
        "r2": r2,
        "sigma2": sigma2,
        "xtx_inv": xtx_inv,
    }


def _cluster_robust_var(X: np.ndarray, resid: np.ndarray, clusters: np.ndarray, xtx_inv: np.ndarray) -> np.ndarray:
    """Liang–Zeger cluster-robust covariance; clusters are region×variety pair ids."""
    n, k = X.shape
    meat = np.zeros((k, k), dtype=float)
    labels = pd.Series(clusters).astype(str).to_numpy()
    unique = np.unique(labels)
    for g in unique:
        idx = labels == g
        score = X[idx].T @ resid[idx]
        meat += np.outer(score, score)
    g_n = max(int(len(unique)), 1)
    adj = (g_n / max(g_n - 1, 1)) * ((n - 1) / max(n - k, 1))
    return xtx_inv @ (meat * adj) @ xtx_inv


def _cluster_robust_se(X: np.ndarray, resid: np.ndarray, clusters: np.ndarray, xtx_inv: np.ndarray) -> np.ndarray:
    """Liang–Zeger cluster-robust SEs; clusters are region×variety pair ids."""
    var = _cluster_robust_var(X, resid, clusters, xtx_inv)
    return np.sqrt(np.maximum(np.diag(var), 0.0))


def _ci95(coef: float, se: float) -> tuple[float, float]:
    if not np.isfinite(coef) or not np.isfinite(se):
        return float("nan"), float("nan")
    return float(coef - 1.96 * se), float(coef + 1.96 * se)


CLIMATE_JOINT_TERMS: tuple[str, ...] = (
    "temp_anomaly",
    "temp_sq",
    "prec_anomaly",
    "huss_anomaly",
    "rsds_anomaly",
)
MULTIVARIATE_CLIMATE_VARS: tuple[tuple[str, str], ...] = (
    ("gs_mean_temp_c", "temperature"),
    ("gs_total_prec_mm", "precipitation"),
    ("gs_mean_huss_kgkg", "humidity"),
    ("gs_mean_rsds_wm2", "radiation"),
)
MULTIVARIATE_ANOMALY_VARS: tuple[str, ...] = (
    "temp_anomaly",
    "prec_anomaly",
    "huss_anomaly",
    "rsds_anomaly",
)


def _joint_climate_stats(
    *,
    beta: np.ndarray,
    names: list[str],
    var: np.ndarray,
    X: np.ndarray,
    y: np.ndarray,
    sse_full: float,
    r2_full: float,
    n: int,
    k: int,
    n_clusters: int,
) -> dict[str, Any]:
    """H0: all climate coefficients are zero, net of pair and vintage-year FE."""
    terms = [t for t in CLIMATE_JOINT_TERMS if t in names]
    empty: dict[str, Any] = {
        "terms": terms,
        "n_restrictions": 0,
        "wald_chi2": float("nan"),
        "wald_p": None,
        "nested_f": float("nan"),
        "nested_f_p": None,
        "delta_r2": float("nan"),
        "r2_full": float(r2_full),
    }
    if not terms or X.size == 0:
        return empty
    idx = [names.index(t) for t in terms]
    q = len(idx)
    b = np.asarray(beta, dtype=float)[idx]
    V = var[np.ix_(idx, idx)]
    try:
        wald = float(b @ np.linalg.solve(V, b))
    except np.linalg.LinAlgError:
        wald = float(b @ np.linalg.pinv(V) @ b)
    drop = set(terms)
    keep = [i for i, name in enumerate(names) if name not in drop]
    reduced = _ols(X[:, keep], y) if keep else {"sse": float(((y - y.mean()) ** 2).sum()), "r2": 0.0}
    f_stat = (
        ((float(reduced["sse"]) - float(sse_full)) / q) / (float(sse_full) / max(n - k, 1))
        if sse_full > 0
        else float("nan")
    )
    return {
        "terms": terms,
        "n_restrictions": q,
        "wald_chi2": wald,
        "wald_p": _chi2_pvalue(wald, q),
        "nested_f": float(f_stat) if np.isfinite(f_stat) else float("nan"),
        "nested_f_p": _f_pvalue(float(f_stat), q, max(n - k, 1)) if np.isfinite(f_stat) else None,
        "delta_r2": float(r2_full - float(reduced["r2"])) if np.isfinite(r2_full) else float("nan"),
        "r2_full": float(r2_full),
        "n_clusters": int(n_clusters),
        "n_rows": int(n),
    }


def cultivar_window_frame(panel: pd.DataFrame) -> pd.DataFrame:
    """Drop mapped blends from variety-window analyses."""
    if panel.empty:
        return panel
    if "is_blend" in panel.columns:
        return panel.loc[~panel["is_blend"].astype(bool)].copy()
    if "variety" in panel.columns:
        return panel.loc[~panel["variety"].map(is_blend_variety)].copy()
    return panel


def _f_pvalue(f_stat: float, dfn: int, dfd: int) -> float | None:
    if not np.isfinite(f_stat) or dfn <= 0 or dfd <= 0:
        return None
    try:
        from scipy.stats import f as f_dist

        return float(f_dist.sf(f_stat, dfn, dfd))
    except Exception:
        return None


def _chi2_pvalue(stat: float, df: int) -> float | None:
    if not np.isfinite(stat) or df <= 0:
        return None
    try:
        from scipy.stats import chi2

        return float(chi2.sf(stat, df))
    except Exception:
        return None


def _t_pvalue(t_stat: float, df: int) -> float | None:
    if not np.isfinite(t_stat) or df <= 0:
        return None
    try:
        from scipy.stats import t as t_dist

        return float(2.0 * t_dist.sf(abs(t_stat), df))
    except Exception:
        return None


@dataclass
class ClimateResponseResult:
    n_rows: int
    n_pairs: int
    r2_linear: float
    r2_quadratic: float
    temp_linear: float
    temp_linear_se: float
    temp_quad: float
    temp_quad_se: float
    temp_quad_p: float | None
    f_quad_vs_linear: float | None
    f_p_value: float | None
    peak_temp_anomaly_c: float | None
    year_center: float | None = None
    coefficients: dict[str, float] = field(default_factory=dict)
    std_errors: dict[str, float] = field(default_factory=dict)
    ols_std_errors: dict[str, float] = field(default_factory=dict)
    n_clusters: int = 0
    temp_linear_ci95_lo: float | None = None
    temp_linear_ci95_hi: float | None = None
    temp_quad_ci95_lo: float | None = None
    temp_quad_ci95_hi: float | None = None
    peak_ci95_lo: float | None = None
    peak_ci95_hi: float | None = None
    gst_support: dict[str, float] = field(default_factory=dict)
    year_effects: str = "fe"
    extra_controls: tuple[str, ...] = ()
    class_slopes: pd.DataFrame = field(default_factory=pd.DataFrame)
    variety_class_slopes: pd.DataFrame = field(default_factory=pd.DataFrame)
    variety_group_slopes: pd.DataFrame = field(default_factory=pd.DataFrame)
    suitability_band_slopes: pd.DataFrame = field(default_factory=pd.DataFrame)
    bins: pd.DataFrame = field(default_factory=pd.DataFrame)
    fit_frame: pd.DataFrame = field(default_factory=pd.DataFrame)
    climate_joint: dict[str, Any] = field(default_factory=dict)


def _is_year_dummy(name: str) -> bool:
    """Vintage-year dummy names are year_YYYY, not the linear year_c term."""
    if not str(name).startswith("year_"):
        return False
    return str(name)[5:].isdigit()


def _design_matrix(
    frame: pd.DataFrame,
    *,
    quadratic: bool,
    year_effects: str = "fe",
    extra_controls: Iterable[str] = (),
) -> tuple[np.ndarray, list[str]]:
    """Pair-demeaned outcome design: climate anomalies plus year FE or linear year.

    Main specification uses vintage-year dummies so climate coefficients are
    identified from within-pair, within-year variation. Year FE are not used
    when scoring holdout or future climates. Price/winery are optional controls.
    """
    cols = ["temp_anomaly"]
    if quadratic:
        cols.append("temp_sq")
    for name in ("prec_anomaly", "huss_anomaly", "rsds_anomaly"):
        if name not in frame.columns:
            continue
        series = pd.to_numeric(frame[name], errors="coerce")
        if not series.notna().any():
            continue
        if float(series.fillna(0.0).std(ddof=0)) <= 1e-12:
            continue
        cols.append(name)
    mode = str(year_effects or "fe").strip().lower()
    if mode == "linear":
        if "year_c" not in frame.columns and "year" in frame.columns:
            frame = frame.copy()
            frame["year_c"] = frame["year"] - float(frame["year"].mean())
        if "year_c" in frame.columns:
            cols.append("year_c")
    for name in extra_controls:
        if name not in frame.columns:
            continue
        series = pd.to_numeric(frame[name], errors="coerce")
        if not series.notna().any() or float(series.fillna(0.0).std(ddof=0)) <= 1e-12:
            continue
        cols.append(str(name))
    X_parts = [np.ones(len(frame))]
    names = ["intercept"]
    for col in cols:
        X_parts.append(pd.to_numeric(frame[col], errors="coerce").fillna(0.0).to_numpy(dtype=float))
        names.append(col)
    if mode == "fe" and "year" in frame.columns:
        years = sorted(int(y) for y in pd.to_numeric(frame["year"], errors="coerce").dropna().unique())
        for year in years[1:]:
            X_parts.append((pd.to_numeric(frame["year"], errors="coerce") == year).astype(float).to_numpy())
            names.append(f"year_{year}")
    return np.column_stack(X_parts), names


def _quadratic_coefficients(
    frame: pd.DataFrame,
    *,
    year_effects: str = "fe",
    extra_controls: Iterable[str] = (),
) -> dict[str, float]:
    src = frame.dropna(subset=["rating_anomaly", "temp_anomaly"]).copy()
    if src.empty:
        return {}
    src["temp_sq"] = src["temp_anomaly"] ** 2
    if str(year_effects).strip().lower() == "linear" and "year_c" not in src.columns and "year" in src.columns:
        src["year_c"] = src["year"] - float(src["year"].mean())
    y = src["rating_anomaly"].to_numpy(dtype=float)
    extras = tuple(extra_controls)
    X, names = _design_matrix(src, quadratic=True, year_effects=year_effects, extra_controls=extras)
    if len(src) <= X.shape[1]:
        return {}
    fit = _ols(X, y)
    return dict(zip(names, [float(v) for v in fit["beta"]]))


def peak_from_coefficients(coefs: dict[str, float]) -> float:
    b1 = float(coefs.get("temp_anomaly", float("nan")))
    b2 = float(coefs.get("temp_sq", float("nan")))
    if not np.isfinite(b1) or not np.isfinite(b2) or abs(b2) < 1e-12:
        return float("nan")
    return float(-b1 / (2.0 * b2))


def cluster_bootstrap_peak(
    frame: pd.DataFrame,
    *,
    n_boot: int = 120,
    seed: int = 1,
    year_effects: str = "fe",
    extra_controls: Iterable[str] = (),
) -> dict[str, Any]:
    """Pair-cluster bootstrap of the GST quadratic peak (temp_anomaly units)."""
    empty = {
        "n_boot": 0,
        "n_valid": 0,
        "peak_ci95_lo": None,
        "peak_ci95_hi": None,
        "temp_quad_ci95_lo": None,
        "temp_quad_ci95_hi": None,
        "temp_linear_ci95_lo": None,
        "temp_linear_ci95_hi": None,
    }
    if frame.empty or "pair" not in frame.columns:
        return empty
    src = frame.dropna(subset=["rating_anomaly", "temp_anomaly"]).copy()
    pairs = src["pair"].astype(str).unique()
    if len(pairs) < 8 or len(src) < 30:
        return empty
    rng = np.random.default_rng(seed)
    peaks: list[float] = []
    quads: list[float] = []
    lins: list[float] = []
    grouped = {p: g for p, g in src.groupby(src["pair"].astype(str))}
    for _ in range(int(n_boot)):
        draw = rng.choice(pairs, size=len(pairs), replace=True)
        boot = pd.concat([grouped[p] for p in draw], ignore_index=True)
        coefs = _quadratic_coefficients(boot, year_effects=year_effects, extra_controls=extra_controls)
        if not coefs:
            continue
        peak = peak_from_coefficients(coefs)
        if np.isfinite(peak):
            peaks.append(peak)
        if np.isfinite(coefs.get("temp_sq", float("nan"))):
            quads.append(float(coefs["temp_sq"]))
        if np.isfinite(coefs.get("temp_anomaly", float("nan"))):
            lins.append(float(coefs["temp_anomaly"]))
    if len(peaks) < 20:
        return {**empty, "n_boot": int(n_boot), "n_valid": int(len(peaks))}
    return {
        "n_boot": int(n_boot),
        "n_valid": int(len(peaks)),
        "peak_ci95_lo": float(np.percentile(peaks, 2.5)),
        "peak_ci95_hi": float(np.percentile(peaks, 97.5)),
        "temp_quad_ci95_lo": float(np.percentile(quads, 2.5)) if quads else None,
        "temp_quad_ci95_hi": float(np.percentile(quads, 97.5)) if quads else None,
        "temp_linear_ci95_lo": float(np.percentile(lins, 2.5)) if lins else None,
        "temp_linear_ci95_hi": float(np.percentile(lins, 97.5)) if lins else None,
        "draws": {"peak": peaks, "temp_sq": quads, "temp_anomaly": lins},
    }


def cluster_bootstrap_coefficients(
    frame: pd.DataFrame,
    *,
    n_boot: int = 120,
    seed: int = 1,
    year_effects: str = "fe",
    extra_controls: Iterable[str] = (),
) -> pd.DataFrame:
    """Pair-cluster bootstrap draws of the within-pair climate coefficients."""
    if frame.empty or "pair" not in frame.columns:
        return pd.DataFrame()
    src = frame.dropna(subset=["rating_anomaly", "temp_anomaly"]).copy()
    pairs = src["pair"].astype(str).unique()
    if len(pairs) < 8:
        return pd.DataFrame()
    rng = np.random.default_rng(seed)
    grouped = {p: g for p, g in src.groupby(src["pair"].astype(str))}
    rows: list[dict[str, float]] = []
    for i in range(int(n_boot)):
        draw = rng.choice(pairs, size=len(pairs), replace=True)
        boot = pd.concat([grouped[p] for p in draw], ignore_index=True)
        coefs = _quadratic_coefficients(boot, year_effects=year_effects, extra_controls=extra_controls)
        if coefs:
            coefs["draw"] = float(i)
            rows.append(coefs)
    return pd.DataFrame(rows)


def observed_temperature_support(
    panel: pd.DataFrame,
    *,
    train_before: int = DEFAULT_TRAIN_BEFORE_YEAR,
) -> dict[str, Any]:
    """Historical T' range used to clip response curves (no extrapolation)."""
    if panel.empty:
        return {
            "temp_min": float("nan"),
            "temp_max": float("nan"),
            "temp_values": np.array([], dtype=float),
            "prec_sd": float("nan"),
            "n": 0,
        }
    src = panel
    if "year" in panel.columns:
        src = panel.loc[pd.to_numeric(panel["year"], errors="coerce") < int(train_before)]
    temp = pd.to_numeric(src.get("temp_anomaly"), errors="coerce").dropna()
    prec = pd.to_numeric(src.get("prec_anomaly"), errors="coerce").dropna()
    return {
        "temp_min": float(temp.min()) if len(temp) else float("nan"),
        "temp_max": float(temp.max()) if len(temp) else float("nan"),
        "temp_values": temp.to_numpy(dtype=float),
        "prec_sd": float(prec.std(ddof=1)) if len(prec) > 1 else float("nan"),
        "n": int(len(temp)),
    }


def temperature_anomaly_grid(temp_min: float, temp_max: float, *, n: int = 121) -> np.ndarray:
    if not np.isfinite(temp_min) or not np.isfinite(temp_max):
        return np.array([], dtype=float)
    if float(temp_max) <= float(temp_min):
        return np.array([float(temp_min)], dtype=float)
    return np.linspace(float(temp_min), float(temp_max), int(n))


def evaluate_temperature_curve(
    coefficients: dict[str, float],
    t_grid: Iterable[float],
    *,
    draws: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Quadratic GST response; CI from pair-cluster bootstrap draws when given.

    The grid must already be clipped to the historical T' range.
    """
    t = np.asarray(list(t_grid), dtype=float)
    if t.size == 0:
        return pd.DataFrame(columns=["temp_anomaly", "rating_difference", "lo", "hi"])
    b1 = float(coefficients.get("temp_anomaly", 0.0) or 0.0)
    b2 = float(coefficients.get("temp_sq", 0.0) or 0.0)
    y = b1 * t + b2 * (t ** 2)
    lo = np.full(t.shape, np.nan)
    hi = np.full(t.shape, np.nan)
    if draws is not None and not draws.empty and "temp_anomaly" in draws.columns:
        d1 = pd.to_numeric(draws["temp_anomaly"], errors="coerce").to_numpy(dtype=float)
        d2 = (
            pd.to_numeric(draws["temp_sq"], errors="coerce").to_numpy(dtype=float)
            if "temp_sq" in draws.columns
            else np.zeros_like(d1)
        )
        mask = np.isfinite(d1) & np.isfinite(d2)
        d1, d2 = d1[mask], d2[mask]
        if d1.size:
            fitted = d1[None, :] * t[:, None] + d2[None, :] * (t[:, None] ** 2)
            lo = np.percentile(fitted, 2.5, axis=1)
            hi = np.percentile(fitted, 97.5, axis=1)
    return pd.DataFrame(
        {
            "temp_anomaly": t,
            "rating_difference": y,
            "lo": lo,
            "hi": hi,
        }
    )


TEMP_PRECIP_SERIES: tuple[tuple[str, float], ...] = (
    ("Low precipitation", -1.0),
    ("Average precipitation", 0.0),
    ("High precipitation", 1.0),
)


def evaluate_temp_precip_curves(
    coefficients: dict[str, float],
    t_grid: Iterable[float],
    prec_sd: float,
    *,
    draws: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Temperature response at −1 / 0 / +1 SD growing-season precipitation anomalies.

    Precipitation main effect is omitted so the panel shows how the temperature
    slope changes with precipitation, not a vertical shift from rainfall itself.
    """
    t = np.asarray(list(t_grid), dtype=float)
    if t.size == 0 or not np.isfinite(prec_sd):
        return pd.DataFrame(columns=["temp_anomaly", "rating_difference", "lo", "hi", "series", "precip_sd_multiple"])
    b1 = float(coefficients.get("temp_anomaly", 0.0) or 0.0)
    b2 = float(coefficients.get("temp_sq", 0.0) or 0.0)
    ix = float(coefficients.get("temp_x_prec", 0.0) or 0.0)
    rows: list[pd.DataFrame] = []
    for label, multiple in TEMP_PRECIP_SERIES:
        p = float(multiple) * float(prec_sd)
        y = b1 * t + b2 * (t ** 2) + ix * t * p
        lo = np.full(t.shape, np.nan)
        hi = np.full(t.shape, np.nan)
        if draws is not None and not draws.empty and "temp_anomaly" in draws.columns:
            d1 = pd.to_numeric(draws["temp_anomaly"], errors="coerce").to_numpy(dtype=float)
            d2 = (
                pd.to_numeric(draws["temp_sq"], errors="coerce").to_numpy(dtype=float)
                if "temp_sq" in draws.columns
                else np.zeros_like(d1)
            )
            dx = (
                pd.to_numeric(draws["temp_x_prec"], errors="coerce").to_numpy(dtype=float)
                if "temp_x_prec" in draws.columns
                else np.zeros_like(d1)
            )
            mask = np.isfinite(d1) & np.isfinite(d2) & np.isfinite(dx)
            d1, d2, dx = d1[mask], d2[mask], dx[mask]
            if d1.size:
                fitted = (
                    d1[None, :] * t[:, None]
                    + d2[None, :] * (t[:, None] ** 2)
                    + dx[None, :] * t[:, None] * p
                )
                lo = np.percentile(fitted, 2.5, axis=1)
                hi = np.percentile(fitted, 97.5, axis=1)
        rows.append(
            pd.DataFrame(
                {
                    "temp_anomaly": t,
                    "rating_difference": y,
                    "lo": lo,
                    "hi": hi,
                    "series": label,
                    "precip_sd_multiple": multiple,
                    "prec_anomaly": p,
                }
            )
        )
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


CLIMATE_ASSOCIATED_TERMS: tuple[str, ...] = (
    "temp_anomaly",
    "temp_sq",
    "prec_anomaly",
    "huss_anomaly",
    "rsds_anomaly",
    "temp_x_prec",
)
FIG1_BASELINE_YEARS: tuple[int, int] = (2001, 2005)
FIG1_LATE_YEARS: tuple[int, int] = (2012, 2016)
# Neighbouring CMIP knots: ~10 years at the 2030 edge, ~20 years thereafter.
CLIMATE_NOVELTY_WINDOWS: dict[int, tuple[int, ...]] = {
    2030: (2030, 2040),
    2040: (2030, 2040, 2050),
    2050: (2040, 2050, 2060),
    2060: (2050, 2060, 2070),
    2070: (2060, 2070, 2080),
    2080: (2060, 2070, 2080),
}


def climate_associated_contribution(frame: pd.DataFrame, coefficients: dict[str, float]) -> pd.Series:
    """Pair-year climate-associated rating difference, excluding vintage-year FE."""
    if frame.empty:
        return pd.Series(dtype=float)
    temp = pd.to_numeric(frame.get("temp_anomaly"), errors="coerce").fillna(0.0)
    prec = pd.to_numeric(frame.get("prec_anomaly"), errors="coerce").fillna(0.0)
    huss = pd.to_numeric(frame.get("huss_anomaly"), errors="coerce").fillna(0.0)
    rsds = pd.to_numeric(frame.get("rsds_anomaly"), errors="coerce").fillna(0.0)
    coef = coefficients or {}
    return (
        float(coef.get("temp_anomaly", 0.0) or 0.0) * temp
        + float(coef.get("temp_sq", 0.0) or 0.0) * (temp ** 2)
        + float(coef.get("prec_anomaly", 0.0) or 0.0) * prec
        + float(coef.get("huss_anomaly", 0.0) or 0.0) * huss
        + float(coef.get("rsds_anomaly", 0.0) or 0.0) * rsds
        + float(coef.get("temp_x_prec", 0.0) or 0.0) * temp * prec
    )


def _period_mean(frame: pd.DataFrame, col: str, start: int, end: int) -> float:
    if frame.empty or col not in frame.columns or "year" not in frame.columns:
        return float("nan")
    sub = pd.to_numeric(frame.loc[frame["year"].between(int(start), int(end)), col], errors="coerce").dropna()
    return float(sub.mean()) if len(sub) else float("nan")


def relative_to_baseline(
    frame: pd.DataFrame,
    columns: Iterable[str],
    *,
    baseline: tuple[int, int] = FIG1_BASELINE_YEARS,
) -> pd.DataFrame:
    """Subtract the 2001–2005 mean of each column so series share a common origin."""
    out = frame.copy()
    lo, hi = int(baseline[0]), int(baseline[1])
    for col in columns:
        if col not in out.columns:
            continue
        mu = _period_mean(out, col, lo, hi)
        out[col] = pd.to_numeric(out[col], errors="coerce") - mu
    return out


def yearly_climate_design(
    panel: pd.DataFrame,
    *,
    weights: pd.Series | None = None,
    reference_years: Iterable[int] | None = None,
) -> pd.DataFrame:
    """Composition-held yearly means of climate terms (missing pair-years contribute 0)."""
    if panel.empty or "year" not in panel.columns:
        return pd.DataFrame()
    src = panel.copy()
    src["temp_sq"] = pd.to_numeric(src.get("temp_anomaly"), errors="coerce").fillna(0.0) ** 2
    if "temp_x_prec" not in src.columns:
        src["temp_x_prec"] = (
            pd.to_numeric(src.get("temp_anomaly"), errors="coerce").fillna(0.0)
            * pd.to_numeric(src.get("prec_anomaly"), errors="coerce").fillna(0.0)
        )
    w = weights if weights is not None else None
    if w is None:
        if "n_reviews" in src.columns:
            w = pair_fixed_weights(src, reference_years=reference_years)
        else:
            w = pd.Series(1.0, index=pd.Index(src["pair"].unique(), name="pair"))
    w = w.reindex(src["pair"].unique()).fillna(0.0)
    if float(w.sum()) > 0:
        w = w / w.sum()
    rows: list[dict[str, Any]] = []
    for year, grp in src.groupby("year", sort=True):
        observed = grp.drop_duplicates("pair").set_index("pair")
        rec: dict[str, Any] = {"year": int(year), "n_observed_pairs": int(observed.shape[0])}
        for term in CLIMATE_ASSOCIATED_TERMS:
            series = w * 0.0
            overlap = observed.index.intersection(w.index)
            if len(overlap) and term in observed.columns:
                series.loc[overlap] = pd.to_numeric(observed.loc[overlap, term], errors="coerce").fillna(0.0)
            rec[term] = float((w * series).sum())
        rows.append(rec)
    return pd.DataFrame(rows)


def climate_associated_yearly(
    panel: pd.DataFrame,
    coefficients: dict[str, float],
    *,
    weights: pd.Series | None = None,
    draws: pd.DataFrame | None = None,
    baseline: tuple[int, int] = FIG1_BASELINE_YEARS,
    reference_years: Iterable[int] | None = None,
) -> pd.DataFrame:
    """Yearly climate-associated rating change, excluding vintage-year FE.

    The series is relative to ``baseline`` (default 2001–2005). Interval comes
    from cluster-bootstrap coefficient draws when provided.
    """
    design = yearly_climate_design(panel, weights=weights, reference_years=reference_years)
    if design.empty:
        return pd.DataFrame()
    y = climate_associated_contribution(design, coefficients)
    out = design[["year", "n_observed_pairs"]].copy()
    out["climate_associated"] = y.to_numpy(dtype=float)
    base = _period_mean(out, "climate_associated", baseline[0], baseline[1])
    out["climate_associated"] = out["climate_associated"] - base
    lo = np.full(len(out), np.nan)
    hi = np.full(len(out), np.nan)
    if draws is not None and not draws.empty:
        fitted = []
        for _, row in draws.iterrows():
            coefs = {k: float(row[k]) for k in CLIMATE_ASSOCIATED_TERMS if k in row.index and pd.notna(row[k])}
            if "temp_anomaly" not in coefs and "temp_sq" not in coefs:
                continue
            series = climate_associated_contribution(design, coefs).to_numpy(dtype=float)
            mu = float(np.nanmean(series[design["year"].between(baseline[0], baseline[1])]))
            fitted.append(series - mu)
        if fitted:
            arr = np.vstack(fitted)
            lo = np.percentile(arr, 2.5, axis=0)
            hi = np.percentile(arr, 97.5, axis=0)
    out["climate_associated_lo"] = lo
    out["climate_associated_hi"] = hi
    return out


def fig1_historical_changes(
    index: pd.DataFrame,
    climate_yearly: pd.DataFrame,
    *,
    baseline: tuple[int, int] = FIG1_BASELINE_YEARS,
    late: tuple[int, int] = FIG1_LATE_YEARS,
) -> pd.DataFrame:
    """Raw, composition-adjusted, and climate-associated changes vs 2001–2005."""
    if index.empty:
        return pd.DataFrame()
    cols = ["year"]
    for col in ("raw_mean_rating", "adjusted_rating", "raw_mean_lo", "raw_mean_hi", "adjusted_lo", "adjusted_hi"):
        if col in index.columns:
            cols.append(col)
    out = index[cols].copy()
    raw_base = _period_mean(out, "raw_mean_rating", baseline[0], baseline[1])
    adj_base = _period_mean(out, "adjusted_rating", baseline[0], baseline[1])
    out["raw_change"] = pd.to_numeric(out["raw_mean_rating"], errors="coerce") - raw_base
    out["adjusted_change"] = pd.to_numeric(out["adjusted_rating"], errors="coerce") - adj_base
    if "raw_mean_lo" in out.columns:
        out["raw_change_lo"] = pd.to_numeric(out["raw_mean_lo"], errors="coerce") - raw_base
        out["raw_change_hi"] = pd.to_numeric(out["raw_mean_hi"], errors="coerce") - raw_base
    if "adjusted_lo" in out.columns:
        out["adjusted_change_lo"] = pd.to_numeric(out["adjusted_lo"], errors="coerce") - adj_base
        out["adjusted_change_hi"] = pd.to_numeric(out["adjusted_hi"], errors="coerce") - adj_base
    if not climate_yearly.empty and "year" in climate_yearly.columns:
        clim = climate_yearly[["year"] + [c for c in climate_yearly.columns if c != "year"]]
        out = out.merge(clim, on="year", how="left")
    out.attrs["raw_late_change"] = _period_mean(out, "raw_change", late[0], late[1])
    out.attrs["adjusted_late_change"] = _period_mean(out, "adjusted_change", late[0], late[1])
    clim_col = "climate_associated" if "climate_associated" in out.columns else None
    out.attrs["climate_late_change"] = _period_mean(out, clim_col, late[0], late[1]) if clim_col else float("nan")
    return out


def average_future_climate_windows(
    future_panel: pd.DataFrame,
    *,
    windows: dict[int, tuple[int, ...]] | None = None,
) -> pd.DataFrame:
    """Replace single target years with pair-level means over neighbouring knots."""
    windows = windows or CLIMATE_NOVELTY_WINDOWS
    if future_panel.empty or "pair" not in future_panel.columns:
        return pd.DataFrame()
    numeric = []
    seen: set[str] = set()
    for c in (
        list(MULTIVARIATE_ANOMALY_VARS)
        + [col for col, _ in MULTIVARIATE_CLIMATE_VARS]
        + ["gs_mean_temp_c", "gs_total_prec_mm", "gs_mean_huss_kgkg", "gs_mean_rsds_wm2"]
    ):
        if c in future_panel.columns and c not in seen:
            numeric.append(c)
            seen.add(c)
    keep = ["pair"] + [c for c in ("country", "province", "variety", "ssp") if c in future_panel.columns]
    parts: list[pd.DataFrame] = []
    for label, years in windows.items():
        sub = future_panel.loc[pd.to_numeric(future_panel.get("year"), errors="coerce").isin(years)]
        if sub.empty:
            continue
        grouped = sub.groupby(keep, dropna=False)[numeric].mean(numeric_only=True).reset_index()
        grouped["year"] = int(label)
        grouped["window_years"] = ",".join(str(y) for y in years)
        parts.append(grouped)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def future_multivariate_climate_support_windows(
    hist_train: pd.DataFrame,
    future_panel: pd.DataFrame,
    *,
    ssp: str = "",
    windows: dict[int, tuple[int, ...]] | None = None,
) -> pd.DataFrame:
    """Mahalanobis novelty using period-mean climate, not a single knot year."""
    averaged = average_future_climate_windows(future_panel, windows=windows)
    if averaged.empty:
        return pd.DataFrame()
    out = future_multivariate_climate_support(hist_train, averaged, ssp=ssp)
    if out.empty:
        return out
    meta = averaged.drop_duplicates("year")[["year", "window_years"]] if "window_years" in averaged.columns else pd.DataFrame()
    if not meta.empty:
        out = out.merge(meta, on="year", how="left")
    out["climate_period"] = "multi_year_mean"
    return out


HISTORICAL_MAHALANOBIS_SHARE = 0.05
FIG1B_NOVELTY_YEARS: tuple[int, ...] = (2030, 2040, 2050, 2060, 2070, 2080)
FIG1B_SHIFT_YEARS: tuple[int, ...] = (2050, 2080)
FIG1B_HISTORICAL_X = 2020


def fig1_climate_novelty_trajectory(
    support: pd.DataFrame,
    *,
    historical_share: float = HISTORICAL_MAHALANOBIS_SHARE,
    years: tuple[int, ...] = FIG1B_NOVELTY_YEARS,
) -> pd.DataFrame:
    """Historical reference plus future decade shares beyond the Mahalanobis p95.

    The historical share is 5% by construction of a 95th-percentile threshold.
    It is a pooled reference, not an SSP outcome. Future years use the values in
    ``support`` (period-mean climate when that table was built from windows).
    """
    ssps = ("ssp126", "ssp245", "ssp585")
    src = pd.DataFrame() if support is None or support.empty else support.copy()
    if not src.empty:
        if "ssp" in src.columns:
            src["ssp"] = src["ssp"].astype(str).str.lower()
        if "year" in src.columns:
            src["year"] = pd.to_numeric(src["year"], errors="coerce")
    available_years = (
        {int(y) for y in pd.to_numeric(src["year"], errors="coerce").dropna()}
        if not src.empty and "year" in src.columns
        else set()
    )
    emit_years = tuple(y for y in years if y in available_years) if available_years else years
    rows: list[dict[str, Any]] = [
        {
            "ssp": "",
            "period": "Historical reference",
            "year": np.nan,
            "x": FIG1B_HISTORICAL_X,
            "share": float(historical_share),
            "series": "reference",
        }
    ]
    for ssp in ssps:
        for year in emit_years:
            share = float("nan")
            if not src.empty and "share_beyond_hist_mahalanobis_p95" in src.columns:
                sub = src.loc[src["ssp"].eq(ssp) & src["year"].eq(int(year))]
                if not sub.empty:
                    share = float(sub["share_beyond_hist_mahalanobis_p95"].iloc[0])
            rows.append(
                {
                    "ssp": ssp,
                    "period": str(int(year)),
                    "year": int(year),
                    "x": int(year),
                    "share": share,
                    "series": "ssp",
                }
            )
    return pd.DataFrame(rows)


def future_median_climate_shifts(
    future_panel: pd.DataFrame,
    *,
    years: tuple[int, ...] = FIG1B_SHIFT_YEARS,
) -> pd.DataFrame:
    """Median pair-level climate change vs each combination's historical mean."""
    if future_panel.empty or "year" not in future_panel.columns:
        return pd.DataFrame()
    src = future_panel.loc[pd.to_numeric(future_panel["year"], errors="coerce").isin(years)].copy()
    if src.empty:
        return pd.DataFrame()
    temp = pd.to_numeric(src.get("gs_mean_temp_c"), errors="coerce") - pd.to_numeric(src.get("pair_temp_mean"), errors="coerce")
    prec_hist = pd.to_numeric(src.get("pair_prec_mean"), errors="coerce")
    prec_fut = pd.to_numeric(src.get("gs_total_prec_mm"), errors="coerce")
    huss_hist = pd.to_numeric(src.get("pair_huss_mean"), errors="coerce")
    huss_fut = pd.to_numeric(src.get("gs_mean_huss_kgkg"), errors="coerce")
    rsds = pd.to_numeric(src.get("gs_mean_rsds_wm2"), errors="coerce") - pd.to_numeric(src.get("pair_rsds_mean"), errors="coerce")
    src = src.assign(
        temperature_c=temp,
        precipitation_pct=np.where(prec_hist > 0, 100.0 * (prec_fut / prec_hist - 1.0), np.nan),
        humidity_pct=np.where(huss_hist > 0, 100.0 * (huss_fut / huss_hist - 1.0), np.nan),
        radiation_wm2=rsds,
    )
    rows: list[dict[str, Any]] = []
    keys = ["ssp", "year"] if "ssp" in src.columns else ["year"]
    for key, grp in src.groupby(keys, sort=True):
        rec = dict(zip(keys, key if isinstance(key, tuple) else (key,)))
        rec["n_pairs"] = int(grp["pair"].nunique()) if "pair" in grp.columns else int(len(grp))
        rec["median_temperature_c"] = float(grp["temperature_c"].median())
        rec["median_precipitation_pct"] = float(grp["precipitation_pct"].median())
        rec["median_humidity_pct"] = float(grp["humidity_pct"].median())
        rec["median_radiation_wm2"] = float(grp["radiation_wm2"].median())
        rows.append(rec)
    return pd.DataFrame(rows)


def fit_within_climate_response(
    panel: pd.DataFrame,
    *,
    train_before: int = DEFAULT_TRAIN_BEFORE_YEAR,
    min_rows: int = 30,
    n_boot: int = 120,
    year_effects: str = "fe",
    extra_controls: Iterable[str] = (),
) -> ClimateResponseResult:
    """Two-way panel: pair-demeaned ratings + vintage-year FE + climate anomalies.

    Equal-weight pair-years (not review-weighted). Cluster SEs at the
    region×variety combination. Year FE identify climate effects net of
    common vintage shocks and are not extrapolated to holdout or SSP years.
    Pass year_effects='linear' for the secular-trend sensitivity.
    """
    extras = tuple(extra_controls)
    empty = ClimateResponseResult(
        n_rows=0,
        n_pairs=0,
        r2_linear=float("nan"),
        r2_quadratic=float("nan"),
        temp_linear=float("nan"),
        temp_linear_se=float("nan"),
        temp_quad=float("nan"),
        temp_quad_se=float("nan"),
        temp_quad_p=None,
        f_quad_vs_linear=None,
        f_p_value=None,
        peak_temp_anomaly_c=None,
        year_effects=str(year_effects),
        extra_controls=extras,
    )
    if panel.empty or "rating_anomaly" not in panel.columns:
        return empty
    fit = panel.loc[panel["year"] < int(train_before)].copy()
    fit = fit.dropna(subset=["rating_anomaly", "temp_anomaly"])
    if len(fit) < min_rows:
        empty.n_rows = int(len(fit))
        empty.n_pairs = int(fit["pair"].nunique()) if not fit.empty else 0
        return empty
    fit["temp_sq"] = fit["temp_anomaly"] ** 2
    fit["year_c"] = fit["year"] - float(fit["year"].mean())
    y = fit["rating_anomaly"].to_numpy(dtype=float)
    X_lin, names_lin = _design_matrix(
        fit, quadratic=False, year_effects=year_effects, extra_controls=extras
    )
    X_quad, names_quad = _design_matrix(
        fit, quadratic=True, year_effects=year_effects, extra_controls=extras
    )
    lin = _ols(X_lin, y)
    quad = _ols(X_quad, y)
    clusters = fit["pair"].astype(str).to_numpy() if "pair" in fit.columns else np.arange(len(fit)).astype(str)
    var_cluster = _cluster_robust_var(X_quad, quad["resid"], clusters, quad["xtx_inv"])
    se_cluster = np.sqrt(np.maximum(np.diag(var_cluster), 0.0))
    se_ols_map = dict(zip(names_quad, [float(v) for v in quad["se"]]))
    se_map = dict(zip(names_quad, [float(v) for v in se_cluster]))
    q = 1
    n_clusters = int(pd.Series(clusters).nunique())
    dfd = max(n_clusters - 1, 1)
    f_stat = ((lin["sse"] - quad["sse"]) / q) / (quad["sse"] / max(quad["n"] - quad["k"], 1)) if quad["sse"] > 0 else float("nan")
    coefs = dict(zip(names_quad, [float(v) for v in quad["beta"]]))
    joint = _joint_climate_stats(
        beta=quad["beta"],
        names=names_quad,
        var=var_cluster,
        X=X_quad,
        y=y,
        sse_full=float(quad["sse"]),
        r2_full=float(quad["r2"]),
        n=int(quad["n"]),
        k=int(quad["k"]),
        n_clusters=n_clusters,
    )
    b1 = coefs.get("temp_anomaly", float("nan"))
    b2 = coefs.get("temp_sq", float("nan"))
    se1 = se_map.get("temp_anomaly", float("nan"))
    se2 = se_map.get("temp_sq", float("nan"))
    t2 = b2 / se2 if se2 and np.isfinite(se2) and se2 > 0 else float("nan")
    peak = None
    if np.isfinite(b1) and np.isfinite(b2) and abs(b2) > 1e-12:
        peak = float(-b1 / (2.0 * b2))
    lin_lo, lin_hi = _ci95(b1, se1)
    quad_lo, quad_hi = _ci95(b2, se2)
    gst = pd.to_numeric(fit.get("gs_mean_temp_c"), errors="coerce")
    anom = pd.to_numeric(fit.get("temp_anomaly"), errors="coerce")
    gst_support = {
        "n_pair_years": float(len(fit)),
        "n_pairs": float(n_clusters),
        "gst_min": float(gst.min()) if gst.notna().any() else float("nan"),
        "gst_max": float(gst.max()) if gst.notna().any() else float("nan"),
        "gst_p05": float(gst.quantile(0.05)) if gst.notna().any() else float("nan"),
        "gst_p95": float(gst.quantile(0.95)) if gst.notna().any() else float("nan"),
        "temp_anomaly_min": float(anom.min()) if anom.notna().any() else float("nan"),
        "temp_anomaly_max": float(anom.max()) if anom.notna().any() else float("nan"),
    }
    boot = (
        cluster_bootstrap_peak(
            fit, n_boot=n_boot, seed=1, year_effects=year_effects, extra_controls=extras
        )
        if n_boot
        else {}
    )
    cultivar = cultivar_window_frame(fit)
    bins = temperature_response_bins(fit)
    slopes = climate_class_slopes(fit)
    return ClimateResponseResult(
        n_rows=int(len(fit)),
        n_pairs=int(fit["pair"].nunique()) if "pair" in fit.columns else n_clusters,
        r2_linear=float(lin["r2"]),
        r2_quadratic=float(quad["r2"]),
        temp_linear=float(b1),
        temp_linear_se=float(se1),
        temp_quad=float(b2),
        temp_quad_se=float(se2),
        temp_quad_p=_t_pvalue(t2, dfd),
        f_quad_vs_linear=float(f_stat) if np.isfinite(f_stat) else None,
        f_p_value=_f_pvalue(float(f_stat), q, max(quad["n"] - quad["k"], 1)) if np.isfinite(f_stat) else None,
        peak_temp_anomaly_c=peak,
        year_center=float(fit["year"].mean()),
        coefficients=coefs,
        std_errors=se_map,
        ols_std_errors=se_ols_map,
        n_clusters=n_clusters,
        temp_linear_ci95_lo=lin_lo,
        temp_linear_ci95_hi=lin_hi,
        temp_quad_ci95_lo=quad_lo,
        temp_quad_ci95_hi=quad_hi,
        peak_ci95_lo=boot.get("peak_ci95_lo"),
        peak_ci95_hi=boot.get("peak_ci95_hi"),
        gst_support=gst_support,
        year_effects=str(year_effects),
        extra_controls=extras,
        class_slopes=slopes,
        variety_class_slopes=variety_maturity_class_slopes(cultivar if not cultivar.empty else fit),
        variety_group_slopes=variety_group_slopes(cultivar if not cultivar.empty else fit),
        suitability_band_slopes=suitability_band_slopes(cultivar if not cultivar.empty else fit),
        bins=bins,
        fit_frame=fit,
        climate_joint=joint,
    )


def grouped_temperature_slopes(
    panel: pd.DataFrame,
    group_col: str,
    *,
    groups: Iterable[str] | None = None,
    min_rows: int = 8,
    min_pairs: int = 1,
    x_col: str = "temp_anomaly",
) -> pd.DataFrame:
    """Linear rating-anomaly response to a temperature term within groups."""
    rows: list[dict[str, Any]] = []
    if panel.empty or group_col not in panel.columns or x_col not in panel.columns:
        return pd.DataFrame(rows)
    if groups is None:
        labels = [str(v) for v in panel[group_col].dropna().unique()]
        labels = sorted(labels, key=lambda g: -int(panel[group_col].astype(str).eq(g).sum()))
    else:
        labels = [str(g) for g in groups]
    for label in labels:
        sub = panel.loc[panel[group_col].astype(str).eq(label)].dropna(subset=["rating_anomaly", x_col])
        n_pairs = int(sub["pair"].nunique()) if not sub.empty and "pair" in sub.columns else 0
        mean_gst = (
            float(pd.to_numeric(sub["gs_mean_temp_c"], errors="coerce").mean())
            if not sub.empty and "gs_mean_temp_c" in sub.columns
            else float("nan")
        )
        mean_vs_opt = (
            float(pd.to_numeric(sub["gst_vs_opt"], errors="coerce").mean())
            if not sub.empty and "gst_vs_opt" in sub.columns
            else float("nan")
        )
        row: dict[str, Any] = {
            group_col: label,
            "n_rows": int(len(sub)),
            "n_pairs": n_pairs,
            "slope": float("nan"),
            "slope_se": float("nan"),
            "p_value": None,
            "r2": float("nan"),
            "mean_gst_c": mean_gst,
            "mean_gst_vs_opt": mean_vs_opt,
            "x_col": x_col,
        }
        if len(sub) < min_rows or n_pairs < min_pairs:
            rows.append(row)
            continue
        x = pd.to_numeric(sub[x_col], errors="coerce").to_numpy(dtype=float)
        y = pd.to_numeric(sub["rating_anomaly"], errors="coerce").to_numpy(dtype=float)
        X = np.column_stack([np.ones(len(x)), x])
        fit = _ols(X, y)
        se_ols = float(fit["se"][1])
        if "pair" in sub.columns and sub["pair"].nunique() >= 2:
            se = float(
                _cluster_robust_se(
                    X,
                    fit["resid"],
                    sub["pair"].astype(str).to_numpy(),
                    fit["xtx_inv"],
                )[1]
            )
            dfd = max(int(sub["pair"].nunique()) - 1, 1)
        else:
            se = se_ols
            dfd = max(fit["n"] - fit["k"], 1)
        slope = float(fit["beta"][1])
        tstat = slope / se if se > 0 else float("nan")
        ci_lo, ci_hi = _ci95(slope, se)
        row.update(
            {
                "slope": slope,
                "slope_se": se,
                "slope_se_ols": se_ols,
                "slope_ci95_lo": ci_lo,
                "slope_ci95_hi": ci_hi,
                "p_value": _t_pvalue(tstat, dfd),
                "r2": float(fit["r2"]),
            }
        )
        rows.append(row)
    return pd.DataFrame(rows)


def climate_class_slopes(panel: pd.DataFrame) -> pd.DataFrame:
    """Linear rating-anomaly response by *region* GST class (not variety)."""
    out = grouped_temperature_slopes(panel, "climate_class", groups=CLIMATE_CLASSES, min_rows=8)
    if out.empty:
        return out
    if "mean_gst_c" in out.columns and "pair_temp_mean" in panel.columns:
        means = []
        for cls in out["climate_class"]:
            sub = panel.loc[panel["climate_class"].eq(cls)]
            means.append(float(pd.to_numeric(sub.get("pair_temp_mean"), errors="coerce").mean()))
        out["mean_gst_c"] = means
    return out


def variety_maturity_class_slopes(panel: pd.DataFrame) -> pd.DataFrame:
    """Warming response by Jones cultivar maturity class (Pinot cool vs Cabernet hot)."""
    return grouped_temperature_slopes(
        panel,
        "variety_maturity_class",
        groups=VARIETY_MATURITY_CLASSES,
        min_rows=12,
        min_pairs=3,
    )


def variety_group_slopes(panel: pd.DataFrame, *, min_rows: int = 15, min_pairs: int = 3) -> pd.DataFrame:
    """Warming response by canonical grape (Syrah/Shiraz merged)."""
    return grouped_temperature_slopes(
        panel,
        "variety_group",
        min_rows=min_rows,
        min_pairs=min_pairs,
    )


def suitability_band_slopes(panel: pd.DataFrame) -> pd.DataFrame:
    """Warming response when the vintage GST is below / in / above that variety's window."""
    return grouped_temperature_slopes(
        panel,
        "suitability_band",
        groups=SUITABILITY_BANDS,
        min_rows=12,
        min_pairs=3,
    )


def suitability_band_interaction(panel: pd.DataFrame) -> pd.DataFrame:
    """Test whether temp_anomaly slopes differ across cultivar suitability bands.

    Model: rating_anomaly ~ temp_anomaly * band, pair-clustered SEs.
    in_band is the reference. The below and above interactions test slope shifts.
    """
    cols = [
        "term",
        "coefficient",
        "se_cluster",
        "ci95_lo",
        "ci95_hi",
        "p_value",
        "n_rows",
        "n_pairs",
        "n_below",
        "n_in_band",
        "n_above",
        "n_pairs_below",
        "n_pairs_in_band",
        "n_pairs_above",
    ]
    src = cultivar_window_frame(panel).dropna(subset=["rating_anomaly", "temp_anomaly", "suitability_band"])
    if src.empty or "pair" not in src.columns or src["pair"].nunique() < 4:
        return pd.DataFrame(columns=cols)
    band = src["suitability_band"].astype(str)
    below = (band == "below").astype(float).to_numpy()
    above = (band == "above").astype(float).to_numpy()
    temp = pd.to_numeric(src["temp_anomaly"], errors="coerce").to_numpy(dtype=float)
    y = pd.to_numeric(src["rating_anomaly"], errors="coerce").to_numpy(dtype=float)
    X = np.column_stack(
        [
            np.ones(len(src)),
            temp,
            below,
            above,
            temp * below,
            temp * above,
        ]
    )
    names = [
        "intercept",
        "temp_anomaly",
        "below",
        "above",
        "temp_anomaly_x_below",
        "temp_anomaly_x_above",
    ]
    fit = _ols(X, y)
    se = _cluster_robust_se(X, fit["resid"], src["pair"].astype(str).to_numpy(), fit["xtx_inv"])
    dfd = max(int(src["pair"].nunique()) - 1, 1)
    n_pairs_band = {
        b: int(src.loc[src["suitability_band"].eq(b), "pair"].nunique()) for b in SUITABILITY_BANDS
    }
    n_rows_band = {b: int(src["suitability_band"].eq(b).sum()) for b in SUITABILITY_BANDS}
    rows: list[dict[str, Any]] = []
    for i, name in enumerate(names):
        coef = float(fit["beta"][i])
        sei = float(se[i])
        lo, hi = _ci95(coef, sei)
        tstat = coef / sei if sei > 0 else float("nan")
        rows.append(
            {
                "term": name,
                "coefficient": coef,
                "se_cluster": sei,
                "ci95_lo": lo,
                "ci95_hi": hi,
                "p_value": _t_pvalue(tstat, dfd),
                "n_rows": int(len(src)),
                "n_pairs": int(src["pair"].nunique()),
                "n_below": n_rows_band["below"],
                "n_in_band": n_rows_band["in_band"],
                "n_above": n_rows_band["above"],
                "n_pairs_below": n_pairs_band["below"],
                "n_pairs_in_band": n_pairs_band["in_band"],
                "n_pairs_above": n_pairs_band["above"],
            }
        )
    return pd.DataFrame(rows)


def leave_one_group_out_quadratic(
    panel: pd.DataFrame,
    group_col: str = "country",
    *,
    year_effects: str = "fe",
    extra_controls: Iterable[str] = (),
) -> pd.DataFrame:
    """Refit the quadratic GST term after dropping one country or variety group."""
    rows: list[dict[str, Any]] = []
    if panel.empty or group_col not in panel.columns:
        return pd.DataFrame(rows)
    labels = [str(v) for v in panel[group_col].dropna().astype(str).unique()]
    extras = tuple(extra_controls)
    for label in sorted(labels):
        sub = panel.loc[panel[group_col].astype(str).ne(label)]
        if "pair" not in sub.columns or int(sub["pair"].nunique()) < 8:
            continue
        coefs = _quadratic_coefficients(sub, year_effects=year_effects, extra_controls=extras)
        if not coefs:
            continue
        rows.append(
            {
                "dropped": label,
                "group_col": group_col,
                "n_rows": int(len(sub.dropna(subset=["rating_anomaly", "temp_anomaly"]))),
                "n_pairs": int(sub["pair"].nunique()) if "pair" in sub.columns else 0,
                "temp_linear": float(coefs.get("temp_anomaly", float("nan"))),
                "temp_quad": float(coefs.get("temp_sq", float("nan"))),
                "peak_temp_anomaly_c": peak_from_coefficients(coefs),
            }
        )
    return pd.DataFrame(rows)


def future_temperature_support(
    hist_train: pd.DataFrame,
    future_panel: pd.DataFrame,
    *,
    ssp: str = "",
) -> pd.DataFrame:
    """How far future GST sits beyond each pair's historical training range."""
    if hist_train.empty or future_panel.empty:
        return pd.DataFrame()
    train = hist_train.dropna(subset=["gs_mean_temp_c"]).copy()
    fut = future_panel.dropna(subset=["gs_mean_temp_c"]).copy()
    if "pair" not in train.columns or "pair" not in fut.columns:
        return pd.DataFrame()
    bounds = train.groupby("pair")["gs_mean_temp_c"].agg(["min", "max"]).rename(
        columns={"min": "hist_gst_min", "max": "hist_gst_max"}
    )
    fut = fut.merge(bounds, left_on="pair", right_index=True, how="left")
    gst = pd.to_numeric(fut["gs_mean_temp_c"], errors="coerce")
    lo = pd.to_numeric(fut["hist_gst_min"], errors="coerce")
    hi = pd.to_numeric(fut["hist_gst_max"], errors="coerce")
    beyond = gst - hi
    global_lo = float(train["gs_mean_temp_c"].min())
    global_hi = float(train["gs_mean_temp_c"].max())
    rows: list[dict[str, Any]] = []
    years = sorted({int(y) for y in pd.to_numeric(fut.get("year"), errors="coerce").dropna()}) or [None]
    for year in years:
        sub = fut if year is None else fut.loc[pd.to_numeric(fut["year"], errors="coerce").eq(year)]
        if sub.empty:
            continue
        g = pd.to_numeric(sub["gs_mean_temp_c"], errors="coerce")
        b = g - pd.to_numeric(sub["hist_gst_max"], errors="coerce")
        in_pair = (
            (g >= pd.to_numeric(sub["hist_gst_min"], errors="coerce"))
            & (g <= pd.to_numeric(sub["hist_gst_max"], errors="coerce"))
        )
        in_global = (g >= global_lo) & (g <= global_hi)
        rows.append(
            {
                "ssp": ssp or str(sub["ssp"].iloc[0] if "ssp" in sub.columns else ""),
                "year": int(year) if year is not None else None,
                "n_pairs": int(sub["pair"].nunique()),
                "share_in_pair_historical_range": float(in_pair.mean()),
                "share_beyond_hist_max_1c": float((b > 1.0).mean()),
                "share_beyond_hist_max_2c": float((b > 2.0).mean()),
                "share_in_pooled_training_gst": float(in_global.mean()),
                "median_gst_c": float(g.median()),
                "median_beyond_pair_max_c": float(b.median()),
                "training_gst_min": global_lo,
                "training_gst_max": global_hi,
            }
        )
    return pd.DataFrame(rows)


def future_multivariate_climate_support(
    hist_train: pd.DataFrame,
    future_panel: pd.DataFrame,
    *,
    ssp: str = "",
) -> pd.DataFrame:
    """Share of combinations whose future climate vector leaves historical support.

    Pair hyper-rectangles use growing-season temperature, precipitation, humidity
    and radiation. Mahalanobis distance uses pooled historical anomalies; the
    threshold is the historical 95th percentile.
    """
    if hist_train.empty or future_panel.empty or "pair" not in hist_train.columns:
        return pd.DataFrame()
    train = hist_train.copy()
    fut = future_panel.copy()
    usable_raw = [col for col, _ in MULTIVARIATE_CLIMATE_VARS if col in train.columns and col in fut.columns]
    if not usable_raw:
        return pd.DataFrame()
    bound_parts = []
    for col in usable_raw:
        stats = train.groupby("pair")[col].agg(["min", "max"])
        stats.columns = [f"hist_{col}_min", f"hist_{col}_max"]
        bound_parts.append(stats)
    bounds = pd.concat(bound_parts, axis=1)
    fut = fut.merge(bounds, left_on="pair", right_index=True, how="left")

    anom_cols = [c for c in MULTIVARIATE_ANOMALY_VARS if c in train.columns and c in fut.columns]
    mu = None
    cov_inv = None
    md_cut = float("nan")
    if len(anom_cols) >= 2:
        hist_x = train[anom_cols].apply(pd.to_numeric, errors="coerce").dropna()
        if len(hist_x) > len(anom_cols) + 2:
            mu = hist_x.mean().to_numpy(dtype=float)
            cov = np.cov(hist_x.to_numpy(dtype=float), rowvar=False)
            cov_inv = np.linalg.pinv(cov)
            d = hist_x.to_numpy(dtype=float) - mu
            hist_md = np.sqrt(np.maximum(np.sum(d @ cov_inv * d, axis=1), 0.0))
            md_cut = float(np.quantile(hist_md, 0.95))

    rows: list[dict[str, Any]] = []
    years = sorted({int(y) for y in pd.to_numeric(fut.get("year"), errors="coerce").dropna()}) or [None]
    for year in years:
        sub = fut if year is None else fut.loc[pd.to_numeric(fut["year"], errors="coerce").eq(year)]
        if sub.empty:
            continue
        outside_any = np.zeros(len(sub), dtype=bool)
        rec: dict[str, Any] = {
            "ssp": ssp or str(sub["ssp"].iloc[0] if "ssp" in sub.columns else ""),
            "year": int(year) if year is not None else None,
            "n_pairs": int(sub["pair"].nunique()) if "pair" in sub.columns else int(len(sub)),
        }
        for col, label in MULTIVARIATE_CLIMATE_VARS:
            if col not in usable_raw:
                continue
            x = pd.to_numeric(sub[col], errors="coerce")
            lo = pd.to_numeric(sub.get(f"hist_{col}_min"), errors="coerce")
            hi = pd.to_numeric(sub.get(f"hist_{col}_max"), errors="coerce")
            outside = (x < lo) | (x > hi)
            outside_any = outside_any | outside.fillna(False).to_numpy()
            rec[f"share_outside_{label}"] = float(outside.mean())
        rec["share_outside_any_climate_variable"] = float(outside_any.mean())
        rec["share_inside_multivariate_box"] = float(1.0 - outside_any.mean())
        if mu is not None and cov_inv is not None and anom_cols:
            fut_x = sub[anom_cols].apply(pd.to_numeric, errors="coerce")
            mask = fut_x.notna().all(axis=1).to_numpy()
            md = np.full(len(sub), np.nan)
            if mask.any():
                d = fut_x.loc[mask].to_numpy(dtype=float) - mu
                md[mask] = np.sqrt(np.maximum(np.sum(d @ cov_inv * d, axis=1), 0.0))
            rec["median_mahalanobis"] = float(np.nanmedian(md))
            rec["share_beyond_hist_mahalanobis_p95"] = float(np.nanmean(md > md_cut)) if np.isfinite(md_cut) else float("nan")
            rec["mahalanobis_p95_threshold"] = md_cut
        rows.append(rec)
    return pd.DataFrame(rows)


def monthly_extreme_climate_table(panel: pd.DataFrame) -> pd.DataFrame:
    """Monthly proxies for heat and dry conditions (not daily extremes)."""
    need = {"year", "pair"}
    if panel.empty or need - set(panel.columns):
        return pd.DataFrame()
    rows: list[dict[str, Any]] = []
    for year, grp in panel.groupby("year", sort=True):
        rec: dict[str, Any] = {
            "year": int(year),
            "n_pairs": int(grp["pair"].nunique()),
            "mean_hottest_month_c": float(pd.to_numeric(grp.get("gs_max_month_temp_c"), errors="coerce").mean()),
            "mean_driest_month_mm": float(pd.to_numeric(grp.get("gs_min_month_prec_mm"), errors="coerce").mean()),
            "share_pairs_month_ge_25c": float((pd.to_numeric(grp.get("gs_n_months_ge_25c"), errors="coerce") > 0).mean()),
            "share_pairs_month_ge_30c": float((pd.to_numeric(grp.get("gs_n_months_ge_30c"), errors="coerce") > 0).mean()),
        }
        if "prec_anomaly" in grp.columns:
            rec["share_low_precip_year"] = float((pd.to_numeric(grp["prec_anomaly"], errors="coerce") < 0).mean())
        rows.append(rec)
    return pd.DataFrame(rows)


ROLLING_FOLDS: tuple[tuple[int, int], ...] = (
    (2011, 2013),
    (2014, 2016),
    (2017, 2020),
)


def rolling_hindcasts(
    panel: pd.DataFrame,
    *,
    folds: Iterable[tuple[int, int]] = ROLLING_FOLDS,
) -> pd.DataFrame:
    """Refit before each eval window and score pair-year mean ratings."""
    parts: list[pd.DataFrame] = []
    for start, end in folds:
        result = fit_within_climate_response(panel, train_before=int(start), min_rows=20, n_boot=0)
        pred = predict_pair_year_baselines(
            panel,
            result,
            eval_years=range(int(start), int(end) + 1),
            train_before=int(start),
        )
        metrics = summarize_holdout_methods(pred, common_support=False)
        if metrics.empty:
            continue
        metrics = metrics.copy()
        metrics["train_before"] = int(start)
        metrics["eval_start"] = int(start)
        metrics["eval_end"] = int(end)
        parts.append(metrics)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def window_source_counts(panel: pd.DataFrame) -> pd.DataFrame:
    """How many pairs use Jones cultivars vs mapped blends vs envelopes."""
    if panel.empty or "variety" not in panel.columns:
        return pd.DataFrame()
    src = panel.drop_duplicates("pair") if "pair" in panel.columns else panel.copy()
    if "window_source" not in src.columns:
        src = src.copy()
        src["window_source"] = "unknown"
    if "is_blend" not in src.columns:
        src = src.copy()
        src["is_blend"] = src["variety"].map(is_blend_variety)
    rows: list[dict[str, Any]] = []
    for (source, blend), grp in src.groupby(["window_source", "is_blend"], dropna=False):
        rows.append(
            {
                "window_source": source,
                "is_blend": bool(blend),
                "n_pairs": int(grp["pair"].nunique()) if "pair" in grp.columns else int(len(grp)),
                "n_varieties": int(grp["variety"].nunique()) if "variety" in grp.columns else 0,
            }
        )
    return pd.DataFrame(rows)


def yearly_suitability_shares(panel: pd.DataFrame) -> pd.DataFrame:
    """Review-weighted share of pair-years below, in, or above the variety window."""
    cols = ["year", "below", "in_band", "above", "n_pair_years", "n_reviews"]
    if panel.empty or "suitability_band" not in panel.columns:
        return pd.DataFrame(columns=cols)
    src = panel.dropna(subset=["suitability_band", "year"]).copy()
    if src.empty:
        return pd.DataFrame(columns=cols)
    src["_w"] = pd.to_numeric(src.get("n_reviews"), errors="coerce").fillna(1.0).astype(float)
    rows: list[dict[str, Any]] = []
    for year, grp in src.groupby("year", sort=True):
        total = float(grp["_w"].sum())
        row: dict[str, Any] = {
            "year": int(year),
            "n_pair_years": int(len(grp)),
            "n_reviews": int(total),
            "named_window_share": float(grp["named_window"].mean()) if "named_window" in grp.columns else float("nan"),
        }
        for band in SUITABILITY_BANDS:
            row[band] = float(grp.loc[grp["suitability_band"].eq(band), "_w"].sum() / total) if total > 0 else float("nan")
        rows.append(row)
    return pd.DataFrame(rows)


def temperature_response_bins(panel: pd.DataFrame, *, n_bins: int = 8) -> pd.DataFrame:
    """Nonparametric rating-anomaly vs GST (absolute and anomaly)."""
    sub = panel.dropna(subset=["rating_anomaly", "gs_mean_temp_c"]).copy()
    if len(sub) < n_bins:
        return pd.DataFrame(columns=["gst_mid", "rating_anomaly_mean", "n", "temp_anomaly_mid"])
    try:
        sub["gst_bin"] = pd.qcut(sub["gs_mean_temp_c"], q=n_bins, duplicates="drop")
    except ValueError:
        return pd.DataFrame(columns=["gst_mid", "rating_anomaly_mean", "n", "temp_anomaly_mid"])
    rows: list[dict[str, Any]] = []
    for interval, grp in sub.groupby("gst_bin", observed=True, sort=True):
        left = float(interval.left)
        right = float(interval.right)
        rows.append(
            {
                "gst_mid": 0.5 * (left + right),
                "gst_lo": left,
                "gst_hi": right,
                "rating_anomaly_mean": float(grp["rating_anomaly"].mean()),
                "rating_mean": float(grp["rating_mean"].mean()) if "rating_mean" in grp else float("nan"),
                "temp_anomaly_mid": float(pd.to_numeric(grp.get("temp_anomaly"), errors="coerce").mean()),
                "n": int(len(grp)),
            }
        )
    return pd.DataFrame(rows)


def historical_attribution(
    panel: pd.DataFrame,
    result: ClimateResponseResult,
) -> pd.DataFrame:
    """Climate-associated rating anomaly: observed climate vs pair-mean (baseline) climate.

    Counterfactual climate is each pair's own baseline GST/precip/humidity/radiation,
    so anomalies are zero and the climate contribution is X_climate @ beta.
    Phrase results as *associated with*, not causal, unless a fuller design is used.
    """
    if panel.empty or not result.coefficients:
        return pd.DataFrame(columns=["year", "observed_rating_anomaly", "climate_associated_anomaly", "n_pairs"])
    coef = result.coefficients
    rows: list[dict[str, Any]] = []
    for year, grp in panel.groupby("year", sort=True):
        g = grp.dropna(subset=["rating_anomaly", "temp_anomaly"])
        if g.empty:
            continue
        temp = g["temp_anomaly"].to_numpy(dtype=float)
        contrib = coef.get("temp_anomaly", 0.0) * temp + coef.get("temp_sq", 0.0) * (temp ** 2)
        if "prec_anomaly" in g.columns:
            contrib = contrib + coef.get("prec_anomaly", 0.0) * pd.to_numeric(g["prec_anomaly"], errors="coerce").fillna(0.0).to_numpy()
        if "huss_anomaly" in g.columns:
            contrib = contrib + coef.get("huss_anomaly", 0.0) * pd.to_numeric(g["huss_anomaly"], errors="coerce").fillna(0.0).to_numpy()
        if "rsds_anomaly" in g.columns:
            contrib = contrib + coef.get("rsds_anomaly", 0.0) * pd.to_numeric(g["rsds_anomaly"], errors="coerce").fillna(0.0).to_numpy()
        if "prec_anomaly" in g.columns and coef.get("temp_x_prec"):
            prec = pd.to_numeric(g["prec_anomaly"], errors="coerce").fillna(0.0).to_numpy()
            contrib = contrib + coef.get("temp_x_prec", 0.0) * temp * prec
        rows.append(
            {
                "year": int(year),
                "observed_rating_anomaly": float(g["rating_anomaly"].mean()),
                "climate_associated_anomaly": float(np.mean(contrib)),
                "n_pairs": int(g["pair"].nunique()),
            }
        )
    return pd.DataFrame(rows)


TERM_META: dict[str, tuple[str, str]] = {
    "temp_anomaly": ("GS temperature", "°C"),
    "temp_sq": ("GS temperature squared", "°C²"),
    "prec_anomaly": ("GS precipitation", "mm"),
    "huss_anomaly": ("GS humidity", "kg/kg"),
    "rsds_anomaly": ("GS solar radiation", "W/m²"),
    "price_anomaly": ("Price", "USD"),
    "winery_anomaly": ("Winery count", "wineries"),
    "year_c": ("Non-climate year trend", "year"),
    "log_price_anomaly": ("Log price (control)", "log USD"),
    "temp_x_prec": ("Temperature × precipitation", "°C·mm"),
    "hot_month_anomaly": ("Hottest GS month", "°C"),
    "dry_month_anomaly": ("Driest GS month", "mm"),
}

# Climate + time are reported historical drivers. Price and winery count stay in
# the regression as controls only and are not treated as quality factors.
DRIVER_BLOCKS: dict[str, tuple[str, ...]] = {
    "temperature": ("temp_anomaly", "temp_sq"),
    "precipitation": ("prec_anomaly",),
    "humidity": ("huss_anomaly",),
    "radiation": ("rsds_anomaly",),
    "temp_precip": ("temp_x_prec",),
    "year_trend": ("year_c",),
}
CONTROL_TERMS: frozenset[str] = frozenset(
    {"price_anomaly", "winery_anomaly", "log_price_anomaly", "log_price"}
)
CONTROL_BLOCKS: dict[str, tuple[str, ...]] = {
    "price": ("price_anomaly",),
    "winery": ("winery_anomaly",),
}

BLOCK_LABELS: dict[str, str] = {
    "temperature": "GS temperature",
    "precipitation": "GS precipitation",
    "humidity": "GS humidity",
    "radiation": "GS solar radiation",
    "year_trend": "Non-climate year trend",
    "temp_precip": "Temperature × precipitation",
    "year_fe": "Vintage-year fixed effects",
    "composition": "Sample composition",
    "residual": "Residual",
}


def coefficient_table(result: ClimateResponseResult) -> pd.DataFrame:
    """Term-level effects in native units and per 1 SD of the predictor."""
    fit = result.fit_frame
    y = pd.to_numeric(fit.get("rating_anomaly"), errors="coerce") if not fit.empty else pd.Series(dtype=float)
    y_sd = float(y.std(ddof=1)) if len(y.dropna()) > 1 else float("nan")
    dfd = max(int(result.n_rows) - len(result.coefficients), 1)
    rows: list[dict[str, Any]] = []
    for name, coef in result.coefficients.items():
        if name == "intercept" or _is_year_dummy(name):
            continue
        if name in CONTROL_TERMS:
            continue
        se = float(result.std_errors.get(name, float("nan")))
        se_ols = float(result.ols_std_errors.get(name, float("nan")))
        tstat = coef / se if se and np.isfinite(se) and se > 0 else float("nan")
        x = pd.to_numeric(fit[name], errors="coerce") if name in fit.columns else pd.Series(dtype=float)
        x_sd = float(x.std(ddof=1)) if len(x.dropna()) > 1 else float("nan")
        label, unit = TERM_META.get(name, (name, ""))
        lo, hi = _ci95(float(coef), se)
        cluster_df = max(int(result.n_clusters) - 1, 1) if result.n_clusters else dfd
        rows.append(
            {
                "term": name,
                "label": label,
                "unit": unit,
                "coefficient": float(coef),
                "se": se,
                "se_ols": se_ols,
                "ci95_lo": lo,
                "ci95_hi": hi,
                "t_stat": float(tstat) if np.isfinite(tstat) else float("nan"),
                "p_value": _t_pvalue(tstat, cluster_df),
                "sd_x": x_sd,
                "effect_per_sd": float(coef * x_sd) if np.isfinite(x_sd) else float("nan"),
                "effect_per_sd_lo": float(lo * x_sd) if np.isfinite(x_sd) else float("nan"),
                "effect_per_sd_hi": float(hi * x_sd) if np.isfinite(x_sd) else float("nan"),
                "std_beta": float(coef * x_sd / y_sd) if np.isfinite(x_sd) and y_sd and y_sd > 0 else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def unique_r2_blocks(result: ClimateResponseResult) -> pd.DataFrame:
    """Leave-one-block-out ΔR² on the within-pair rating anomaly."""
    fit = result.fit_frame
    if fit.empty or "rating_anomaly" not in fit.columns:
        return pd.DataFrame()
    y = fit["rating_anomaly"].to_numpy(dtype=float)
    extras = tuple(result.extra_controls or ())
    X_full, names = _design_matrix(
        fit, quadratic=True, year_effects=result.year_effects or "fe", extra_controls=extras
    )
    full = _ols(X_full, y)
    rows: list[dict[str, Any]] = []
    blocks = dict(DRIVER_BLOCKS)
    if str(result.year_effects or "fe").strip().lower() == "fe":
        blocks.pop("year_trend", None)
        year_names = tuple(n for n in names if _is_year_dummy(n))
        if year_names:
            blocks["year_fe"] = year_names
    for block, terms in blocks.items():
        drop = {t for t in terms if t in names}
        if not drop:
            continue
        keep_idx = [i for i, n in enumerate(names) if n not in drop]
        reduced = _ols(X_full[:, keep_idx], y)
        delta = float(full["r2"] - reduced["r2"])
        dfn = len(drop)
        dfd = max(full["n"] - full["k"], 1)
        f_stat = (delta / dfn) / ((1.0 - full["r2"]) / dfd) if (1.0 - full["r2"]) > 0 else float("nan")
        rows.append(
            {
                "block": block,
                "label": BLOCK_LABELS.get(block, block),
                "n_terms": dfn,
                "r2_full": float(full["r2"]),
                "r2_reduced": float(reduced["r2"]),
                "delta_r2": delta,
                "f_stat": float(f_stat) if np.isfinite(f_stat) else float("nan"),
                "p_value": _f_pvalue(float(f_stat), dfn, dfd) if np.isfinite(f_stat) else None,
            }
        )
    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values("delta_r2", ascending=False).reset_index(drop=True)
    return out


PCA_BEFORE_YEAR = 2022
PCA_TERMS: tuple[str, ...] = (
    "temp_anomaly",
    "temp_sq",
    "prec_anomaly",
    "huss_anomaly",
    "rsds_anomaly",
    "year_c",
)


def _prepare_pca_frame(panel: pd.DataFrame, *, before_year: int = PCA_BEFORE_YEAR) -> pd.DataFrame:
    out = panel.loc[pd.to_numeric(panel.get("year"), errors="coerce") < int(before_year)].copy()
    if out.empty:
        return out
    temp = pd.to_numeric(out.get("temp_anomaly"), errors="coerce")
    out["temp_sq"] = temp.fillna(0.0) ** 2
    year = pd.to_numeric(out.get("year"), errors="coerce")
    out["year_c"] = year - float(year.mean())
    return out


def _correlation_pca(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Correlation-matrix PCA via SVD. Returns eigenvalues, eigenvectors (p×k), scores (n×k)."""
    n = max(X.shape[0], 2)
    _, s, vt = np.linalg.svd(X, full_matrices=False)
    eig = (s ** 2) / float(n - 1)
    evec = vt.T
    scores = X @ evec
    return eig, evec, scores


def _flip_pc_signs(evec: np.ndarray, terms: list[str], scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Orient each PC so the year-trend loading (else the largest loading) is positive."""
    prefer = terms.index("year_c") if "year_c" in terms else int(np.argmax(np.abs(evec[:, 0])))
    out_v = evec.copy()
    out_s = scores.copy()
    for j in range(out_v.shape[1]):
        idx = prefer if abs(out_v[prefer, j]) >= 0.05 * np.max(np.abs(out_v[:, j])) else int(np.argmax(np.abs(out_v[:, j])))
        if out_v[idx, j] < 0:
            out_v[:, j] *= -1.0
            out_s[:, j] *= -1.0
    return out_v, out_s


def quality_driver_pca(
    panel: pd.DataFrame,
    *,
    before_year: int = PCA_BEFORE_YEAR,
    early: tuple[int, int] | None = None,
    late: tuple[int, int] | None = None,
) -> dict[str, pd.DataFrame]:
    """PCA of standardized quality drivers on vintages strictly before ``before_year``.

    Components are built from climate anomalies and calendar year, not price or
    winery counts. Rating is the outcome: PC correlations and the early-to-late
    change projected onto each component.
    """
    empty = {
        "variance": pd.DataFrame(),
        "loadings": pd.DataFrame(),
        "joint_loadings": pd.DataFrame(),
        "rating_association": pd.DataFrame(),
        "yearly_scores": pd.DataFrame(),
        "change_projection": pd.DataFrame(),
        "meta": pd.DataFrame(),
    }
    src = _prepare_pca_frame(panel, before_year=before_year)
    src = src.dropna(subset=["rating_anomaly"])
    terms = [t for t in PCA_TERMS if t in src.columns]
    if src.empty or len(terms) < 2:
        return empty
    mat = src[terms].apply(pd.to_numeric, errors="coerce")
    keep = mat.notna().all(axis=1) & np.isfinite(pd.to_numeric(src["rating_anomaly"], errors="coerce"))
    src = src.loc[keep]
    mat = mat.loc[keep]
    if len(src) < 10:
        return empty
    usable = [t for t in terms if float(mat[t].std(ddof=1) or 0.0) > 1e-12]
    if len(usable) < 2:
        return empty
    X = mat[usable].to_numpy(dtype=float)
    mu = X.mean(axis=0)
    sd = X.std(axis=0, ddof=1)
    sd = np.where(sd < 1e-12, 1.0, sd)
    Z = (X - mu) / sd
    y = pd.to_numeric(src["rating_anomaly"], errors="coerce").to_numpy(dtype=float)
    eig, evec, scores = _correlation_pca(Z)
    evec, scores = _flip_pc_signs(evec, usable, scores)
    k = evec.shape[1]
    share = eig / float(eig.sum()) if float(eig.sum()) > 0 else np.zeros_like(eig)
    variance = pd.DataFrame(
        {
            "pc": [f"PC{i + 1}" for i in range(k)],
            "eigenvalue": eig,
            "variance_share": share,
            "cumulative": np.cumsum(share),
        }
    )
    loadings = pd.DataFrame(evec, index=usable, columns=[f"PC{i + 1}" for i in range(k)]).reset_index(names="term")
    loadings["label"] = loadings["term"].map(lambda t: TERM_META.get(t, (t, ""))[0])

    y_c = y - float(y.mean())
    assoc_rows: list[dict[str, Any]] = []
    betas: list[float] = []
    for i in range(k):
        s = scores[:, i]
        s_c = s - float(s.mean())
        denom = float(np.dot(s_c, s_c))
        var_s = float(np.var(s, ddof=1))
        var_y = float(np.var(y, ddof=1))
        r = float(np.corrcoef(y, s)[0, 1]) if var_s > 0 and var_y > 0 else float("nan")
        beta = float(np.dot(s_c, y_c) / denom) if denom > 0 else float("nan")
        betas.append(beta)
        tstat = float("nan")
        if denom > 0 and len(y) > 2:
            resid = y_c - beta * s_c
            sigma2 = float(np.dot(resid, resid) / max(len(y) - 2, 1))
            se = float(np.sqrt(sigma2 / denom)) if denom > 0 else float("nan")
            tstat = beta / se if se and se > 0 else float("nan")
        top = int(np.argmax(np.abs(evec[:, i])))
        assoc_rows.append(
            {
                "pc": f"PC{i + 1}",
                "correlation": r,
                "r2": float(r ** 2) if np.isfinite(r) else float("nan"),
                "beta": beta,
                "p_value": _t_pvalue(tstat, max(len(y) - 2, 1)),
                "dominant_term": usable[top],
                "dominant_loading": float(evec[top, i]),
            }
        )
    rating_association = pd.DataFrame(assoc_rows)

    joint_terms = ["rating_anomaly", *usable]
    joint_mat = np.column_stack([y, X])
    j_mu = joint_mat.mean(axis=0)
    j_sd = joint_mat.std(axis=0, ddof=1)
    j_sd = np.where(j_sd < 1e-12, 1.0, j_sd)
    j_eig, j_evec, j_scores = _correlation_pca((joint_mat - j_mu) / j_sd)
    j_evec, _ = _flip_pc_signs(j_evec, joint_terms, j_scores)
    joint_loadings = pd.DataFrame(
        j_evec, index=joint_terms, columns=[f"PC{i + 1}" for i in range(j_evec.shape[1])]
    ).reset_index(names="term")
    joint_loadings["label"] = joint_loadings["term"].map(
        lambda t: "Rating anomaly" if t == "rating_anomaly" else TERM_META.get(t, (t, ""))[0]
    )

    scored = src.copy()
    for i in range(min(3, k)):
        scored[f"PC{i + 1}"] = scores[:, i]
    yearly_rows: list[dict[str, Any]] = []
    wcol = pd.to_numeric(scored.get("n_reviews"), errors="coerce").fillna(1.0)
    for year, grp in scored.groupby("year", sort=True):
        ww = wcol.loc[grp.index].to_numpy(dtype=float)
        if float(ww.sum()) <= 0:
            ww = np.ones(len(grp), dtype=float)
        rec: dict[str, Any] = {
            "year": int(year),
            "n_rows": int(len(grp)),
            "rating_anomaly": float(np.average(pd.to_numeric(grp["rating_anomaly"], errors="coerce"), weights=ww)),
        }
        for i in range(min(3, k)):
            rec[f"PC{i + 1}"] = float(np.average(grp[f"PC{i + 1}"], weights=ww))
        yearly_rows.append(rec)
    yearly_scores = pd.DataFrame(yearly_rows)

    years = pd.to_numeric(src["year"], errors="coerce")
    y_min, y_max = int(years.min()), int(years.max())
    if early is None:
        early = (y_min, min(y_min + 4, y_max))
    if late is None:
        late = (max(y_max - 4, y_min), y_max)
    e_mask = years.between(early[0], early[1]).to_numpy()
    l_mask = years.between(late[0], late[1]).to_numpy()
    change_rows: list[dict[str, Any]] = []
    if e_mask.any() and l_mask.any():
        delta_z = Z[l_mask].mean(axis=0) - Z[e_mask].mean(axis=0)
        delta_scores = delta_z @ evec
        delta_rating = float(y[l_mask].mean() - y[e_mask].mean())
        explained = 0.0
        for i in range(k):
            pts = float(betas[i] * delta_scores[i]) if np.isfinite(betas[i]) else float("nan")
            if np.isfinite(pts):
                explained += pts
            top = int(np.argmax(np.abs(evec[:, i])))
            change_rows.append(
                {
                    "pc": f"PC{i + 1}",
                    "label": f"PC{i + 1} ({TERM_META.get(usable[top], (usable[top], ''))[0]})",
                    "delta_score": float(delta_scores[i]),
                    "rating_points": pts,
                    "early": f"{early[0]}-{early[1]}",
                    "late": f"{late[0]}-{late[1]}",
                }
            )
        change_rows.append(
            {
                "pc": "residual",
                "label": "Residual (not in PCs)",
                "delta_score": float("nan"),
                "rating_points": float(delta_rating - explained),
                "early": f"{early[0]}-{early[1]}",
                "late": f"{late[0]}-{late[1]}",
            }
        )
    change_projection = pd.DataFrame(change_rows)
    meta = pd.DataFrame(
        [
            {
                "n_rows": int(len(src)),
                "n_pairs": int(src["pair"].nunique()) if "pair" in src.columns else int(len(src)),
                "year_min": y_min,
                "year_max": y_max,
                "before_year": int(before_year),
                "early": f"{early[0]}-{early[1]}",
                "late": f"{late[0]}-{late[1]}",
            }
        ]
    )
    return {
        "variance": variance,
        "loadings": loadings,
        "joint_loadings": joint_loadings,
        "rating_association": rating_association,
        "yearly_scores": yearly_scores,
        "change_projection": change_projection,
        "meta": meta,
    }


def _prepare_contribution_frame(panel: pd.DataFrame, result: ClimateResponseResult) -> pd.DataFrame:
    out = panel.dropna(subset=["rating_anomaly"]).copy()
    if out.empty:
        return out
    center = result.year_center if result.year_center is not None else float(out["year"].mean())
    out["temp_sq"] = pd.to_numeric(out.get("temp_anomaly"), errors="coerce").fillna(0.0) ** 2
    out["year_c"] = out["year"] - float(center)
    return out


def pair_year_factor_contributions(panel: pd.DataFrame, result: ClimateResponseResult) -> pd.DataFrame:
    """Point contribution of each factor block to the within-pair rating anomaly."""
    out = _prepare_contribution_frame(panel, result)
    if out.empty or not result.coefficients:
        return pd.DataFrame()
    coef = result.coefficients
    temp = pd.to_numeric(out.get("temp_anomaly"), errors="coerce").fillna(0.0)
    out["contrib_temperature"] = coef.get("temp_anomaly", 0.0) * temp + coef.get("temp_sq", 0.0) * (temp ** 2)
    out["contrib_precipitation"] = coef.get("prec_anomaly", 0.0) * pd.to_numeric(
        out.get("prec_anomaly"), errors="coerce"
    ).fillna(0.0)
    out["contrib_humidity"] = coef.get("huss_anomaly", 0.0) * pd.to_numeric(
        out.get("huss_anomaly"), errors="coerce"
    ).fillna(0.0)
    out["contrib_radiation"] = coef.get("rsds_anomaly", 0.0) * pd.to_numeric(
        out.get("rsds_anomaly"), errors="coerce"
    ).fillna(0.0)
    prec = pd.to_numeric(out.get("prec_anomaly"), errors="coerce").fillna(0.0)
    out["contrib_temp_precip"] = coef.get("temp_x_prec", 0.0) * temp * prec
    out["contrib_price"] = coef.get("price_anomaly", 0.0) * pd.to_numeric(
        out.get("price_anomaly"), errors="coerce"
    ).fillna(0.0)
    out["contrib_winery"] = coef.get("winery_anomaly", 0.0) * pd.to_numeric(
        out.get("winery_anomaly"), errors="coerce"
    ).fillna(0.0)
    out["contrib_year_trend"] = coef.get("year_c", 0.0) * pd.to_numeric(out.get("year_c"), errors="coerce").fillna(0.0)
    year_fe = np.zeros(len(out), dtype=float)
    years = pd.to_numeric(out.get("year"), errors="coerce")
    for name, value in coef.items():
        if not _is_year_dummy(name):
            continue
        year_fe = year_fe + float(value) * (years == int(name[5:])).to_numpy(dtype=float)
    out["contrib_year_fe"] = year_fe
    climate_cols = [
        "contrib_temperature",
        "contrib_precipitation",
        "contrib_humidity",
        "contrib_radiation",
        "contrib_temp_precip",
    ]
    out["contrib_climate"] = out[climate_cols].sum(axis=1)
    # Price and winery remain as controls; fold them into residual so they
    # are not reported as historical quality factors. Vintage-year FE are
    # reported separately and are not extrapolated to holdout or SSP years.
    out["contrib_residual"] = (
        out["rating_anomaly"]
        - out[climate_cols].sum(axis=1)
        - out["contrib_year_trend"]
        - out["contrib_year_fe"]
    )
    return out.reset_index(drop=True)


def yearly_factor_contributions(
    contributions: pd.DataFrame,
    *,
    weights: pd.Series | None = None,
) -> pd.DataFrame:
    """Fixed-weight yearly mean of factor contributions (composition held fixed)."""
    cols = [
        "contrib_temperature",
        "contrib_precipitation",
        "contrib_humidity",
        "contrib_radiation",
        "contrib_temp_precip",
        "contrib_year_trend",
        "contrib_year_fe",
        "contrib_climate",
        "contrib_residual",
        "rating_anomaly",
    ]
    if contributions.empty:
        return pd.DataFrame(columns=["year", *cols, "n_pairs"])
    w = weights
    rows: list[dict[str, Any]] = []
    for year, grp in contributions.groupby("year", sort=True):
        g = grp.drop_duplicates("pair") if "pair" in grp.columns else grp
        rec: dict[str, Any] = {"year": int(year), "n_pairs": int(g["pair"].nunique()) if "pair" in g.columns else int(len(g))}
        if w is not None and "pair" in g.columns:
            ww = w.reindex(g["pair"]).fillna(0.0).to_numpy(dtype=float)
            if ww.sum() <= 0:
                ww = np.ones(len(g), dtype=float)
            ww = ww / ww.sum()
        else:
            ww = np.ones(len(g), dtype=float) / max(len(g), 1)
        for col in cols:
            if col not in g.columns:
                rec[col] = float("nan")
                continue
            rec[col] = float(np.average(pd.to_numeric(g[col], errors="coerce").fillna(0.0), weights=ww))
        rows.append(rec)
    return pd.DataFrame(rows)


def early_late_factor_change(
    yearly: pd.DataFrame,
    index: pd.DataFrame,
    *,
    early: tuple[int, int],
    late: tuple[int, int],
) -> pd.DataFrame:
    """Early-to-late change in each historical driver, plus composition."""

    def _delta(frame: pd.DataFrame, col: str) -> float:
        if frame.empty or col not in frame.columns or "year" not in frame.columns:
            return float("nan")
        e = frame.loc[frame["year"].between(early[0], early[1]), col]
        l = frame.loc[frame["year"].between(late[0], late[1]), col]
        if e.empty or l.empty:
            return float("nan")
        return float(l.mean() - e.mean())

    composition = float("nan")
    if not index.empty and {"raw_mean_rating", "adjusted_rating"} <= set(index.columns):
        raw = _delta(index, "raw_mean_rating")
        adj = _delta(index, "adjusted_rating")
        if np.isfinite(raw) and np.isfinite(adj):
            composition = raw - adj
    mapping = [
        ("composition", composition),
        ("temperature", _delta(yearly, "contrib_temperature")),
        ("precipitation", _delta(yearly, "contrib_precipitation")),
        ("humidity", _delta(yearly, "contrib_humidity")),
        ("radiation", _delta(yearly, "contrib_radiation")),
        ("temp_precip", _delta(yearly, "contrib_temp_precip")),
        ("year_trend", _delta(yearly, "contrib_year_trend")),
        ("year_fe", _delta(yearly, "contrib_year_fe")),
        ("residual", _delta(yearly, "contrib_residual")),
    ]
    rows = [
        {
            "block": key,
            "label": BLOCK_LABELS.get(key, key),
            "delta_points": val,
        }
        for key, val in mapping
        if np.isfinite(val)
    ]
    return pd.DataFrame(rows)


def error_metrics(
    predicted: Iterable[float],
    observed: Iterable[float],
    *,
    interval_lo: Iterable[float] | None = None,
    interval_hi: Iterable[float] | None = None,
    within_points: tuple[float, ...] = (1.0, 2.0),
) -> dict[str, float | int | None]:
    """MAE, RMSE, bias, Pearson r, and interval coverage."""
    pred = np.asarray(list(predicted), dtype=float)
    obs = np.asarray(list(observed), dtype=float)
    mask = np.isfinite(pred) & np.isfinite(obs)
    pred, obs = pred[mask], obs[mask]
    n = int(pred.size)
    if n == 0:
        out: dict[str, float | int | None] = {
            "n": 0,
            "mae": None,
            "rmse": None,
            "bias": None,
            "pearson_r": None,
        }
        for w in within_points:
            out[f"within_{str(w).replace('.', '_')}_pt"] = None
        out["interval_coverage"] = None
        return out
    err = pred - obs
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    bias = float(np.mean(err))
    if n >= 3 and float(np.std(pred)) > 0 and float(np.std(obs)) > 0:
        pearson = float(np.corrcoef(pred, obs)[0, 1])
    else:
        pearson = None
    out = {
        "n": n,
        "mae": mae,
        "rmse": rmse,
        "bias": bias,
        "pearson_r": pearson,
    }
    for w in within_points:
        key = f"within_{str(w).replace('.', '_')}_pt"
        out[key] = float(np.mean(np.abs(err) <= w))
    if interval_lo is not None and interval_hi is not None:
        lo = np.asarray(list(interval_lo), dtype=float)[mask]
        hi = np.asarray(list(interval_hi), dtype=float)[mask]
        inside = (obs >= lo) & (obs <= hi) & np.isfinite(lo) & np.isfinite(hi)
        out["interval_coverage"] = float(np.mean(inside)) if inside.size else None
    else:
        out["interval_coverage"] = None
    return out


def predict_pair_year_baselines(
    panel: pd.DataFrame,
    result: ClimateResponseResult,
    *,
    eval_years: Iterable[int] = HOLDOUT_YEARS,
    train_before: int = DEFAULT_TRAIN_BEFORE_YEAR,
) -> pd.DataFrame:
    """Holdout predictions: historical pair mean, climate OLS, climate quadratic."""
    years = [int(y) for y in eval_years]
    if panel.empty:
        return pd.DataFrame()
    train = panel.loc[panel["year"] < int(train_before)]
    eval_df = panel.loc[panel["year"].isin(years)].copy()
    if eval_df.empty:
        return eval_df
    pair_mean = train.groupby("pair")["rating_mean"].mean()
    eval_df["pred_hist_mean"] = eval_df["pair"].map(pair_mean)
    coef = result.coefficients or {}
    temp = pd.to_numeric(eval_df.get("temp_anomaly"), errors="coerce").fillna(0.0)
    prec = pd.to_numeric(eval_df.get("prec_anomaly"), errors="coerce").fillna(0.0)
    huss = pd.to_numeric(eval_df.get("huss_anomaly"), errors="coerce").fillna(0.0)
    rsds = pd.to_numeric(eval_df.get("rsds_anomaly"), errors="coerce").fillna(0.0)
    price = pd.to_numeric(eval_df.get("price_anomaly"), errors="coerce").fillna(0.0)
    climate_lin = (
        result.temp_linear * temp
        + coef.get("prec_anomaly", 0.0) * prec
        + coef.get("huss_anomaly", 0.0) * huss
        + coef.get("rsds_anomaly", 0.0) * rsds
        + coef.get("price_anomaly", 0.0) * price
    )
    climate_quad = (
        coef.get("temp_anomaly", 0.0) * temp
        + coef.get("temp_sq", 0.0) * (temp ** 2)
        + coef.get("prec_anomaly", 0.0) * prec
        + coef.get("huss_anomaly", 0.0) * huss
        + coef.get("rsds_anomaly", 0.0) * rsds
        + coef.get("price_anomaly", 0.0) * price
    )
    eval_df["pred_climate_linear"] = eval_df["pair_rating_mean"] + climate_lin
    eval_df["pred_climate_quad"] = eval_df["pair_rating_mean"] + climate_quad
    sigma = float(np.sqrt(result.fit_frame["rating_anomaly"].var(ddof=1))) if not result.fit_frame.empty else 2.0
    eval_df["pred_climate_quad_lo"] = eval_df["pred_climate_quad"] - 1.96 * sigma
    eval_df["pred_climate_quad_hi"] = eval_df["pred_climate_quad"] + 1.96 * sigma
    return eval_df.reset_index(drop=True)


def merge_llm_holdout(
    predictions: pd.DataFrame,
    llm_detail: pd.DataFrame,
) -> pd.DataFrame:
    """Attach published ablation LLM columns onto pair-year holdout predictions."""
    if predictions.empty or llm_detail is None or llm_detail.empty:
        return predictions
    detail = llm_detail.copy()
    for col in ("country", "province", "variety"):
        if col in detail.columns:
            detail[col] = detail[col].fillna("").astype(str).str.strip()
    keep = [
        c
        for c in (
            "country",
            "province",
            "variety",
            "year",
            "observed_rating",
            "climate_ols",
            "llm_full_rag",
            "llm_no_warming_harmful_rag",
        )
        if c in detail.columns
    ]
    detail = detail[keep]
    merged = predictions.merge(detail, on=["country", "province", "variety", "year"], how="left")
    return merged


def summarize_holdout_methods(frame: pd.DataFrame, *, common_support: bool = True) -> pd.DataFrame:
    """Pooled error metrics for each available prediction column.

    All methods predict the pair-year mean rating. When common_support is True,
    MAE is computed on the intersection of rows that have every listed method.
    """
    methods = [
        ("hist_mean", "pred_hist_mean"),
        ("climate_linear", "pred_climate_linear"),
        ("climate_quad", "pred_climate_quad"),
        ("climate_ols_slice", "climate_ols"),
        ("llm_full_rag", "llm_full_rag"),
        ("llm_no_warming_harmful_rag", "llm_no_warming_harmful_rag"),
    ]
    rows: list[dict[str, Any]] = []
    obs_col = "rating_mean" if "rating_mean" in frame.columns else "observed_rating"
    present = [(name, col) for name, col in methods if col in frame.columns]
    work = frame
    if common_support and present:
        need = [obs_col] + [col for _, col in present]
        work = frame.dropna(subset=need)
    for name, col in present:
        sub = work.dropna(subset=[obs_col, col])
        if sub.empty:
            continue
        lo = sub["pred_climate_quad_lo"] if name == "climate_quad" and "pred_climate_quad_lo" in sub.columns else None
        hi = sub["pred_climate_quad_hi"] if name == "climate_quad" and "pred_climate_quad_hi" in sub.columns else None
        metrics = error_metrics(
            sub[col],
            sub[obs_col],
            interval_lo=lo,
            interval_hi=hi,
        )
        rows.append({"method": name, "common_support": bool(common_support), **metrics})
    return pd.DataFrame(rows)


def holdout_by_group(frame: pd.DataFrame, group_col: str, pred_col: str = "llm_full_rag") -> pd.DataFrame:
    """Holdout metrics by climate class, country, or variety."""
    if frame.empty or group_col not in frame.columns or pred_col not in frame.columns:
        return pd.DataFrame()
    obs_col = "rating_mean" if "rating_mean" in frame.columns else "observed_rating"
    rows: list[dict[str, Any]] = []
    for key, grp in frame.groupby(group_col, dropna=True):
        sub = grp.dropna(subset=[obs_col, pred_col])
        if sub.empty:
            continue
        metrics = error_metrics(sub[pred_col], sub[obs_col])
        rows.append({group_col: key, **metrics})
    return pd.DataFrame(rows)


def normalize_monthly_climate_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Lower-case geo keys so future CSVs use the same GS helpers as history."""
    if df.empty:
        return df
    out = df.copy()
    rename = {}
    for src, dst in (("Country", "country"), ("Province", "province"), ("Year", "year")):
        if src in out.columns and dst not in out.columns:
            rename[src] = dst
    if rename:
        out = out.rename(columns=rename)
    for col in ("country", "province"):
        if col in out.columns:
            out[col] = out[col].fillna("").astype(str).str.strip()
    if "year" in out.columns:
        out["year"] = pd.to_numeric(out["year"], errors="coerce")
        out = out.dropna(subset=["year"])
        out["year"] = out["year"].astype(int)
    month_cols = [c for c in out.columns if "_month" in str(c)]
    if {"country", "province", "year"} <= set(out.columns) and month_cols:
        return (
            out.groupby(["country", "province", "year"], sort=True)[month_cols]
            .mean(numeric_only=True)
            .reset_index()
        )
    return out.reset_index(drop=True)


def pair_baseline_table(panel: pd.DataFrame) -> pd.DataFrame:
    """One row per pair with the historical means used as the anomaly baseline."""
    cols = [
        "pair",
        "country",
        "province",
        "variety",
        "pair_rating_mean",
        "pair_temp_mean",
        "pair_prec_mean",
        "pair_rsds_mean",
        "pair_huss_mean",
        "pair_price_mean",
        "pair_winery_mean",
        "climate_class",
    ]
    keep = [c for c in cols if c in panel.columns]
    if panel.empty or "pair" not in panel.columns:
        return pd.DataFrame(columns=cols)
    return panel.drop_duplicates("pair")[keep].copy()


def future_pair_year_panel(
    hist_panel: pd.DataFrame,
    future_climate: pd.DataFrame,
    *,
    years: Iterable[int] | None = None,
    ssp: str = "",
) -> pd.DataFrame:
    """Pair-year climate panel for SSP years, anomalies vs historical pair means.

    Ratings are not observed. Climate uses the same GS helpers and pair
    baselines as the historical response, so one fitted map covers both eras.
    """
    pairs = pair_baseline_table(hist_panel)
    if pairs.empty:
        return pd.DataFrame()
    clim = normalize_monthly_climate_frame(future_climate)
    if years is not None and "year" in clim.columns:
        clim = clim.loc[clim["year"].isin({int(y) for y in years})]
    gs = aggregate_publication_gs_climate(growing_season_climate_lookup(clim))
    if gs.empty:
        return pd.DataFrame()
    out = pairs.merge(gs, on=["country", "province"], how="inner")
    if out.empty:
        return out
    out["ssp"] = str(ssp)
    out["n_reviews"] = 1
    out["rating_mean"] = np.nan
    out["temp_anomaly"] = pd.to_numeric(out["gs_mean_temp_c"], errors="coerce") - pd.to_numeric(
        out.get("pair_temp_mean"), errors="coerce"
    )
    out["prec_anomaly"] = pd.to_numeric(out.get("gs_total_prec_mm"), errors="coerce") - pd.to_numeric(
        out.get("pair_prec_mean"), errors="coerce"
    )
    out["rsds_anomaly"] = pd.to_numeric(out.get("gs_mean_rsds_wm2"), errors="coerce") - pd.to_numeric(
        out.get("pair_rsds_mean"), errors="coerce"
    )
    out["huss_anomaly"] = pd.to_numeric(out.get("gs_mean_huss_kgkg"), errors="coerce") - pd.to_numeric(
        out.get("pair_huss_mean"), errors="coerce"
    )
    out["temp_x_prec"] = out["temp_anomaly"] * out["prec_anomaly"]
    out["price_anomaly"] = 0.0
    out["winery_anomaly"] = 0.0
    out["rating_anomaly"] = np.nan
    return attach_variety_climate(out.reset_index(drop=True))


def apply_climate_response(
    panel: pd.DataFrame,
    result: ClimateResponseResult,
    *,
    include_year_trend: bool = False,
    freeze_year: int | None = None,
    terms: str = "climate",
    coefficients: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Score pair-years with the fitted observational climate–rating map.

    Default uses GST (linear + quadratic) plus precipitation, humidity and
    radiation. Vintage-year fixed effects are not applied to holdout or SSP
    years. This is an observational climate-response benchmark, not an
    independent validation of LLM forecasts. Pass terms='temperature' to
    isolate the GST quadratic as a temperature-response model.
    """
    out = panel.copy()
    coef = coefficients if coefficients is not None else result.coefficients
    if out.empty or not coef:
        out["pred_climate"] = np.nan
        return out
    temp = pd.to_numeric(out.get("temp_anomaly"), errors="coerce").fillna(0.0)
    climate = (
        float(coef.get("intercept", 0.0))
        + float(coef.get("temp_anomaly", 0.0)) * temp
        + float(coef.get("temp_sq", 0.0)) * (temp ** 2)
    )
    if str(terms).strip().lower() != "temperature":
        prec = pd.to_numeric(out.get("prec_anomaly"), errors="coerce").fillna(0.0)
        climate = (
            climate
            + float(coef.get("prec_anomaly", 0.0)) * prec
            + float(coef.get("huss_anomaly", 0.0)) * pd.to_numeric(out.get("huss_anomaly"), errors="coerce").fillna(0.0)
            + float(coef.get("rsds_anomaly", 0.0)) * pd.to_numeric(out.get("rsds_anomaly"), errors="coerce").fillna(0.0)
            + float(coef.get("temp_x_prec", 0.0)) * temp * prec
        )
    if include_year_trend:
        center = float(result.year_center) if result.year_center is not None else 0.0
        if freeze_year is not None:
            year_c = np.full(len(out), float(freeze_year) - center)
        else:
            year_c = pd.to_numeric(out.get("year"), errors="coerce").fillna(center).to_numpy(dtype=float) - center
        climate = climate + float(coef.get("year_c", 0.0)) * year_c
    out["pred_climate"] = pd.to_numeric(out.get("pair_rating_mean"), errors="coerce") + climate
    return out


def _ensure_pair_column(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    if out.empty:
        return out
    if {"country", "province", "variety"}.issubset(out.columns):
        out["pair"] = [
            pair_key(c, p, v) for c, p, v in zip(out["country"], out["province"], out["variety"])
        ]
    return out


def _restrict_panel_pairs(frame: pd.DataFrame, pairs: Iterable[str] | None) -> pd.DataFrame:
    if frame is None or frame.empty or pairs is None:
        return frame.copy() if frame is not None else pd.DataFrame()
    pair_set = {str(p) for p in pairs}
    src = _ensure_pair_column(frame)
    if "pair" not in src.columns:
        return src
    return src.loc[src["pair"].astype(str).isin(pair_set)].copy()


def _renormalize_pair_weights(weights: pd.Series | None, pairs: Iterable[str]) -> pd.Series:
    idx = pd.Index([str(p) for p in pairs], dtype=object)
    if weights is None:
        w = pd.Series(1.0, index=idx)
    else:
        w = weights.copy()
        w.index = w.index.astype(str)
        w = w.reindex(idx).fillna(0.0).astype(float)
    if float(w.sum()) <= 0:
        w = pd.Series(1.0, index=idx)
    return w / float(w.sum())


def comparison_pair_universe(
    hist_panel: pd.DataFrame,
    llm_predictions: pd.DataFrame,
    *,
    baseline_year: int,
) -> pd.Index:
    """Pairs with baseline-year observed ratings and at least one LLM prediction."""
    hist = apply_publication_display_keys(_ensure_pair_column(hist_panel))
    preds = _normalize_llm_prediction_frame(llm_predictions)
    if hist.empty or preds.empty or "year" not in hist.columns or "rating_mean" not in hist.columns:
        return pd.Index([], dtype=object)
    hist["year"] = pd.to_numeric(hist["year"], errors="coerce")
    base = hist.loc[hist["year"].eq(int(baseline_year))]
    observed = (
        base.dropna(subset=["rating_mean"])
        .drop_duplicates("pair")["pair"]
        .astype(str)
    )
    predicted = preds.drop_duplicates("pair")["pair"].astype(str)
    return pd.Index(sorted(set(observed).intersection(set(predicted))), dtype=object)


def bootstrap_benchmark_change_to_year(
    result: ClimateResponseResult,
    hist_panel: pd.DataFrame,
    future_panels: dict[str, pd.DataFrame],
    draws: pd.DataFrame,
    *,
    target_year: int = 2080,
    weights: pd.Series | None = None,
    terms: str = "climate",
    pairs: Iterable[str] | None = None,
) -> pd.DataFrame:
    """Bootstrap intervals for the observational benchmark at a future year.

    Each draw scores the baseline vintage and the target year with the same
    coefficients, then subtracts, so baseline and future uncertainty both enter
    the interval. Vintage-year fixed effects are not applied.
    """
    if draws.empty or hist_panel.empty:
        return pd.DataFrame()
    hist = _restrict_panel_pairs(apply_publication_display_keys(hist_panel), pairs)
    if hist.empty or "year" not in hist.columns:
        return pd.DataFrame()
    last_year = int(pd.to_numeric(hist["year"], errors="coerce").max())
    hist_base = hist.loc[pd.to_numeric(hist["year"], errors="coerce").eq(last_year)].copy()
    if hist_base.empty:
        return pd.DataFrame()
    base_pairs = hist_base["pair"].astype(str).drop_duplicates()
    w = _renormalize_pair_weights(weights, base_pairs)
    coef_cols = [c for c in draws.columns if c != "draw"]
    rows: list[dict[str, Any]] = []
    for ssp, fut in future_panels.items():
        sub = fut.loc[pd.to_numeric(fut.get("year"), errors="coerce").eq(target_year)].copy() if "year" in fut.columns else fut.copy()
        sub = _restrict_panel_pairs(apply_publication_display_keys(sub), pairs if pairs is not None else base_pairs)
        if sub.empty:
            continue
        # Keep only pairs present in both baseline and future under the shared weights.
        fut_pairs = set(sub["pair"].astype(str))
        shared = [p for p in base_pairs if p in fut_pairs]
        if not shared:
            continue
        w_ssp = _renormalize_pair_weights(w, shared)
        hist_shared = hist_base.loc[hist_base["pair"].astype(str).isin(shared)].copy()
        fut_shared = sub.loc[sub["pair"].astype(str).isin(shared)].copy()

        def _mu(frame: pd.DataFrame, coefs: dict[str, float] | None, label: str) -> float:
            scored = apply_climate_response(frame, result, terms=terms, coefficients=coefs)
            ts = aligned_model_timeseries(
                scored,
                weights=w_ssp,
                era="future" if label != "historical" else "historical",
                ssp=label,
            )
            if ts.empty:
                return float("nan")
            return float(ts["model_rating"].iloc[0])

        point_change = _mu(fut_shared, None, str(ssp)) - _mu(hist_shared, None, "historical")
        changes: list[float] = []
        for _, draw in draws.iterrows():
            coefs = {k: float(draw[k]) for k in coef_cols if pd.notna(draw[k])}
            base_mu = _mu(hist_shared, coefs, "historical")
            fut_mu = _mu(fut_shared, coefs, str(ssp))
            if not (np.isfinite(base_mu) and np.isfinite(fut_mu)):
                continue
            changes.append(fut_mu - base_mu)
        if len(changes) < 10:
            continue
        rows.append(
            {
                "ssp": ssp,
                "year": int(target_year),
                "terms": terms,
                "n_draws": int(len(changes)),
                "n_pairs": int(len(shared)),
                "point_change": float(point_change) if np.isfinite(point_change) else float(np.median(changes)),
                "ci95_lo": float(np.percentile(changes, 2.5)),
                "ci95_hi": float(np.percentile(changes, 97.5)),
                "baseline_year": int(last_year),
            }
        )
    return pd.DataFrame(rows)


def _normalize_llm_prediction_frame(llm_predictions: pd.DataFrame) -> pd.DataFrame:
    """Accept worldmap or run-level aliases for 2080 LLM ratings."""
    if llm_predictions is None or llm_predictions.empty:
        return pd.DataFrame()
    src = apply_publication_display_keys(llm_predictions.copy())
    rename: dict[str, str] = {}
    if "predicted_rating" not in src.columns and "predicted_rating_2080" in src.columns:
        rename["predicted_rating_2080"] = "predicted_rating"
    if "rating_mean" in src.columns and "predicted_rating" not in src.columns and "predicted_rating_2080" not in src.columns:
        rename["rating_mean"] = "predicted_rating"
    if rename:
        src = src.rename(columns=rename)
    need = {"country", "province", "variety", "ssp", "predicted_rating"}
    if not need.issubset(src.columns):
        return pd.DataFrame()
    src["ssp"] = src["ssp"].astype(str).str.lower()
    src["predicted_rating"] = pd.to_numeric(src["predicted_rating"], errors="coerce")
    if "run_index" in src.columns:
        src["run_index"] = pd.to_numeric(src["run_index"], errors="coerce")
    src["pair"] = [
        pair_key(c, p, v) for c, p, v in zip(src["country"], src["province"], src["variety"])
    ]
    return src.dropna(subset=["predicted_rating"]).reset_index(drop=True)


def llm_run_predictions_from_artifacts(
    artifacts_dir: Path | str,
    *,
    target_year: int = 2080,
    catalog: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Long table of per-run 2080 ratings from meteorologist artifacts."""
    from wineclimate.winemag.dashboard_artifacts import index_artifacts, load_artifact

    root = Path(artifacts_dir)
    idx = index_artifacts(root, catalog=catalog)
    rows: list[dict[str, Any]] = []
    for _, row in idx.iterrows():
        if not bool(row.get("has_artifact")):
            continue
        path = Path(str(row.get("artifact_path") or ""))
        if not path.is_file():
            continue
        artifact = load_artifact(path)
        run_counts: dict[str, int] = {}
        for run in artifact.get("meteorologist_runs") or []:
            if not isinstance(run, dict):
                continue
            ssp = str(run.get("ssp", "")).lower()
            if not ssp:
                continue
            rating = None
            for pred in run.get("predictions") or []:
                if not isinstance(pred, dict):
                    continue
                if int(pred.get("year", 0) or 0) != int(target_year):
                    continue
                try:
                    rating = float(pred.get("predicted_rating"))
                except (TypeError, ValueError):
                    rating = None
                break
            if rating is None or not np.isfinite(rating):
                continue
            run_index = int(run_counts.get(ssp, 0))
            run_counts[ssp] = run_index + 1
            rows.append(
                {
                    "country": str(row["country"]),
                    "province": str(row["province"]),
                    "variety": str(row["variety"]),
                    "ssp": ssp,
                    "run_index": run_index,
                    "year": int(target_year),
                    "predicted_rating": rating,
                    "n_samples": int(row.get("n_samples") or 0),
                }
            )
    return pd.DataFrame(rows)


def llm_rating_change_to_year(
    llm_predictions: pd.DataFrame,
    hist_panel: pd.DataFrame,
    *,
    baseline_year: int | None = None,
    target_year: int = 2080,
    weights: pd.Series | None = None,
    pairs: Iterable[str] | None = None,
) -> pd.DataFrame:
    """Fixed-weight mean LLM rating change vs observed ratings in ``baseline_year``.

    Uses the single vintage-year observed ``rating_mean`` (not a trailing multi-year
    mean). When ``run_index`` is present, the interval is the 10th–90th percentile of
    the weighted aggregate change across runs — not the weighted mean of per-pair
    p10/p90 values.
    """
    preds = _normalize_llm_prediction_frame(llm_predictions)
    if preds.empty or hist_panel is None or hist_panel.empty:
        return pd.DataFrame()
    hist = apply_publication_display_keys(_ensure_pair_column(hist_panel))
    if "year" not in hist.columns or "rating_mean" not in hist.columns:
        return pd.DataFrame()
    hist["year"] = pd.to_numeric(hist["year"], errors="coerce")
    if baseline_year is None:
        years = hist["year"].dropna()
        if years.empty:
            return pd.DataFrame()
        baseline_year = int(years.max())
    base_year = int(baseline_year)
    base = hist.loc[hist["year"].eq(base_year)].copy()
    if base.empty:
        return pd.DataFrame()
    observed = (
        base.drop_duplicates("pair")
        .set_index("pair")["rating_mean"]
        .pipe(pd.to_numeric, errors="coerce")
        .dropna()
    )
    observed.index = observed.index.astype(str)
    if observed.empty:
        return pd.DataFrame()
    if pairs is None:
        pair_set = set(observed.index).intersection(set(preds["pair"].astype(str)))
    else:
        pair_set = {str(p) for p in pairs}.intersection(set(observed.index)).intersection(
            set(preds["pair"].astype(str))
        )
    if not pair_set:
        return pd.DataFrame()
    overlap = pd.Index(sorted(pair_set), dtype=object)
    ww = _renormalize_pair_weights(weights, overlap)
    obs = observed.reindex(overlap).astype(float)
    rows: list[dict[str, Any]] = []
    has_runs = "run_index" in preds.columns and preds["run_index"].notna().any()
    for ssp, grp in preds.groupby("ssp", sort=True):
        g = grp.loc[grp["pair"].astype(str).isin(overlap)].copy()
        if g.empty:
            continue
        if has_runs:
            run_changes: list[float] = []
            for _, run_grp in g.groupby("run_index", sort=True):
                one = run_grp.drop_duplicates("pair").set_index("pair")
                one.index = one.index.astype(str)
                shared = overlap.intersection(one.index)
                if len(shared) == 0:
                    continue
                w_run = _renormalize_pair_weights(ww, shared)
                delta = pd.to_numeric(one.loc[shared, "predicted_rating"], errors="coerce") - obs.reindex(shared)
                mask = delta.notna() & np.isfinite(delta)
                if not mask.any():
                    continue
                w_m = w_run.loc[mask.to_numpy() if hasattr(mask, "to_numpy") else mask]
                # align weights to masked index
                w_m = _renormalize_pair_weights(ww, delta.loc[mask].index)
                run_changes.append(float(np.average(delta.loc[mask], weights=w_m)))
            if not run_changes:
                continue
            rows.append(
                {
                    "ssp": str(ssp),
                    "year": int(target_year),
                    "baseline_year": base_year,
                    "point_change": float(np.mean(run_changes)),
                    "p10_change": float(np.percentile(run_changes, 10)),
                    "p90_change": float(np.percentile(run_changes, 90)),
                    "n_pairs": int(len(overlap)),
                    "n_runs": int(len(run_changes)),
                    "interval_source": "aggregate_run_p10_p90",
                }
            )
        else:
            one = g.drop_duplicates("pair").set_index("pair")
            one.index = one.index.astype(str)
            shared = overlap.intersection(one.index)
            if len(shared) == 0:
                continue
            w_m = _renormalize_pair_weights(ww, shared)
            delta = pd.to_numeric(one.loc[shared, "predicted_rating"], errors="coerce") - obs.reindex(shared)
            mask = delta.notna() & np.isfinite(delta)
            if not mask.any():
                continue
            w_use = _renormalize_pair_weights(ww, delta.loc[mask].index)
            rows.append(
                {
                    "ssp": str(ssp),
                    "year": int(target_year),
                    "baseline_year": base_year,
                    "point_change": float(np.average(delta.loc[mask], weights=w_use)),
                    "p10_change": float("nan"),
                    "p90_change": float("nan"),
                    "n_pairs": int(mask.sum()),
                    "n_runs": 1,
                    "interval_source": "mean_only",
                }
            )
    return pd.DataFrame(rows)


def ssp_rating_change_2080_comparison(
    benchmark: pd.DataFrame,
    llm: pd.DataFrame,
) -> pd.DataFrame:
    """Merge observational-benchmark and LLM 2080 rating-change summaries by SSP."""
    rows: list[dict[str, Any]] = []
    bench = benchmark.copy() if benchmark is not None and not benchmark.empty else pd.DataFrame()
    llm_src = llm.copy() if llm is not None and not llm.empty else pd.DataFrame()
    if not bench.empty and "ssp" in bench.columns:
        bench["ssp"] = bench["ssp"].astype(str).str.lower()
    if not llm_src.empty and "ssp" in llm_src.columns:
        llm_src["ssp"] = llm_src["ssp"].astype(str).str.lower()
    ssps = []
    for frame in (bench, llm_src):
        if not frame.empty and "ssp" in frame.columns:
            ssps.extend(str(s) for s in frame["ssp"].tolist())
    order = ("ssp126", "ssp245", "ssp585")
    seen = {s for s in ssps}
    ordered = [s for s in order if s in seen] + sorted(seen - set(order))
    for ssp in ordered:
        rec: dict[str, Any] = {"ssp": ssp, "year": 2080}
        if not bench.empty:
            b = bench.loc[bench["ssp"].eq(ssp)]
            if not b.empty:
                row = b.iloc[0]
                rec["benchmark_point"] = float(row.get("point_change", np.nan))
                rec["benchmark_ci95_lo"] = float(row.get("ci95_lo", np.nan))
                rec["benchmark_ci95_hi"] = float(row.get("ci95_hi", np.nan))
                rec["benchmark_n_draws"] = int(row["n_draws"]) if pd.notna(row.get("n_draws")) else None
                rec["benchmark_n_pairs"] = int(row["n_pairs"]) if pd.notna(row.get("n_pairs")) else None
                rec["benchmark_baseline_year"] = (
                    int(row["baseline_year"]) if pd.notna(row.get("baseline_year")) else None
                )
                rec["benchmark_interval_source"] = "cluster_bootstrap_paired_baseline_ci95"
        if not llm_src.empty:
            L = llm_src.loc[llm_src["ssp"].eq(ssp)]
            if not L.empty:
                row = L.iloc[0]
                rec["llm_point"] = float(row.get("point_change", np.nan))
                rec["llm_p10"] = float(row.get("p10_change", np.nan))
                rec["llm_p90"] = float(row.get("p90_change", np.nan))
                rec["llm_n_pairs"] = int(row["n_pairs"]) if pd.notna(row.get("n_pairs")) else None
                rec["llm_n_runs"] = int(row["n_runs"]) if pd.notna(row.get("n_runs")) else None
                rec["llm_baseline_year"] = (
                    int(row["baseline_year"]) if pd.notna(row.get("baseline_year")) else None
                )
                rec["llm_interval_source"] = str(row.get("interval_source") or "aggregate_run_p10_p90")
                if rec.get("benchmark_baseline_year") is None and rec.get("llm_baseline_year") is not None:
                    rec["benchmark_baseline_year"] = rec["llm_baseline_year"]
                if rec.get("benchmark_n_pairs") is None and rec.get("llm_n_pairs") is not None:
                    rec["benchmark_n_pairs"] = rec["llm_n_pairs"]
        if len(rec) > 2:
            rows.append(rec)
    return pd.DataFrame(rows)


def aligned_model_timeseries(
    scored: pd.DataFrame,
    *,
    weights: pd.Series | None = None,
    era: str = "historical",
    ssp: str = "historical",
) -> pd.DataFrame:
    """Fixed-weight yearly means of observed and same-model climate scores."""
    if scored.empty:
        return pd.DataFrame()
    rows: list[dict[str, Any]] = []
    for year, grp in scored.groupby("year", sort=True):
        g = grp.drop_duplicates("pair") if "pair" in grp.columns else grp
        if weights is not None and "pair" in g.columns:
            ww = weights.reindex(g["pair"]).fillna(0.0).to_numpy(dtype=float)
            if float(np.sum(ww)) <= 0:
                ww = np.ones(len(g), dtype=float)
        else:
            ww = np.ones(len(g), dtype=float)
        ww = ww / ww.sum()

        def wmean(col: str) -> float:
            if col not in g.columns:
                return float("nan")
            vals = pd.to_numeric(g[col], errors="coerce")
            mask = vals.notna() & np.isfinite(vals)
            if not mask.any():
                return float("nan")
            return float(np.average(vals.loc[mask], weights=ww[mask.to_numpy()]))

        if "n_reviews" in g.columns:
            n_reviews = float(pd.to_numeric(g["n_reviews"], errors="coerce").fillna(0.0).sum())
        else:
            n_reviews = 0.0
        above = float("nan")
        if "suitability_band" in g.columns:
            band = g["suitability_band"].astype(str).eq("above").to_numpy()
            above = float(np.average(band.astype(float), weights=ww))
        rows.append(
            {
                "year": int(year),
                "ssp": str(ssp),
                "era": era,
                "observed_rating": wmean("rating_mean"),
                "model_rating": wmean("pred_climate"),
                "temperature_c": wmean("gs_mean_temp_c"),
                "gst_vs_opt": wmean("gst_vs_opt"),
                "above_share": above,
                "n_pairs": int(g["pair"].nunique()) if "pair" in g.columns else int(len(g)),
                "n_reviews": int(n_reviews),
                "n_samples": int(n_reviews) if n_reviews else int(len(g)),
            }
        )
    return pd.DataFrame(rows)


# 2024–2025 vintages remain a second independent window when rows exist.
VAL_YEARS = VAL_2425_YEARS
