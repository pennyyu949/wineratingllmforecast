"""National vineyard area (FAO-style xlsx) for dashboard charts."""
from __future__ import annotations

import pandas as pd

from wineclimate.winemag.constants import EXCLUDED_WINEMAG_COUNTRIES, WINEMAG_COUNTRY_TO_VINEYARD_REGION


def resolve_vineyard_region_country(winemag_country: str, available: set[str]) -> str | None:
    c = str(winemag_country).strip()
    if not c or c in EXCLUDED_WINEMAG_COUNTRIES:
        return None
    if c in available:
        return c
    alt = WINEMAG_COUNTRY_TO_VINEYARD_REGION.get(c)
    if alt and alt in available:
        return alt
    lower_map = {a.lower(): a for a in available}
    return lower_map.get(c.lower())


def load_vineyard_prepared(path) -> pd.DataFrame:
    raw = pd.read_excel(path, engine="openpyxl")
    need = {"Continent", "Region/Country", "Product", "Variable", "Year", "Unit", "Quantity"}
    missing = need - set(raw.columns)
    if missing:
        raise ValueError(f"vineyard.xlsx missing columns: {sorted(missing)}")
    df = raw.rename(
        columns={
            "Continent": "continent",
            "Region/Country": "region_country",
            "Product": "product",
            "Variable": "variable",
            "Year": "year",
            "Unit": "unit",
            "Quantity": "quantity",
        }
    )
    df = df.dropna(subset=["region_country", "year", "quantity"])
    df["region_country"] = df["region_country"].astype(str).str.strip()
    df = df[df["region_country"].str.len() > 0]
    df = df[df["region_country"].str.casefold() != "global"]
    prod_ok = df["product"].fillna("").astype(str).str.strip().eq("Vineyard")
    var_ok = df["variable"].fillna("").astype(str).str.strip().eq("Surface Area")
    df = df.loc[prod_ok & var_ok].copy()
    df["year"] = pd.to_numeric(df["year"], errors="coerce")
    df["quantity"] = pd.to_numeric(df["quantity"], errors="coerce")
    df = df.dropna(subset=["year", "quantity"])
    df["year"] = df["year"].astype(int)
    df["quantity"] = df["quantity"].astype(float)
    return df


def vineyard_series_for_country(vprep: pd.DataFrame, region_country: str) -> pd.DataFrame:
    m = vprep["region_country"].eq(region_country)
    return vprep.loc[m, ["continent", "region_country", "year", "unit", "quantity"]].sort_values("year").reset_index(drop=True)


def vineyard_area_by_year(series: pd.DataFrame) -> dict[int, float]:
    """Map stat year → national surface area (ha)."""
    if series.empty:
        return {}
    out: dict[int, float] = {}
    for _, row in series.iterrows():
        y = int(row["year"])
        out[y] = float(row["quantity"])
    return out


def national_vineyard_area_ha_for_year(by_year: dict[int, float], wine_year: int) -> float | None:
    """
    Align FAO national area to a wine-review year.

    Uses exact stat year when present; otherwise the latest stat year ≤ ``wine_year``.
    """
    if not by_year:
        return None
    y = int(wine_year)
    if y in by_year:
        return by_year[y]
    prior = [yr for yr in by_year if yr <= y]
    if prior:
        return by_year[max(prior)]
    return None


def load_national_vineyard_context(
    winemag_country: str,
    path,
) -> tuple[str | None, str | None, dict[int, float], float | None]:
    """
    National vineyard surface area for a WineMag country.

    Returns ``(region_country_label, unit, area_by_stat_year, latest_area_ha)``.
  """
    try:
        vprep = load_vineyard_prepared(path)
    except Exception:
        return None, None, {}, None
    available = set(vprep["region_country"].unique())
    rc = resolve_vineyard_region_country(winemag_country, available)
    if not rc:
        return None, None, {}, None
    series = vineyard_series_for_country(vprep, rc)
    if series.empty:
        return rc, None, {}, None
    by_year = vineyard_area_by_year(series)
    latest = float(series.sort_values("year").iloc[-1]["quantity"])
    unit = str(series.iloc[-1].get("unit") or "ha").strip() or "ha"
    return rc, unit, by_year, latest
