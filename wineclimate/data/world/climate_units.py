"""Unit helpers for world WineMag monthly climate columns."""
from __future__ import annotations

import calendar

import numpy as np
import pandas as pd

from wineclimate.data.world.hemisphere import growing_months_for_country

# World CSV: precipitation_month = mean daily precipitation (mm/day).
# rsds_month = surface downwelling shortwave (W/m²).
# humidity_month = CMIP specific humidity huss (kg/kg).


def days_in_month(year: int, month: int) -> int:
    return calendar.monthrange(int(year), int(month))[1]


def monthly_precip_mm(monthly_value: float, year: int, month: int) -> float:
    """Convert stored ``precipitation_month`` to total mm in that calendar month."""
    if pd.isna(monthly_value):
        return float("nan")
    return float(monthly_value) * days_in_month(year, month)


def growing_season_total_prec_mm(row: pd.Series, country: str, year: int) -> float:
    months = growing_months_for_country(country)
    vals = []
    for m in months:
        col = f"precipitation_month{m:02d}"
        if col in row.index:
            v = row[col]
            if pd.notna(v):
                vals.append(monthly_precip_mm(float(v), year, m))
    return float(np.nansum(vals)) if vals else float("nan")


def growing_season_mean_rsds_wm2(row: pd.Series, country: str) -> float:
    months = growing_months_for_country(country)
    vals = []
    for m in months:
        col = f"rsds_month{m:02d}"
        if col in row.index:
            v = row[col]
            if pd.notna(v):
                vals.append(float(v))
    return float(np.nanmean(vals)) if vals else float("nan")


def growing_season_mean_huss_kgkg(row: pd.Series, country: str) -> float:
    months = growing_months_for_country(country)
    vals = []
    for m in months:
        col = f"humidity_month{m:02d}"
        if col in row.index:
            v = row[col]
            if pd.notna(v):
                vals.append(float(v))
    return float(np.nanmean(vals)) if vals else float("nan")


def growing_season_max_month_temp_c(row: pd.Series, country: str) -> float:
    """Hottest calendar month in the growing season (monthly mean, not daily max)."""
    months = growing_months_for_country(country)
    vals = []
    for m in months:
        col = f"temperature_month{m:02d}"
        if col in row.index:
            v = row[col]
            if pd.notna(v):
                vals.append(float(v))
    return float(np.nanmax(vals)) if vals else float("nan")


def growing_season_min_month_prec_mm(row: pd.Series, country: str, year: int) -> float:
    """Driest growing-season month as total mm (monthly proxy for dry conditions)."""
    months = growing_months_for_country(country)
    vals = []
    for m in months:
        col = f"precipitation_month{m:02d}"
        if col in row.index:
            v = row[col]
            if pd.notna(v):
                vals.append(monthly_precip_mm(float(v), year, m))
    return float(np.nanmin(vals)) if vals else float("nan")


def growing_season_n_months_ge_temp(row: pd.Series, country: str, threshold_c: float) -> float:
    """Count of growing-season months whose *monthly mean* meets a temperature threshold.

    This is not a count of days above 30/35 °C; daily extremes are not in the table.
    """
    months = growing_months_for_country(country)
    n = 0
    seen = False
    for m in months:
        col = f"temperature_month{m:02d}"
        if col not in row.index:
            continue
        v = row[col]
        if pd.isna(v):
            continue
        seen = True
        if float(v) >= float(threshold_c):
            n += 1
    return float(n) if seen else float("nan")
