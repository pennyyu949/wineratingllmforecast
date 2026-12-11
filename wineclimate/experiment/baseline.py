"""Non-LLM rating baselines from historical structurer yearly_series + future GS climate."""
from __future__ import annotations

from typing import Any

import numpy as np

from config import FUTURE_TARGET_YEARS, RATING_SCALE_MAX, RATING_SCALE_MIN
from wineclimate.data.world.climate_units import growing_season_total_prec_mm
from wineclimate.data.world.hemisphere import growing_months_for_country
from wineclimate.winemag.constants import HOLDOUT_YEARS
from wineclimate.winemag.rating_aggregate import mean_of_yearly_series

# Ablation / blind-validation split: fit on pre-holdout history only.
ABLATION_TRAIN_BEFORE_YEAR = min(HOLDOUT_YEARS)
ABLATION_EVAL_YEARS: tuple[int, ...] = HOLDOUT_YEARS
ABLATION_TEST_YEARS: tuple[int, ...] = tuple(y for y in FUTURE_TARGET_YEARS if y >= 2030)


def _clamp_rating(x: float) -> float:
    return max(RATING_SCALE_MIN, min(RATING_SCALE_MAX, float(x)))


def _yearly_points(yearly_series: list[dict[str, Any]]) -> tuple[list[int], list[float]]:
    years: list[int] = []
    ratings: list[float] = []
    for row in yearly_series:
        if not isinstance(row, dict):
            continue
        y = row.get("year")
        r = row.get("rating_mean")
        if y is None or r is None:
            continue
        years.append(int(y))
        ratings.append(float(r))
    return years, ratings


def baseline_historical_mean(
    yearly_series: list[dict[str, Any]],
    *,
    target_year: int = 2080,
    last_n_years: int = 10,
) -> float | None:
    """Mean rating over the last N historical years (constant forecast)."""
    m = mean_of_yearly_series(yearly_series, last_n=last_n_years or None, weight_by_n_samples=True)
    if m is None:
        return None
    return _clamp_rating(float(m))


def baseline_linear_trend(
    yearly_series: list[dict[str, Any]],
    *,
    target_year: int = 2080,
) -> float | None:
    """OLS rating ~ year, extrapolated to target_year."""
    years, ratings = _yearly_points(yearly_series)
    if len(years) < 2:
        return baseline_historical_mean(yearly_series, target_year=target_year)
    x = np.array(years, dtype=float)
    y = np.array(ratings, dtype=float)
    slope, intercept = np.polyfit(x, y, 1)
    pred = intercept + slope * float(target_year)
    return _clamp_rating(pred)


def _gs_from_future_blob(
    climate: dict[str, Any],
    country: str,
    year: int,
) -> tuple[float | None, float | None]:
    """Mean GS temp (°C) and total GS precip (mm) from future monthly blob."""
    temps = climate.get("temperature") or {}
    precs = climate.get("precipitation") or {}
    months = growing_months_for_country(country)
    tvals = [float(temps[m]) for m in months if m in temps and temps[m] is not None]
    if not tvals:
        return None, None
    gs_temp = float(np.mean(tvals))
    # Build a pseudo row for precip helper
    import pandas as pd

    row_data = {}
    for m in months:
        if m in precs and precs[m] is not None:
            row_data[f"precipitation_month{m:02d}"] = precs[m]
    if not row_data:
        return gs_temp, None
    row = pd.Series(row_data)
    gs_prec = growing_season_total_prec_mm(row, country, year)
    return gs_temp, float(gs_prec) if not np.isnan(gs_prec) else None


def _training_rows(
    yearly_series: list[dict[str, Any]],
    *,
    train_before: int | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for row in yearly_series:
        if not isinstance(row, dict):
            continue
        y = row.get("year")
        if y is None:
            continue
        if train_before is not None and int(y) >= train_before:
            continue
        rows.append(row)
    return rows


def baseline_climate_ols(
    yearly_series: list[dict[str, Any]],
    country: str,
    *,
    future_gs_temp_c: float | None,
    future_gs_prec_mm: float | None,
    target_year: int = 2080,
    train_before: int | None = ABLATION_TRAIN_BEFORE_YEAR,
) -> float | None:
    """
    OLS: rating_mean ~ gs_mean_temp_c + gs_total_prec_mm on historical years;
    predict at future GS for target_year.

    When ``train_before`` is set (default 2017), only years strictly before that
    year are used for fitting — holdout-safe for eval on 2017–2020.
    """
    fit_rows = _training_rows(yearly_series, train_before=train_before)
    xs_t: list[float] = []
    xs_p: list[float] = []
    ys: list[float] = []
    for row in fit_rows:
        if not isinstance(row, dict):
            continue
        r = row.get("rating_mean")
        t = row.get("gs_mean_temp_c")
        p = row.get("gs_total_prec_mm")
        if r is None or t is None or p is None:
            continue
        xs_t.append(float(t))
        xs_p.append(float(p))
        ys.append(float(r))
    if len(ys) < 3 or future_gs_temp_c is None or future_gs_prec_mm is None:
        return baseline_historical_mean(fit_rows or yearly_series, target_year=target_year)
    X = np.column_stack([np.ones(len(ys)), xs_t, xs_p])
    y = np.array(ys)
    try:
        beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    except np.linalg.LinAlgError:
        return baseline_historical_mean(fit_rows or yearly_series, target_year=target_year)
    pred = beta[0] + beta[1] * float(future_gs_temp_c) + beta[2] * float(future_gs_prec_mm)
    return _clamp_rating(pred)


def climate_ols_predictions(
    yearly_series: list[dict[str, Any]],
    country: str,
    years: list[int] | tuple[int, ...],
    *,
    future_gs_by_year: dict[int, tuple[float | None, float | None]] | None = None,
    train_before: int | None = ABLATION_TRAIN_BEFORE_YEAR,
) -> dict[int, float]:
    """OLS predictions for ``years`` using observed GS (eval) or ``future_gs_by_year`` (test)."""
    out: dict[int, float] = {}
    for yr in years:
        gs_temp, gs_prec = None, None
        if future_gs_by_year and yr in future_gs_by_year:
            gs_temp, gs_prec = future_gs_by_year[yr]
        else:
            row = next(
                (r for r in yearly_series if isinstance(r, dict) and int(r.get("year", -1)) == int(yr)),
                None,
            )
            if row is not None:
                gs_temp = row.get("gs_mean_temp_c")
                gs_prec = row.get("gs_total_prec_mm")
        pred = baseline_climate_ols(
            yearly_series,
            country,
            future_gs_temp_c=float(gs_temp) if gs_temp is not None else None,
            future_gs_prec_mm=float(gs_prec) if gs_prec is not None else None,
            target_year=int(yr),
            train_before=train_before,
        )
        if pred is not None:
            out[int(yr)] = float(pred)
    return out


def baselines_for_slice(
    structurer: dict[str, Any],
    *,
    future_by_year: dict[int, dict[str, Any]] | None = None,
    target_year: int = 2080,
) -> dict[str, float | None]:
    """All baselines at one target year (climate OLS uses GS at that year if future provided)."""
    yearly = structurer.get("yearly_series") or []
    country = (structurer.get("region") or {}).get("country", "")
    gs_temp, gs_prec = None, None
    if future_by_year and target_year in future_by_year:
        gs_temp, gs_prec = _gs_from_future_blob(future_by_year[target_year], country, target_year)
    return {
        "baseline_hist_mean": baseline_historical_mean(yearly, target_year=target_year),
        "baseline_trend_linear": baseline_linear_trend(yearly, target_year=target_year),
        "baseline_climate_ols": baseline_climate_ols(
            yearly,
            country,
            future_gs_temp_c=gs_temp,
            future_gs_prec_mm=gs_prec,
            target_year=target_year,
        ),
    }


def baselines_by_year_and_ssp(
    structurer: dict[str, Any],
    future_by_ssp: dict[str, dict[int, dict[str, Any]]],
    *,
    years: list[int] | None = None,
    train_before: int | None = ABLATION_TRAIN_BEFORE_YEAR,
    historical_gs_by_year: dict[int, tuple[float | None, float | None]] | None = None,
) -> list[dict[str, Any]]:
    """Rows with baselines for each (ssp, year).

    Historical mean and linear trend depend only on ``yearly_series`` (not SSP).
    Climate OLS uses future GS for each (ssp, year).
    """
    yrs = years or list(FUTURE_TARGET_YEARS)
    country = (structurer.get("region") or {}).get("country", "")
    province = (structurer.get("region") or {}).get("province", "")
    variety = structurer.get("variety", "")
    yearly = structurer.get("yearly_series") or []
    static_by_year = {
        y: {
            "baseline_hist_mean": baseline_historical_mean(yearly, target_year=y),
            "baseline_trend_linear": baseline_linear_trend(yearly, target_year=y),
        }
        for y in yrs
    }
    hist_gs = historical_gs_by_year or {}
    rows: list[dict[str, Any]] = []
    for ssp, fut in future_by_ssp.items():
        for y in yrs:
            if y in hist_gs:
                gs_temp, gs_prec = hist_gs[y]
            else:
                gs_temp, gs_prec = _gs_from_future_blob(fut.get(y) or {}, country, y)
            rows.append(
                {
                    "country": country,
                    "province": province,
                    "variety": variety,
                    "ssp": ssp,
                    "year": y,
                    **static_by_year[y],
                    "baseline_climate_ols": baseline_climate_ols(
                        yearly,
                        country,
                        future_gs_temp_c=gs_temp,
                        future_gs_prec_mm=gs_prec,
                        target_year=y,
                        train_before=train_before,
                    ),
                    "future_gs_temp_c": gs_temp,
                    "future_gs_prec_mm": gs_prec,
                }
            )
    return rows
