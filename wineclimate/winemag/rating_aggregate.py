"""
WineMag rating aggregation (0–100 scale).

Convention used across structurer, baselines, anchors, intervals, and dashboard:
- **Historical per calendar year:** arithmetic mean of all review ``Rating`` values in the slice.
- **Predicted per (ssp, year):** each ``predicted_rating`` aligned to 0–100, then **mean** across runs.
- **Across historical years:** mean of yearly ``rating_mean`` (weighted by ``n_samples`` when pooling).
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from config import RATING_SCALE_MAX, RATING_SCALE_MIN


def mean_rating(values: pd.Series | list[float] | np.ndarray) -> float | None:
    """Arithmetic mean of WineMag ratings; None if empty."""
    if isinstance(values, pd.Series):
        s = pd.to_numeric(values, errors="coerce").dropna()
        if s.empty:
            return None
        return float(s.mean())
    arr = np.asarray(list(values), dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return None
    return float(arr.mean())


def yearly_slice_rating_mean(review_ratings: pd.Series) -> float | None:
    """Per-year rating for one validate slice (mean of all reviews in that year)."""
    return mean_rating(review_ratings)


def mean_of_yearly_series(
    yearly_series: list[dict[str, Any]] | None,
    *,
    last_n: int | None = None,
    weight_by_n_samples: bool = True,
) -> float | None:
    """
    Combine yearly ``rating_mean`` rows into one number (for anchors / baselines).

    When ``weight_by_n_samples`` is True, weights each year by ``n_samples`` so the result
    matches pooling all reviews in the selected years.
    """
    if not yearly_series:
        return None
    rows: list[tuple[int, float, int]] = []
    for row in yearly_series:
        if not isinstance(row, dict):
            continue
        y, r = row.get("year"), row.get("rating_mean")
        if y is None or r is None:
            continue
        n = int(row.get("n_samples") or 0)
        rows.append((int(y), float(r), max(n, 1) if weight_by_n_samples else 1))
    if not rows:
        return None
    rows.sort(key=lambda x: x[0])
    if last_n and len(rows) > last_n:
        rows = rows[-last_n:]
    if weight_by_n_samples:
        wsum = sum(r * n for _, r, n in rows)
        nsum = sum(n for _, _, n in rows)
        return round(wsum / nsum, 2) if nsum else None
    return round(sum(r for _, r, _ in rows) / len(rows), 2)


def rating_anchor_from_yearly(
    yearly_series: list[dict[str, Any]] | None,
    *,
    last_n: int = 5,
) -> dict[str, float | int] | None:
    """Recent WineMag rating stats for near-term forecast anchoring (mean-based)."""
    if not yearly_series:
        return None
    rows: list[tuple[int, float]] = []
    for row in yearly_series:
        if not isinstance(row, dict):
            continue
        y, r = row.get("year"), row.get("rating_mean")
        if y is None or r is None:
            continue
        rows.append((int(y), float(r)))
    if not rows:
        return None
    rows.sort(key=lambda x: x[0])
    recent_mean = mean_of_yearly_series(yearly_series, last_n=last_n, weight_by_n_samples=True)
    overall_mean = mean_of_yearly_series(yearly_series, last_n=None, weight_by_n_samples=True)
    if recent_mean is None or overall_mean is None:
        return None
    return {
        "recent_mean": recent_mean,
        "recent_last_year": rows[-1][0],
        "recent_last_rating": round(rows[-1][1], 2),
        "overall_mean": overall_mean,
        "n_years": len(rows),
    }


def mean_across_runs(ratings: list[float]) -> float | None:
    """Mean ``predicted_rating`` when multiple meteorologist runs exist for one (ssp, year)."""
    return mean_rating(ratings)


def align_predicted_rating(value: float | int | None) -> float | None:
    """
    Map LLM ``predicted_rating`` to WineMag 0–100 (same scale as historical ``Rating``).

    Values in (0, 10] are treated as legacy 0–5×20 star-scale outputs.
    """
    if value is None:
        return None
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(v):
        return None
    if 0 < v <= 10.0:
        v = v * 20.0
    v = max(RATING_SCALE_MIN, min(RATING_SCALE_MAX, v))
    return round(v, 2)


def _percentile_band(vals: list[float]) -> dict[str, float | None]:
    if not vals:
        return {"p10": None, "p90": None}
    a = np.array(vals, dtype=float)
    return {
        "p10": round(float(np.percentile(a, 10)), 2),
        "p90": round(float(np.percentile(a, 90)), 2),
    }


def build_prediction_intervals(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Align and aggregate all LLM predictions to interval rows (one per ssp × year).

    ``rating_mean`` is the canonical predicted rating (arithmetic mean across runs).
    ``rating_p10`` / ``rating_p90`` are run-spread bands only (not the central estimate).
    """
    rows: list[dict[str, Any]] = []
    for run in runs:
        if not isinstance(run, dict):
            continue
        ssp = str(run.get("ssp", "unknown"))
        for p in run.get("predictions") or []:
            if not isinstance(p, dict) or p.get("year") is None:
                continue
            aligned = align_predicted_rating(p.get("predicted_rating"))
            if aligned is None:
                continue
            gs = p.get("growth_suitability")
            try:
                gs_f = float(gs) if gs is not None else None
            except (TypeError, ValueError):
                gs_f = None
            rows.append(
                {
                    "ssp": ssp,
                    "year": int(p["year"]),
                    "predicted_rating": aligned,
                    "growth_suitability": gs_f,
                }
            )
    if not rows:
        return []
    df = pd.DataFrame(rows)
    out: list[dict[str, Any]] = []
    for (ssp, year), grp in df.groupby(["ssp", "year"], sort=True):
        ratings = grp["predicted_rating"].dropna().astype(float).tolist()
        suit = grp["growth_suitability"].dropna().astype(float).tolist()
        band = _percentile_band(ratings)
        rmean = mean_across_runs(ratings)
        rec: dict[str, Any] = {
            "ssp": ssp,
            "year": int(year),
            "n_runs": len(grp),
            "rating_mean": rmean,
            "rating_p10": band["p10"],
            "rating_p90": band["p90"],
        }
        if suit:
            smean = mean_across_runs(suit)
            sband = _percentile_band(suit)
            rec["suitability_mean"] = smean
            rec["suitability_p10"] = sband["p10"]
            rec["suitability_p90"] = sband["p90"]
            rec["suitability_p50"] = smean
        out.append(rec)
    return out


def align_run_predictions(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return runs with each ``predicted_rating`` aligned to 0–100 (in-place copy)."""
    aligned_runs: list[dict[str, Any]] = []
    for run in runs:
        if not isinstance(run, dict):
            continue
        r = dict(run)
        preds: list[dict[str, Any]] = []
        for p in run.get("predictions") or []:
            if not isinstance(p, dict):
                continue
            item = dict(p)
            if item.get("predicted_rating") is not None:
                item["predicted_rating"] = align_predicted_rating(item["predicted_rating"])
            preds.append(item)
        r["predictions"] = preds
        aligned_runs.append(r)
    return aligned_runs


def predicted_rating_at_year(
    runs: list[dict[str, Any]],
    year: int,
    *,
    ssp: str | None = None,
) -> dict[str, float]:
    """``{ssp: rating_mean}`` for one target year from aligned intervals."""
    intervals = build_prediction_intervals(runs)
    out: dict[str, float] = {}
    for row in intervals:
        if int(row.get("year", 0)) != year:
            continue
        key = str(row.get("ssp", ""))
        if ssp is not None and key != ssp:
            continue
        val = row.get("rating_mean")
        if val is not None:
            out[key] = float(val)
    return out
