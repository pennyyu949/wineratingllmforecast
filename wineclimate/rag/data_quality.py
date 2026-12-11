"""Assess validate-slice data quality for Structurer meta (GROVE Stage 1 analogue)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd

DataQuality = Literal["high", "medium", "low"]

MONTH_COL_PREFIXES = (
    "temperature_month",
    "precipitation_month",
    "rsds_month",
    "humidity_month",
)

# Growing-season aggregates: loose global bounds for anomaly flagging (not hard reject).
CLIMATE_YEARLY_BOUNDS: dict[str, tuple[float, float]] = {
    "gs_mean_temp_c": (4.0, 30.0),
    "gs_total_prec_mm": (50.0, 1500.0),
    "gs_mean_rsds_wm2": (120.0, 400.0),
    "gs_mean_huss_kgkg": (0.002, 0.025),
}

# Arid wine regions: lower GS precip floor (still flags unit bugs via PRECIP_LEGACY_BUG_THRESHOLD).
COUNTRY_GS_PREC_MM_BOUNDS: dict[str, tuple[float, float]] = {
    "Chile": (15.0, 900.0),
    "Israel": (20.0, 600.0),
}

# Values above this for precip strongly suggest legacy unit bug (mm/day not applied).
PRECIP_LEGACY_BUG_THRESHOLD_MM = 10_000.0


@dataclass
class DataQualityMetrics:
    n_years: int = 0
    catalog_n_samples: int | None = None
    low_n_years: int = 0
    low_n_year_frac: float = 0.0
    missing_climate_years: int = 0
    monthly_col_coverage: float | None = None
    score: int = 100

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_years": self.n_years,
            "catalog_n_samples": self.catalog_n_samples,
            "low_n_years": self.low_n_years,
            "low_n_year_frac": round(self.low_n_year_frac, 4),
            "missing_climate_years": self.missing_climate_years,
            "monthly_col_coverage": self.monthly_col_coverage,
            "score": self.score,
        }


@dataclass
class DataQualityReport:
    """Structured quality + validation outcome for experiment planning."""

    label: DataQuality = "medium"
    score: int = 100
    notes: list[str] = field(default_factory=list)
    anomalies: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    metrics: DataQualityMetrics = field(default_factory=DataQualityMetrics)
    experiment_recommended: bool = True
    uncertainty_rag_recommended: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "score": self.score,
            "notes": self.notes,
            "anomalies": self.anomalies,
            "warnings": self.warnings,
            "metrics": self.metrics.to_dict(),
            "experiment_recommended": self.experiment_recommended,
            "uncertainty_rag_recommended": self.uncertainty_rag_recommended,
        }


def _bounds_for_column(col: str, country: str) -> tuple[float, float]:
    if col == "gs_total_prec_mm" and country:
        return COUNTRY_GS_PREC_MM_BOUNDS.get(country, CLIMATE_YEARLY_BOUNDS[col])
    return CLIMATE_YEARLY_BOUNDS[col]


def _climate_range_checks(
    yearly_df: pd.DataFrame,
    *,
    country: str = "",
) -> tuple[list[str], list[str]]:
    """Return (anomalies, warnings) from per-year climate magnitudes."""
    anomalies: list[str] = []
    warnings: list[str] = []
    if yearly_df.empty:
        return anomalies, warnings

    for col in CLIMATE_YEARLY_BOUNDS:
        if col not in yearly_df.columns:
            continue
        lo, hi = _bounds_for_column(col, country.strip())
        s = pd.to_numeric(yearly_df[col], errors="coerce").dropna()
        if s.empty:
            anomalies.append(f"all years missing {col}")
            continue
        below = s < lo
        above = s > hi
        if col == "gs_total_prec_mm" and (s > PRECIP_LEGACY_BUG_THRESHOLD_MM).any():
            anomalies.append(
                f"{col} exceeds {PRECIP_LEGACY_BUG_THRESHOLD_MM:.0f} mm in "
                f"{int((s > PRECIP_LEGACY_BUG_THRESHOLD_MM).sum())} year(s) "
                "(likely precipitation unit conversion error)"
            )
        elif below.any() or above.any():
            n_bad = int(below.sum() + above.sum())
            msg = (
                f"{col} outside [{lo}, {hi}] in {n_bad}/{len(s)} years "
                f"(min={float(s.min()):.4g}, max={float(s.max()):.4g})"
            )
            if (below.sum() + above.sum()) / len(s) >= 0.5:
                anomalies.append(msg)
            else:
                warnings.append(msg)

    return anomalies, warnings


def validate_data_quality_report(report: DataQualityReport) -> list[str]:
    """
    Re-validate a report; returns combined anomaly list (empty => passes sanity checks).

    Use before trusting ``experiment_recommended`` for paper/benchmark runs.
    """
    issues = list(report.anomalies)
    if report.label not in ("high", "medium", "low"):
        issues.append(f"invalid label: {report.label!r}")
    if not (0 <= report.score <= 100):
        issues.append(f"score out of range: {report.score}")
    if report.metrics.n_years < 3 and report.label != "low":
        issues.append("label inconsistent with n_years<3 (expected low)")
    if report.metrics.low_n_year_frac >= 0.25 and report.label == "high":
        issues.append("label high but >=25% years have n_samples<5")
    if report.experiment_recommended and report.anomalies:
        issues.append("experiment_recommended=True but anomalies non-empty")
    return issues


def assess_slice_data_quality_detailed(
    yearly_df: pd.DataFrame,
    hist_sub: pd.DataFrame | None = None,
    *,
    catalog_n_samples: int | None = None,
    country: str = "",
) -> DataQualityReport:
    report = DataQualityReport()
    notes = report.notes
    score = 100

    if yearly_df.empty:
        report.label = "low"
        report.score = 0
        report.anomalies.append("no yearly aggregates")
        report.experiment_recommended = False
        report.uncertainty_rag_recommended = True
        report.metrics = DataQualityMetrics(n_years=0, score=0)
        return report

    n_years = len(yearly_df)
    report.metrics.n_years = n_years
    report.metrics.catalog_n_samples = catalog_n_samples

    range_anom, range_warn = _climate_range_checks(yearly_df, country=country)
    report.anomalies.extend(range_anom)
    report.warnings.extend(range_warn)

    if "n_samples" in yearly_df.columns:
        low_n = int((yearly_df["n_samples"] < 5).sum())
        report.metrics.low_n_years = low_n
        report.metrics.low_n_year_frac = low_n / n_years
        if low_n:
            frac = report.metrics.low_n_year_frac
            notes.append(f"{low_n}/{n_years} years with n_samples<5 ({frac:.0%})")
            if frac >= 0.25:
                score -= 35
            elif frac >= 0.1:
                score -= 15

    climate_cols = ("gs_mean_temp_c", "gs_total_prec_mm", "gs_mean_rsds_wm2", "gs_mean_huss_kgkg")
    miss_total = 0
    for col in climate_cols:
        if col in yearly_df.columns:
            miss = int(yearly_df[col].isna().sum())
            miss_total = max(miss_total, miss)
            if miss:
                notes.append(f"missing {col} in {miss} years")
                score -= min(20, miss * 4)
    report.metrics.missing_climate_years = miss_total

    if hist_sub is not None and not hist_sub.empty:
        present_months = 0
        total_months = 0
        for prefix in MONTH_COL_PREFIXES:
            cols = [c for c in hist_sub.columns if c.startswith(prefix)]
            total_months += len(cols)
            if cols:
                present_months += sum(1 for c in cols if hist_sub[c].notna().any())
        if total_months:
            cov = present_months / total_months
            report.metrics.monthly_col_coverage = round(cov, 4)
            if cov < 0.9:
                notes.append("incomplete monthly climate columns in slice rows")
                score -= 10
                report.warnings.append(f"monthly column coverage {cov:.0%} < 90%")

    if n_years < 8:
        notes.append(f"only {n_years} years in yearly_series")
        score -= 15
        if n_years < 5:
            report.warnings.append("fewer than 5 years — trend labels may be unstable")

    if catalog_n_samples is not None and "n_samples" in yearly_df.columns:
        sum_annual = int(yearly_df["n_samples"].sum())
        if sum_annual > 0 and catalog_n_samples > 0:
            ratio = sum_annual / catalog_n_samples
            if ratio < 0.5 or ratio > 2.5:
                report.warnings.append(
                    f"sum(yearly n_samples)={sum_annual} vs catalog N={catalog_n_samples} "
                    f"(ratio {ratio:.2f}) — check duplicate years or filtering"
                )

    score = max(0, min(100, score))
    report.score = score
    report.metrics.score = score

    if score >= 75:
        report.label = "high"
    elif score >= 50:
        report.label = "medium"
    else:
        report.label = "low"

    report.uncertainty_rag_recommended = (
        report.label == "low"
        or report.metrics.low_n_year_frac >= 0.15
        or bool(report.anomalies)
    )

    report.experiment_recommended = (
        report.label in ("high", "medium")
        and not report.anomalies
        and report.metrics.n_years >= 5
    )

    validation_issues = validate_data_quality_report(report)
    report.anomalies.extend([x for x in validation_issues if x not in report.anomalies])

    return report


def assess_slice_data_quality(
    yearly_df: pd.DataFrame,
    hist_sub: pd.DataFrame | None = None,
    *,
    catalog_n_samples: int | None = None,
) -> tuple[DataQuality, list[str]]:
    """Backward-compatible API: label + notes (includes anomaly summary in notes)."""
    report = assess_slice_data_quality_detailed(
        yearly_df, hist_sub, catalog_n_samples=catalog_n_samples, country=country
    )
    notes = list(report.notes)
    for a in report.anomalies:
        notes.append(f"ANOMALY: {a}")
    for w in report.warnings:
        notes.append(f"WARNING: {w}")
    return report.label, notes
