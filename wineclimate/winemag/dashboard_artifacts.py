"""Load and summarize batch predict artifacts for the Streamlit dashboard."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from wineclimate.data.world.catalog import is_validate_slice, load_validate_catalog
from wineclimate.experiment.understanding import (
    assess_meteorologist_understanding,
    extract_runs_from_artifact,
    score_ssp_consistency,
)
from wineclimate.logging_setup import predict_log_stem
from wineclimate.paths import project_root
from wineclimate.winemag.filters import is_excluded_variety

BLIND_VALIDATION_P10P90_ARTIFACTS_DIR = (
    project_root()
    / "outputs"
    / "logs"
    / "blind_validation_p10p90_20260606_112622"
    / "artifacts"
)
DEFAULT_EXPERIMENT_CATALOG_CSV = project_root() / "outputs" / "mappings" / "experiment_slice_catalog.csv"


def default_artifacts_dir() -> Path:
    """Strict blind validation artifacts for figures, dashboard, and experiment reports."""
    return BLIND_VALIDATION_P10P90_ARTIFACTS_DIR


def default_experiment_catalog_csv() -> Path:
    """Pre-built experiment slice list (skips per-slice eligibility filtering)."""
    return DEFAULT_EXPERIMENT_CATALOG_CSV


def load_experiment_catalog_csv(path: Path | str | None = None) -> pd.DataFrame:
    """Load a frozen experiment catalog CSV for dashboards and figure scripts."""
    csv_path = Path(path) if path is not None else default_experiment_catalog_csv()
    if not csv_path.is_file():
        raise FileNotFoundError(f"Experiment slice catalog not found: {csv_path}")
    cat = pd.read_csv(csv_path)
    required = {"country", "province", "variety", "n_samples"}
    missing = required.difference(cat.columns)
    if missing:
        raise ValueError(f"Catalog CSV missing required columns: {sorted(missing)}")
    cat = cat.copy()
    cat["country"] = cat["country"].astype(str).str.strip()
    cat["province"] = cat["province"].astype(str).str.strip()
    cat["variety"] = cat["variety"].astype(str).str.strip()
    cat["n_samples"] = pd.to_numeric(cat["n_samples"], errors="coerce").fillna(0).astype(int)
    keep = ~cat["variety"].map(is_excluded_variety)
    return cat.loc[keep].reset_index(drop=True)


def experiment_catalog_for_artifacts(
    *,
    catalog_csv: Path | str | None = None,
) -> pd.DataFrame:
    """Validate experiment catalog rows eligible for dashboard / batch artifacts."""
    if catalog_csv is not None:
        return load_experiment_catalog_csv(catalog_csv)
    cat = load_validate_catalog()
    if cat.empty:
        return cat
    keep = ~cat["variety"].map(is_excluded_variety)
    return cat.loc[keep].reset_index(drop=True)


def slice_in_experiment_artifacts(country: str, province: str, variety: str) -> bool:
    """False for white varieties (e.g. Torrontés) and slices outside the experiment catalog."""
    if is_excluded_variety(variety):
        return False
    return is_validate_slice(country, province, variety)


def _allowed_artifact_file_stems() -> frozenset[str]:
    cat = experiment_catalog_for_artifacts()
    return frozenset(
        f"{predict_log_stem(str(r['country']), str(r['province']), str(r['variety']))}_result"
        for _, r in cat.iterrows()
    )


def artifact_path(country: str, province: str, variety: str, *, base: Path | None = None) -> Path:
    root = base or default_artifacts_dir()
    stem = predict_log_stem(country, province, variety)
    return root / f"{stem}_result.json"


def scan_artifact_files(base: Path | None = None) -> list[Path]:
    """On-disk ``predict_*_result.json`` files for experiment slices only (no white varieties)."""
    root = base or default_artifacts_dir()
    if not root.is_dir():
        return []
    allowed = _allowed_artifact_file_stems()
    return sorted(
        p for p in root.glob("predict_*_result.json") if p.stem in allowed
    )


def index_artifacts(
    base: Path | None = None,
    *,
    catalog: pd.DataFrame | None = None,
    catalog_csv: Path | str | None = None,
) -> pd.DataFrame:
    """Catalog rows merged with on-disk artifact availability."""
    if catalog is not None:
        cat = catalog
    elif catalog_csv is not None:
        cat = load_experiment_catalog_csv(catalog_csv)
    else:
        cat = experiment_catalog_for_artifacts()
    root = base or default_artifacts_dir()
    rows = []
    for _, row in cat.iterrows():
        c, p, v = str(row["country"]), str(row["province"]), str(row["variety"])
        path = artifact_path(c, p, v, base=root)
        exists = path.is_file()
        rows.append(
            {
                "country": c,
                "province": p,
                "variety": v,
                "n_samples": int(row.get("n_samples", 0)),
                "has_artifact": exists,
                "artifact_path": str(path) if exists else "",
            }
        )
    return pd.DataFrame(rows)


def load_artifact(path: Path | str) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_artifact_for_slice(
    country: str,
    province: str,
    variety: str,
    *,
    base: Path | None = None,
) -> dict[str, Any] | None:
    if not slice_in_experiment_artifacts(country, province, variety):
        return None
    path = artifact_path(country, province, variety, base=base)
    if not path.is_file():
        return None
    return load_artifact(path)


def get_intervals(artifact: dict[str, Any]) -> list[dict[str, Any]]:
    """Aligned predicted ratings (0–100 mean per ssp × year), rebuilt from runs."""
    from wineclimate.winemag.rating_aggregate import build_prediction_intervals

    runs = artifact.get("meteorologist_runs") or []
    if runs:
        return build_prediction_intervals(runs)
    intervals = artifact.get("intervals")
    if isinstance(intervals, list) and intervals:
        return [i for i in intervals if isinstance(i, dict)]
    return []


def intervals_from_runs(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Synthesize aligned interval rows from meteorologist runs."""
    from wineclimate.winemag.rating_aggregate import build_prediction_intervals

    return build_prediction_intervals(runs)


def predictions_table(runs: list[dict[str, Any]]) -> pd.DataFrame:
    from wineclimate.winemag.rating_aggregate import align_predicted_rating

    rows: list[dict[str, Any]] = []
    for run in runs:
        ssp = run.get("ssp")
        for p in run.get("predictions") or []:
            if not isinstance(p, dict):
                continue
            rows.append(
                {
                    "ssp": ssp,
                    "year": p.get("year"),
                    "predicted_rating": align_predicted_rating(p.get("predicted_rating")),
                    "growth_suitability": p.get("growth_suitability"),
                    "confidence": p.get("confidence"),
                    "reasoning": (p.get("reasoning") or "")[:500],
                    "n_key_factors": len(p.get("key_factors") or []),
                }
            )
    return pd.DataFrame(rows)


def enriched_predictions_table(runs: list[dict[str, Any]]) -> pd.DataFrame:
    """Per (ssp, year) row with reasoning plus interval bands (mean, p10, p90, n_runs)."""
    pdf = predictions_table(runs)
    if pdf.empty:
        return pdf
    pdf = pdf.copy()
    pdf["year"] = pd.to_numeric(pdf["year"], errors="coerce")
    intervals = pd.DataFrame(intervals_from_runs(runs))
    if intervals.empty:
        return pdf
    intervals = intervals.copy()
    intervals["year"] = pd.to_numeric(intervals["year"], errors="coerce")
    interval_cols = [
        c
        for c in (
            "n_runs",
            "rating_mean",
            "rating_p10",
            "rating_p90",
            "suitability_mean",
            "suitability_p10",
            "suitability_p90",
        )
        if c in intervals.columns
    ]
    deduped = pdf.sort_values(["ssp", "year"]).drop_duplicates(subset=["ssp", "year"], keep="first")
    return deduped.merge(
        intervals[["ssp", "year"] + interval_cols],
        on=["ssp", "year"],
        how="left",
    )


def rating_at_year(intervals: list[dict], year: int = 2080) -> dict[str, float]:
    out: dict[str, float] = {}
    for row in intervals:
        if int(row.get("year", 0)) != year:
            continue
        ssp = str(row.get("ssp", ""))
        val = row.get("rating_mean")
        if val is not None:
            out[ssp] = float(val)
    return out


def assess_artifact(artifact: dict[str, Any]) -> pd.DataFrame:
    runs = extract_runs_from_artifact(artifact)
    ssp_score, ssp_warnings = score_ssp_consistency(runs)
    rows = []
    for run in runs:
        retrieval = run.get("retrieval") or {}
        passages = retrieval.get("passages") if isinstance(retrieval, dict) else []
        rids = {str(p.get("id")) for p in passages if isinstance(p, dict) and p.get("id")}
        a = assess_meteorologist_understanding(run, retrieval_ids=rids, require_retrieval=False)
        if ssp_score is not None:
            a.ssp_consistency_score = ssp_score
            a.warnings.extend(ssp_warnings)
        rows.append(
            {
                "ssp": run.get("ssp"),
                "mechanism_score": a.mechanism_score,
                "evidence_score": a.evidence_score,
                "ssp_consistency_score": a.ssp_consistency_score,
                "total_score": a.total_score,
                "passed": a.passed,
                "warnings": "; ".join(a.warnings[:3]),
            }
        )
    return pd.DataFrame(rows)


def batch_summary_table(base: Path | None = None) -> pd.DataFrame:
    """One row per slice with 2080 ratings per SSP and understanding pass flag."""
    idx = index_artifacts(base)
    rows: list[dict[str, Any]] = []
    for _, row in idx.iterrows():
        rec: dict[str, Any] = {
            "country": row["country"],
            "province": row["province"],
            "variety": row["variety"],
            "n_samples": row["n_samples"],
            "has_artifact": row["has_artifact"],
        }
        if not row["has_artifact"]:
            rows.append(rec)
            continue
        try:
            art = load_artifact(row["artifact_path"])
            intervals = get_intervals(art)
            r2080 = rating_at_year(intervals, 2080)
            for ssp, val in r2080.items():
                rec[f"rating_2080_{ssp}"] = val
            if "rating_2080_ssp585" in rec and "rating_2080_ssp126" in rec:
                rec["delta_2080_585_vs_126"] = rec["rating_2080_ssp585"] - rec["rating_2080_ssp126"]
            assess = assess_artifact(art)
            passed_all = bool(assess["passed"].all()) if not assess.empty else False
            passed_any = bool(assess["passed"].any()) if not assess.empty else False
            rec["understanding_pass"] = passed_all
            rec["understanding_pass_all_ssp"] = passed_all
            rec["understanding_pass_any_ssp"] = passed_any
            rec["mechanism_min"] = int(assess["mechanism_score"].min()) if not assess.empty else None
        except (json.JSONDecodeError, OSError, KeyError):
            rec["load_error"] = True
        rows.append(rec)
    return pd.DataFrame(rows)
