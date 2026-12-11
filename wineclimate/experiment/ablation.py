"""Ablation study: climate OLS (train<pre-2017) vs LLM (full RAG vs no warming-harmful RAG)."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import pandas as pd

from config import FUTURE_TARGET_YEARS, SSP_SCENARIO_IDS
from wineclimate.agents.meteorologist_core import run_meteorologist
from wineclimate.agents.structurer_core import run_structurer
from wineclimate.data.world.align_future import align_future_to_catalog
from wineclimate.data.world.forecast_climate import climate_for_target_years
from wineclimate.data.world.loaders import load_future_climate, resolve_historical_climate_path
from wineclimate.experiment.baseline import (
    ABLATION_EVAL_YEARS,
    ABLATION_TEST_YEARS,
    ABLATION_TRAIN_BEFORE_YEAR,
    baselines_by_year_and_ssp,
    climate_ols_predictions,
)
from wineclimate.experiment.holdout_slices import (
    DEFAULT_HOLDOUT_ACTUAL_CSV,
    DEFAULT_SLICE_CSV,
    holdout_coverage_summary,
    load_eval_year_climate,
)
from wineclimate.winemag.dashboard_artifacts import BLIND_VALIDATION_P10P90_ARTIFACTS_DIR
from wineclimate.experiment.understanding import extract_runs_from_artifact
from wineclimate.paths import project_root
from wineclimate.winemag.constants import HOLDOUT_YEARS
from wineclimate.winemag.dashboard_artifacts import (
    default_artifacts_dir,
    index_artifacts,
    load_artifact_for_slice,
)
from wineclimate.winemag.rating_aggregate import align_predicted_rating

AblationVariant = Literal["full_rag", "no_warming_harmful_rag"]
AblationMethod = Literal["climate_ols", "llm_full_rag", "llm_no_warming_harmful_rag"]

DEFAULT_PILOT_SLICES: list[tuple[str, str, str]] = [
    ("US", "Oregon", "Pinot Noir"),
    ("France", "Bordeaux", "Cabernet Sauvignon"),
    ("Argentina", "Mendoza Province", "Malbec"),
    ("Australia", "South Australia", "Shiraz"),
    ("Spain", "Northern Spain", "Tempranillo"),
]

EVAL_YEARS = ABLATION_EVAL_YEARS
TEST_YEARS = ABLATION_TEST_YEARS
TRAIN_BEFORE_YEAR = ABLATION_TRAIN_BEFORE_YEAR


@dataclass
class AblationSliceResult:
    country: str
    province: str
    variety: str
    structurer: dict[str, Any]
    baseline_rows: list[dict[str, Any]] = field(default_factory=list)
    llm_runs: dict[AblationVariant, list[dict[str, Any]]] = field(default_factory=dict)
    rag_excluded: dict[str, list[str]] = field(default_factory=dict)
    eval_metrics: dict[str, dict[str, float | int | None]] = field(default_factory=dict)
    llm_source: dict[str, str] = field(default_factory=dict)
    observed_eval: dict[int, float] = field(default_factory=dict)
    eval_gs_by_year: dict[int, tuple[float, float]] = field(default_factory=dict)

    @property
    def slice_key(self) -> str:
        return f"{self.country}/{self.province}/{self.variety}"


def _future_by_ssp(country: str, province: str) -> dict[str, dict[int, dict]]:
    out: dict[str, dict[int, dict]] = {}
    for ssp in SSP_SCENARIO_IDS:
        fut = align_future_to_catalog(load_future_climate(ssp))
        out[ssp] = climate_for_target_years(
            country, province, ssp, list(FUTURE_TARGET_YEARS), future_df=fut
        )
    return out


def _observed_ratings(yearly_series: list[dict[str, Any]]) -> dict[int, float]:
    return {
        int(r["year"]): float(r["rating_mean"])
        for r in yearly_series
        if isinstance(r, dict) and r.get("year") is not None and r.get("rating_mean") is not None
    }


def _yearly_for_ols(yearly_series: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Exclude eval holdout vintages from OLS fitting (blind protocol)."""
    eval_set = set(EVAL_YEARS)
    return [
        r
        for r in yearly_series
        if isinstance(r, dict) and r.get("year") is not None and int(r["year"]) not in eval_set
    ]


def rating_error_metrics(
    predicted: dict[int, float],
    observed: dict[int, float],
    years: tuple[int, ...] | list[int],
) -> dict[str, float | int | None]:
    """MAE / RMSE over available (year, obs) pairs."""
    errs: list[float] = []
    for yr in years:
        if yr not in predicted or yr not in observed:
            continue
        errs.append(float(predicted[yr]) - float(observed[yr]))
    if not errs:
        return {"mae": None, "rmse": None, "n_years": 0}
    ae = [abs(e) for e in errs]
    return {
        "mae": sum(ae) / len(ae),
        "rmse": math.sqrt(sum(e * e for e in errs) / len(errs)),
        "n_years": len(errs),
    }


def holdout_climate_ols_mae(
    yearly_series: list[dict[str, Any]],
    country: str,
    *,
    train_before: int = TRAIN_BEFORE_YEAR,
    eval_years: tuple[int, ...] = EVAL_YEARS,
) -> float | None:
    """Backward-compatible wrapper: OOS MAE on eval years."""
    obs = _observed_ratings(yearly_series)
    preds = climate_ols_predictions(
        yearly_series, country, eval_years, train_before=train_before
    )
    m = rating_error_metrics(preds, obs, eval_years)
    return m["mae"]  # type: ignore[return-value]


def _llm_predictions_by_year(run: dict[str, Any]) -> dict[int, float]:
    out: dict[int, float] = {}
    for pred in run.get("predictions") or []:
        if not isinstance(pred, dict) or pred.get("year") is None:
            continue
        rating = align_predicted_rating(pred.get("predicted_rating"))
        if rating is not None:
            out[int(pred["year"])] = float(rating)
    return out


def _rating_at_year(run: dict[str, Any] | None, year: int) -> float | None:
    if not run:
        return None
    return _llm_predictions_by_year(run).get(year)


def _eval_gs_for_ols(
    eval_gs_by_year: dict[int, tuple[float, float]] | None,
) -> dict[int, tuple[float | None, float | None]] | None:
    if not eval_gs_by_year:
        return None
    return {yr: (temp, prec) for yr, (temp, prec) in eval_gs_by_year.items()}


def _compute_slice_eval_metrics(
    yearly_series: list[dict[str, Any]],
    country: str,
    llm_runs: dict[AblationVariant, list[dict[str, Any]]],
    *,
    observed_eval: dict[int, float] | None = None,
    eval_gs_by_year: dict[int, tuple[float, float]] | None = None,
) -> dict[str, dict[str, float | int | None]]:
    obs = observed_eval if observed_eval else _observed_ratings(yearly_series)
    train_yearly = _yearly_for_ols(yearly_series)
    ols_preds = climate_ols_predictions(
        train_yearly,
        country,
        EVAL_YEARS,
        future_gs_by_year=_eval_gs_for_ols(eval_gs_by_year),
        train_before=TRAIN_BEFORE_YEAR,
    )
    metrics: dict[str, dict[str, float | int | None]] = {
        "climate_ols": rating_error_metrics(ols_preds, obs, EVAL_YEARS),
    }
    for variant, runs in llm_runs.items():
        method = "llm_full_rag" if variant == "full_rag" else "llm_no_warming_harmful_rag"
        # Pool eval across SSPs (same observed ratings; LLM may differ by scenario).
        pooled_preds: dict[int, list[float]] = {y: [] for y in EVAL_YEARS}
        for run in runs:
            for yr, val in _llm_predictions_by_year(run).items():
                if yr in pooled_preds:
                    pooled_preds[yr].append(val)
        avg_preds = {
            yr: sum(vals) / len(vals) for yr, vals in pooled_preds.items() if vals
        }
        metrics[method] = rating_error_metrics(avg_preds, obs, EVAL_YEARS)
        for run in runs:
            ssp = str(run.get("ssp", ""))
            if not ssp:
                continue
            key = f"{method}_{ssp}"
            metrics[key] = rating_error_metrics(
                _llm_predictions_by_year(run), obs, EVAL_YEARS
            )
    return metrics


def default_ablation_artifacts_dir() -> Path:
    """Strict blind 5-run artifacts (same default as ``validation.md`` / dashboard)."""
    return default_artifacts_dir()


def load_llm_runs_from_artifacts(
    country: str,
    province: str,
    variety: str,
    *,
    artifacts_dir: Path,
) -> list[dict[str, Any]] | None:
    art = load_artifact_for_slice(country, province, variety, base=artifacts_dir)
    if not art:
        return None
    runs = extract_runs_from_artifact(art)
    return runs or None


def run_ablation_slice(
    country: str,
    province: str,
    variety: str,
    *,
    ssps: list[str] | None = None,
    model_key: str | None = None,
    artifacts_dir: Path | None = None,
    ablation_artifacts_dir: Path | None = None,
    use_artifact_llm: bool = True,
    run_llm_full: bool = False,
    run_llm_ablation: bool = False,
    observed_eval: dict[int, float] | None = None,
) -> AblationSliceResult:
    """Fresh OOS climate OLS + LLM from on-disk artifacts (no API by default)."""
    ssps = ssps or list(SSP_SCENARIO_IDS)
    art_dir = artifacts_dir or default_ablation_artifacts_dir()
    ab_art_dir = ablation_artifacts_dir

    st = run_structurer(country, province, variety)
    structurer = st.model_dump(mode="json")
    yearly = structurer.get("yearly_series") or []
    country_name = country

    future_by_ssp = _future_by_ssp(country, province)
    eval_gs = load_eval_year_climate(country, province, variety)
    eval_test_years = list(EVAL_YEARS) + list(TEST_YEARS)
    baseline_rows = baselines_by_year_and_ssp(
        structurer,
        future_by_ssp,
        years=eval_test_years,
        train_before=TRAIN_BEFORE_YEAR,
        historical_gs_by_year=_eval_gs_for_ols(eval_gs),
    )

    result = AblationSliceResult(
        country=country,
        province=province,
        variety=variety,
        structurer=structurer,
        baseline_rows=baseline_rows,
        eval_gs_by_year=eval_gs,
    )

    if use_artifact_llm:
        full_runs = load_llm_runs_from_artifacts(
            country, province, variety, artifacts_dir=art_dir
        )
        if full_runs:
            result.llm_runs["full_rag"] = full_runs
            result.llm_source["full_rag"] = str(art_dir)

    if ab_art_dir is not None:
        ab_runs = load_llm_runs_from_artifacts(
            country, province, variety, artifacts_dir=ab_art_dir
        )
        if ab_runs:
            result.llm_runs["no_warming_harmful_rag"] = ab_runs
            result.llm_source["no_warming_harmful_rag"] = str(ab_art_dir)
            for run in ab_runs:
                ab = run.get("ablation") or {}
                result.rag_excluded.setdefault("no_warming_harmful_rag", []).extend(
                    ab.get("excluded_passage_ids") or []
                )
            result.rag_excluded["no_warming_harmful_rag"] = sorted(
                set(result.rag_excluded.get("no_warming_harmful_rag", []))
            )

    if run_llm_full and "full_rag" not in result.llm_runs:
        runs = []
        for ssp in ssps:
            runs.append(
                run_meteorologist(
                    st,
                    ssp=ssp,
                    target_years=list(FUTURE_TARGET_YEARS),
                    model_key=model_key,
                    skip_experiment_gate=True,
                ).model_dump(mode="json")
            )
        result.llm_runs["full_rag"] = runs
        result.llm_source["full_rag"] = "live_llm"

    if run_llm_ablation:
        runs = []
        excluded_ids: list[str] = []
        for ssp in ssps:
            run = run_meteorologist(
                st,
                ssp=ssp,
                target_years=list(FUTURE_TARGET_YEARS),
                model_key=model_key,
                skip_experiment_gate=True,
                rag_ablation="no_warming_harmful_rag",
            ).model_dump(mode="json")
            runs.append(run)
            ab = run.get("ablation") or {}
            excluded_ids.extend(ab.get("excluded_passage_ids") or [])
        result.llm_runs["no_warming_harmful_rag"] = runs
        result.rag_excluded["no_warming_harmful_rag"] = sorted(set(excluded_ids))
        result.llm_source["no_warming_harmful_rag"] = "live_llm"

    if observed_eval:
        result.observed_eval = dict(observed_eval)
    result.eval_metrics = _compute_slice_eval_metrics(
        yearly,
        country_name,
        result.llm_runs,
        observed_eval=result.observed_eval or None,
        eval_gs_by_year=result.eval_gs_by_year or None,
    )
    return result


def build_eval_long_table(results: list[AblationSliceResult]) -> pd.DataFrame:
    """Per-slice eval metrics (2017–2020, train<pre-2017)."""
    rows: list[dict[str, Any]] = []
    for res in results:
        for method, m in res.eval_metrics.items():
            if "_" in method and method.split("_")[-1] in SSP_SCENARIO_IDS:
                continue  # skip per-ssp detail in long table
            rows.append(
                {
                    "country": res.country,
                    "province": res.province,
                    "variety": res.variety,
                    "method": method,
                    "mae": m.get("mae"),
                    "rmse": m.get("rmse"),
                    "n_eval_years": m.get("n_years"),
                }
            )
    return pd.DataFrame(rows)


def build_test_long_table(results: list[AblationSliceResult]) -> pd.DataFrame:
    """Forecast comparison on test years 2030–2080 (no rating ground truth)."""
    rows: list[dict[str, Any]] = []
    for res in results:
        bl_index = {(r["ssp"], r["year"]): r for r in res.baseline_rows}
        for ssp in SSP_SCENARIO_IDS:
            full_run = next(
                (r for r in res.llm_runs.get("full_rag", []) if str(r.get("ssp")) == ssp),
                None,
            )
            ab_run = next(
                (r for r in res.llm_runs.get("no_warming_harmful_rag", []) if str(r.get("ssp")) == ssp),
                None,
            )
            for yr in TEST_YEARS:
                bl = bl_index.get((ssp, yr), {})
                ols = bl.get("baseline_climate_ols")
                llm_f = _rating_at_year(full_run, yr)
                llm_a = _rating_at_year(ab_run, yr)
                rows.append(
                    {
                        "country": res.country,
                        "province": res.province,
                        "variety": res.variety,
                        "ssp": ssp,
                        "year": yr,
                        "split": "test",
                        "climate_ols": ols,
                        "llm_full_rag": llm_f,
                        "llm_no_warming_harmful_rag": llm_a,
                        "llm_full_minus_ols": (
                            float(llm_f) - float(ols)
                            if llm_f is not None and ols is not None
                            else None
                        ),
                        "llm_ablation_minus_full": (
                            float(llm_a) - float(llm_f)
                            if llm_a is not None and llm_f is not None
                            else None
                        ),
                        "future_gs_temp_c": bl.get("future_gs_temp_c"),
                    }
                )
    return pd.DataFrame(rows)


def build_eval_detail_long_table(results: list[AblationSliceResult]) -> pd.DataFrame:
    """Year-level eval rows where observed ratings exist."""
    rows: list[dict[str, Any]] = []
    for res in results:
        yearly = res.structurer.get("yearly_series") or []
        obs = res.observed_eval or _observed_ratings(yearly)
        country = res.country
        ols_preds = climate_ols_predictions(
            _yearly_for_ols(yearly),
            country,
            EVAL_YEARS,
            future_gs_by_year=_eval_gs_for_ols(res.eval_gs_by_year or None),
            train_before=TRAIN_BEFORE_YEAR,
        )
        for yr in EVAL_YEARS:
            if yr not in obs:
                continue
            row: dict[str, Any] = {
                "country": res.country,
                "province": res.province,
                "variety": res.variety,
                "year": yr,
                "split": "eval",
                "observed_rating": obs[yr],
                "climate_ols": ols_preds.get(yr),
            }
            for variant, key in (
                ("full_rag", "llm_full_rag"),
                ("no_warming_harmful_rag", "llm_no_warming_harmful_rag"),
            ):
                runs = res.llm_runs.get(variant, [])
                vals = [_rating_at_year(r, yr) for r in runs]
                vals = [v for v in vals if v is not None]
                row[key] = sum(vals) / len(vals) if vals else None
            rows.append(row)
    return pd.DataFrame(rows)


def _aggregate_eval(eval_df: pd.DataFrame) -> pd.DataFrame:
    if eval_df.empty:
        return pd.DataFrame()
    agg = (
        eval_df.groupby("method", as_index=False)
        .agg(
            mean_mae=("mae", "mean"),
            median_mae=("mae", "median"),
            mean_rmse=("rmse", "mean"),
            n_slices=("variety", "count"),
            n_with_eval=("n_eval_years", lambda s: int((s > 0).sum())),
        )
        .sort_values("method")
    )
    return agg


def _llm_beats_ols_rate(eval_df: pd.DataFrame) -> float | None:
    wide = eval_df.pivot_table(
        index=["country", "province", "variety"],
        columns="method",
        values="mae",
        aggfunc="first",
    )
    if "climate_ols" not in wide.columns or "llm_full_rag" not in wide.columns:
        return None
    sub = wide.dropna(subset=["climate_ols", "llm_full_rag"])
    if sub.empty:
        return None
    wins = (sub["llm_full_rag"] < sub["climate_ols"]).sum()
    return float(wins) / len(sub)


def format_ablation_md(
    results: list[AblationSliceResult],
    eval_df: pd.DataFrame,
    eval_detail_df: pd.DataFrame,
    test_df: pd.DataFrame,
    *,
    model_key: str | None = None,
    n_catalog: int | None = None,
    artifacts_dir: Path | str | None = None,
    n_artifacts_available: int | None = None,
    coverage: dict[str, int] | None = None,
) -> str:
    agg = _aggregate_eval(eval_df)
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    hist_path = resolve_historical_climate_path()

    lines = [
        "# Ablation experiment results",
        "",
        f"_Generated: {ts}_",
        "",
        "## Protocol",
        "",
        "| Split | Years | Fitting | Ground truth |",
        "|-------|-------|---------|--------------|",
        f"| **Train** | &lt; {TRAIN_BEFORE_YEAR} | OLS `rating ~ gs_temp + gs_prec` | In-sample history |",
        f"| **Eval** | {', '.join(str(y) for y in EVAL_YEARS)} | Same OLS (train &lt; {TRAIN_BEFORE_YEAR}) | Holdout CSV `rating_mean`; GS from holdout CSV |",
        f"| **Test** | {', '.join(str(y) for y in TEST_YEARS)} | Same OLS + CMIP6 GS | None (forecast only) |",
        "",
        "### Data sources (same as `validation.md`)",
        "",
        f"- Blind artifacts: `{artifacts_dir or BLIND_VALIDATION_P10P90_ARTIFACTS_DIR}`"
        + (f" ({n_artifacts_available} on disk)" if n_artifacts_available is not None else ""),
        f"- Actual ratings: `{DEFAULT_HOLDOUT_ACTUAL_CSV}` (2017–2020 holdout review rows)",
        f"- Slice scope: `{DEFAULT_SLICE_CSV}` ∩ holdout rows",
        "- Blind structurer: `WINEMAG_USE_HOLDOUT_HISTORICAL=0` (no holdout years in history)",
        f"- Historical CSV (OLS climate): `{hist_path}`",
        "",
        f"- Pairs in this run: **{len(results)}**"
        + (f" / {n_catalog}" if n_catalog else ""),
    ]
    if coverage:
        lines.append(
            f"- Holdout coverage: **{coverage['n_slices']}** slices, "
            f"**{coverage['n_slice_years']}** slice-years, "
            f"**{coverage['n_reviews']}** reviews, "
            f"**{coverage['n_comparisons']}** comparisons (×3 SSP)"
        )
    lines.extend(
        [
        f"- LLM loaded from artifacts: **{sum(1 for r in results if r.llm_runs.get('full_rag'))}** slices",
        f"- LLM ablation (no warming-harmful RAG): **{sum(1 for r in results if r.llm_runs.get('no_warming_harmful_rag'))}** slices",
        f"- Live LLM model key (only if `--run-llm-*`): `{model_key or 'n/a'}`",
        ]
    )
    lines.extend(
        [
            "",
            "### Methods",
            "",
            "1. **climate_ols** — pure statistical baseline.",
            "2. **llm_full_rag** — Meteorologist with full RAG.",
            "3. **llm_no_warming_harmful_rag** — LLM with warming-harmful RAG passages removed.",
            "",
            "## Eval aggregate (2017–2020, MAE ↓ better)",
            "",
        ]
    )

    if agg.empty:
        lines.append("_No eval metrics (missing holdout years or LLM runs)._")
    else:
        lines.extend(
            [
                "| Method | Mean MAE | Median MAE | Mean RMSE | Slices w/ eval |",
                "|--------|----------|------------|-----------|----------------|",
            ]
        )
        for _, r in agg.iterrows():
            lines.append(
                f"| {r['method']} | {_fmt(r['mean_mae'])} | {_fmt(r['median_mae'])} | "
                f"{_fmt(r['mean_rmse'])} | {int(r['n_with_eval'])}/{int(r['n_slices'])} |"
            )
        beat = _llm_beats_ols_rate(eval_df)
        if beat is not None:
            lines.extend(
                [
                    "",
                    f"**LLM full RAG beats climate OLS (per-slice MAE):** "
                    f"{beat * 100:.1f}% of slices with eval data.",
                ]
            )

    lines.extend(["", "## Eval per slice", "", "| Slice | OLS MAE | LLM full MAE | LLM ablation MAE | n years |", "|-------|---------|--------------|------------------|---------|"])
    if eval_df.empty:
        lines.append("| — | — | — | — | — |")
    else:
        for res in results:
            label = f"{res.country} / {res.province} / {res.variety}"
            m = res.eval_metrics
            ols = m.get("climate_ols", {})
            full = m.get("llm_full_rag", {})
            ab = m.get("llm_no_warming_harmful_rag", {})
            lines.append(
                f"| {label} | {_fmt(ols.get('mae'))} | {_fmt(full.get('mae'))} | "
                f"{_fmt(ab.get('mae'))} | {ols.get('n_years', 0)} |"
            )

    lines.extend(
        [
            "",
            "## Test forecasts — 2080 snapshot (2030–2080 CMIP6, no rating truth)",
            "",
            "| Slice | SSP | climate_ols | llm_full | llm_ablation | Δ(LLM−OLS) | Δ(ablation−full) |",
            "|-------|-----|-------------|----------|--------------|------------|------------------|",
        ]
    )
    if test_df.empty:
        lines.append("| — | — | — | — | — | — | — |")
    else:
        t2080 = test_df[test_df["year"] == 2080] if "year" in test_df.columns else test_df
        for _, row in t2080.sort_values(["country", "province", "variety", "ssp"]).iterrows():
            label = f"{row['country']} / {row['province']} / {row['variety']}"
            lines.append(
                f"| {label} | {row['ssp']} | {_fmt(row.get('climate_ols'))} | "
                f"{_fmt(row.get('llm_full_rag'))} | {_fmt(row.get('llm_no_warming_harmful_rag'))} | "
                f"{_fmt(row.get('llm_full_minus_ols'))} | {_fmt(row.get('llm_ablation_minus_full'))} |"
            )

    if not test_df.empty and "llm_full_minus_ols" in test_df.columns:
        sub = test_df[test_df["year"] == 2080].dropna(subset=["llm_full_minus_ols"])
        if not sub.empty:
            lines.extend(
                [
                    "",
                    "### Test summary (2080)",
                    "",
                    f"- Mean Δ(LLM full − OLS) @2080: **{_fmt(sub['llm_full_minus_ols'].mean())}**",
                    f"- Mean Δ(LLM ablation − full) @2080: **{_fmt(sub['llm_ablation_minus_full'].mean())}**",
                ]
            )

    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- **Eval**: compares predicted vs observed ratings on holdout vintages; primary evidence for LLM incremental value.",
            "- **Test**: compares forecast levels under CMIP6; no MAE (no observed future ratings).",
            "- **RAG ablation**: if ablation MAE &gt; full MAE on eval, or 2080 ablation &gt; full, removed literature pulled ratings down.",
            "",
            "## Artifacts",
            "",
            "- `ablation_eval.csv` — per-slice eval metrics",
            "- `ablation_eval_detail.csv` — year-level eval predictions",
            "- `ablation_test_long.csv` — test-year forecasts (2030–2080)",
            "- `ablation_raw.json` — full run payload",
            "",
        ]
    )
    return "\n".join(lines)


def _fmt(val: Any) -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return "—"
    try:
        return f"{float(val):.2f}"
    except (TypeError, ValueError):
        return str(val)


def write_ablation_outputs(
    results: list[AblationSliceResult],
    out_dir: Path | None = None,
    *,
    model_key: str | None = None,
    n_catalog: int | None = None,
    artifacts_dir: Path | None = None,
    coverage: dict[str, int] | None = None,
) -> dict[str, Path]:
    root = Path(out_dir or (project_root() / "outputs" / "reports" / "ablation"))
    root.mkdir(parents=True, exist_ok=True)

    eval_df = build_eval_long_table(results)
    eval_detail_df = build_eval_detail_long_table(results)
    test_df = build_test_long_table(results)

    paths: dict[str, Path] = {}
    paths["eval_csv"] = root / "ablation_eval.csv"
    paths["eval_detail_csv"] = root / "ablation_eval_detail.csv"
    paths["test_csv"] = root / "ablation_test_long.csv"
    eval_df.to_csv(paths["eval_csv"], index=False)
    eval_detail_df.to_csv(paths["eval_detail_csv"], index=False)
    test_df.to_csv(paths["test_csv"], index=False)

    paths["ablation_md"] = root / "ablation.md"
    art_dir = artifacts_dir or default_ablation_artifacts_dir()
    n_art = None
    if art_dir.is_dir():
        n_art = int(index_artifacts(art_dir)["has_artifact"].sum())

    paths["ablation_md"].write_text(
        format_ablation_md(
            results,
            eval_df,
            eval_detail_df,
            test_df,
            model_key=model_key,
            n_catalog=n_catalog,
            artifacts_dir=art_dir,
            n_artifacts_available=n_art,
            coverage=coverage,
        ),
        encoding="utf-8",
    )

    payload = {
        "protocol": {
            "train_before_year": TRAIN_BEFORE_YEAR,
            "eval_years": list(EVAL_YEARS),
            "test_years": list(TEST_YEARS),
            "holdout_years": list(HOLDOUT_YEARS),
        },
        "slices": [
            {
                "country": r.country,
                "province": r.province,
                "variety": r.variety,
                "eval_metrics": r.eval_metrics,
                "rag_excluded": r.rag_excluded,
                "llm_source": r.llm_source,
                "baseline_rows": r.baseline_rows,
                "llm_runs": r.llm_runs,
            }
            for r in results
        ],
    }
    paths["raw_json"] = root / "ablation_raw.json"
    paths["raw_json"].write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    return paths


# Backward-compatible aliases for older scripts/tests
build_ablation_comparison_rows = build_test_long_table
build_ablation_summary = build_eval_long_table
format_ablation_report_md = format_ablation_md
