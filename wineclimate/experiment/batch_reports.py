"""P0 batch experiment reports: understanding, benchmark CSV, baselines."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd

from config import FUTURE_TARGET_YEARS, SSP_SCENARIO_IDS
from wineclimate.data.world.align_future import align_future_to_catalog
from wineclimate.data.world.forecast_climate import climate_for_target_years
from wineclimate.data.world.loaders import load_future_climate
from wineclimate.experiment.baseline import baselines_by_year_and_ssp
from wineclimate.experiment.manifest import build_experiment_manifest
from wineclimate.experiment.understanding import (
    UnderstandingRubric,
    assess_meteorologist_understanding,
    extract_runs_from_artifact,
    score_ssp_consistency,
)
from wineclimate.paths import project_root
from wineclimate.winemag.rating_aggregate import align_predicted_rating
from wineclimate.terroir.geo import slice_geo_from_structurer
from wineclimate.winemag.dashboard_artifacts import (
    default_artifacts_dir,
    index_artifacts,
    load_artifact,
)


def _artifact_geo(artifact: dict[str, Any]) -> dict[str, float | None]:
    """``lat``, ``lon``, ``alt_m`` from artifact ``geo`` block or structurer."""
    geo = artifact.get("geo")
    if isinstance(geo, dict) and geo.get("lat") is not None:
        return {
            "lat": geo.get("lat"),
            "lon": geo.get("lon"),
            "alt_m": geo.get("alt_m"),
        }
    return slice_geo_from_structurer(artifact.get("structurer") or {})


def _aligned_predicted_rating(value: Any) -> float | None:
    return align_predicted_rating(value) if value is not None else None


def _retrieval_ids(run: dict[str, Any]) -> set[str]:
    retrieval = run.get("retrieval") or {}
    passages = retrieval.get("passages") if isinstance(retrieval, dict) else []
    return {str(p.get("id")) for p in passages or [] if isinstance(p, dict) and p.get("id")}


def _missing_retrieval_proof_issue(run: dict[str, Any]) -> bool:
    """True when stored validation_issues include RAG proof citation failures."""
    issues = run.get("validation_issues") or []
    if not isinstance(issues, list):
        return False
    text = " ".join(str(i) for i in issues).lower()
    return "retrieval id" in text or "retrieved passage id" in text


def _proof_has_retrieval(run: dict[str, Any]) -> bool:
    for claim in (run.get("proof") or {}).get("claims") or []:
        if not isinstance(claim, dict):
            continue
        for ev in claim.get("evidence") or []:
            if isinstance(ev, dict) and ev.get("type") == "retrieval" and ev.get("ref"):
                return True
    return False


def _mean(values: list[float]) -> float:
    vals = [float(v) for v in values if v is not None]
    return sum(vals) / len(vals) if vals else 0.0


def evaluate_all_artifacts(
    artifacts_dir: Path | None = None,
) -> dict[str, Any]:
    """Full-catalog understanding report."""
    base = artifacts_dir or default_artifacts_dir()
    idx = index_artifacts(base)
    rubric = UnderstandingRubric()
    run_rows: list[dict[str, Any]] = []
    slice_rows: list[dict[str, Any]] = []
    warning_counter: Counter[str] = Counter()

    for _, cat_row in idx[idx["has_artifact"]].iterrows():
        art = load_artifact(cat_row["artifact_path"])
        runs = extract_runs_from_artifact(art)
        ssp_score, ssp_warnings = score_ssp_consistency(runs)
        run_results = []
        for run in runs:
            rids = _retrieval_ids(run)
            a = assess_meteorologist_understanding(run, retrieval_ids=rids, require_retrieval=False)
            if ssp_score is not None:
                a.ssp_consistency_score = ssp_score
                a.warnings.extend(ssp_warnings)
            item = a.as_dict()
            item.update(
                {
                    "country": run.get("country") or cat_row["country"],
                    "province": run.get("province") or cat_row["province"],
                    "variety": run.get("variety") or cat_row["variety"],
                    "ssp": run.get("ssp"),
                    "validation_ok": bool(run.get("validation_ok", True)),
                    "validation_issues": list(run.get("validation_issues") or []),
                    "missing_retrieval_proof": _missing_retrieval_proof_issue(run),
                    "proof_has_retrieval": _proof_has_retrieval(run),
                    "n_variety_recommendations": len(run.get("variety_recommendations_2080") or []),
                }
            )
            run_rows.append(item)
            run_results.append(item)
            for w in item["warnings"]:
                warning_counter[w.split(":")[0] if ":" in w else w] += 1

        slice_pass_all = all(r["passed"] for r in run_results) if run_results else False
        slice_pass_any = any(r["passed"] for r in run_results) if run_results else False
        geo = _artifact_geo(art)
        slice_rows.append(
            {
                "country": cat_row["country"],
                "province": cat_row["province"],
                "variety": cat_row["variety"],
                "lat": geo.get("lat"),
                "lon": geo.get("lon"),
                "alt_m": geo.get("alt_m"),
                "n_samples": int(cat_row["n_samples"]),
                "artifact_path": cat_row["artifact_path"],
                "n_runs": len(run_results),
                "passed_all_ssp": slice_pass_all,
                "passed_any_ssp": slice_pass_any,
                "mechanism_min": min((r["mechanism_score"] for r in run_results), default=0),
                "evidence_min": min((r["evidence_score"] for r in run_results), default=0),
                "reasoning_present_rate_mean": _mean(
                    [r.get("reasoning_present_rate", 0.0) for r in run_results]
                ),
                "climate_number_rate_mean": _mean(
                    [r.get("climate_number_rate", 0.0) for r in run_results]
                ),
                "proof_citation_rate_mean": _mean(
                    [r.get("proof_citation_rate", 0.0) for r in run_results]
                ),
                "chemistry_warning_count": sum(
                    int(r.get("chemistry_warning_count", 0)) for r in run_results
                ),
                "warnings_union": list({w for r in run_results for w in r["warnings"]})[:8],
            }
        )

    missing = idx[~idx["has_artifact"]]
    n_slices = len(idx)
    n_have = int(idx["has_artifact"].sum())
    n_runs = len(run_rows)
    reasoning_rates = [r.get("reasoning_present_rate", 0.0) for r in run_rows]
    climate_number_rates = [r.get("climate_number_rate", 0.0) for r in run_rows]
    proof_citation_rates = [r.get("proof_citation_rate", 0.0) for r in run_rows]
    chemistry_warning_counts = [r.get("chemistry_warning_count", 0) for r in run_rows]
    return {
        "rubric_levels": rubric.levels,
        "n_catalog_slices": n_slices,
        "n_artifacts": n_have,
        "n_missing_artifacts": len(missing),
        "n_runs": n_runs,
        "slice_pass_all_ssp": sum(1 for s in slice_rows if s["passed_all_ssp"]),
        "slice_pass_any_ssp": sum(1 for s in slice_rows if s["passed_any_ssp"]),
        "run_pass_count": sum(1 for r in run_rows if r["passed"]),
        "run_proof_has_retrieval": sum(1 for r in run_rows if r.get("proof_has_retrieval")),
        "runs_missing_retrieval_proof": sum(1 for r in run_rows if r.get("missing_retrieval_proof")),
        "runs_validation_failed": sum(1 for r in run_rows if not r.get("validation_ok", True)),
        "runs_empty_variety_recommendations": sum(1 for r in run_rows if r.get("n_variety_recommendations", 0) == 0),
        "cot_metrics": {
            "reasoning_present_rate_mean": _mean(reasoning_rates),
            "climate_number_rate_mean": _mean(climate_number_rates),
            "proof_citation_rate_mean": _mean(proof_citation_rates),
            "chemistry_warning_count": sum(int(v) for v in chemistry_warning_counts),
            "runs_with_full_reasoning": sum(1 for v in reasoning_rates if float(v) >= 1.0),
            "runs_with_full_climate_numbers": sum(1 for v in climate_number_rates if float(v) >= 1.0),
            "runs_with_full_proof_citation": sum(1 for v in proof_citation_rates if float(v) >= 1.0),
        },
        "top_warnings": warning_counter.most_common(20),
        "runs": run_rows,
        "slices": slice_rows,
        "missing_slices": missing[["country", "province", "variety"]].to_dict("records"),
    }


def build_benchmark_long_table(artifacts_dir: Path | None = None) -> pd.DataFrame:
    """One row per (slice, ssp, year) with LLM + baselines."""
    base = artifacts_dir or default_artifacts_dir()
    idx = index_artifacts(base)
    rows: list[dict[str, Any]] = []

    fut_cache: dict[str, Any] = {}

    for _, cat_row in idx[idx["has_artifact"]].iterrows():
        art = load_artifact(cat_row["artifact_path"])
        structurer = art.get("structurer") or {}
        geo = _artifact_geo(art)
        country = cat_row["country"]
        province = cat_row["province"]
        variety = cat_row["variety"]

        future_by_ssp: dict[str, dict[int, dict]] = {}
        for ssp in SSP_SCENARIO_IDS:
            if ssp not in fut_cache:
                fut_cache[ssp] = align_future_to_catalog(load_future_climate(ssp))
            future_by_ssp[ssp] = climate_for_target_years(
                country, province, ssp, list(FUTURE_TARGET_YEARS), future_df=fut_cache[ssp]
            )

        baseline_rows = {
            (r["ssp"], r["year"]): r
            for r in baselines_by_year_and_ssp(structurer, future_by_ssp)
        }

        llm_by_ssp_year: dict[tuple[str, int], dict] = {}
        for run in extract_runs_from_artifact(art):
            ssp = str(run.get("ssp", ""))
            for pred in run.get("predictions") or []:
                if not isinstance(pred, dict) or pred.get("year") is None:
                    continue
                yr = int(pred["year"])
                llm_by_ssp_year[(ssp, yr)] = pred

        for ssp in SSP_SCENARIO_IDS:
            for yr in FUTURE_TARGET_YEARS:
                bl = baseline_rows.get((ssp, yr), {})
                pred = llm_by_ssp_year.get((ssp, yr), {})
                rows.append(
                    {
                        "country": country,
                        "province": province,
                        "variety": variety,
                        "lat": geo.get("lat"),
                        "lon": geo.get("lon"),
                        "alt_m": geo.get("alt_m"),
                        "n_samples": int(cat_row["n_samples"]),
                        "ssp": ssp,
                        "year": yr,
                        "llm_predicted_rating": _aligned_predicted_rating(pred.get("predicted_rating")),
                        "llm_growth_suitability": pred.get("growth_suitability"),
                        "llm_confidence": pred.get("confidence"),
                        "baseline_hist_mean": bl.get("baseline_hist_mean"),
                        "baseline_trend_linear": bl.get("baseline_trend_linear"),
                        "baseline_climate_ols": bl.get("baseline_climate_ols"),
                        "future_gs_temp_c": bl.get("future_gs_temp_c"),
                        "future_gs_prec_mm": bl.get("future_gs_prec_mm"),
                        "llm_minus_hist_mean": (
                            float(_aligned_predicted_rating(pred.get("predicted_rating")))
                            - float(bl["baseline_hist_mean"])
                            if pred.get("predicted_rating") is not None
                            and bl.get("baseline_hist_mean") is not None
                            else None
                        ),
                        "llm_minus_trend": (
                            float(_aligned_predicted_rating(pred.get("predicted_rating")))
                            - float(bl["baseline_trend_linear"])
                            if pred.get("predicted_rating") is not None
                            and bl.get("baseline_trend_linear") is not None
                            else None
                        ),
                        "llm_minus_climate_ols": (
                            float(_aligned_predicted_rating(pred.get("predicted_rating")))
                            - float(bl["baseline_climate_ols"])
                            if pred.get("predicted_rating") is not None
                            and bl.get("baseline_climate_ols") is not None
                            else None
                        ),
                    }
                )
    return pd.DataFrame(rows)


def build_benchmark_2080_wide(artifacts_dir: Path | None = None) -> pd.DataFrame:
    """Wide table: one row per slice, 2080 ratings + baselines + understanding."""
    base = artifacts_dir or default_artifacts_dir()
    idx = index_artifacts(base)
    understanding = evaluate_all_artifacts(base)
    slice_pass = {
        (s["country"], s["province"], s["variety"]): s
        for s in understanding["slices"]
    }
    long_df = build_benchmark_long_table(base)
    sub2080 = long_df[long_df["year"] == 2080].copy()

    wide_rows: list[dict[str, Any]] = []
    for (country, province, variety), grp in sub2080.groupby(["country", "province", "variety"]):
        rec: dict[str, Any] = {
            "country": country,
            "province": province,
            "variety": variety,
            "n_samples": int(grp["n_samples"].iloc[0]),
        }
        bl_static: dict[str, Any] | None = None
        for ssp in SSP_SCENARIO_IDS:
            g = grp[grp["ssp"] == ssp]
            if not g.empty:
                row = g.iloc[0]
                rec[f"llm_{ssp}"] = row.get("llm_predicted_rating")
                rec[f"baseline_climate_ols_{ssp}"] = row.get("baseline_climate_ols")
                if bl_static is None:
                    bl_static = {
                        "baseline_hist_mean": row.get("baseline_hist_mean"),
                        "baseline_trend_linear": row.get("baseline_trend_linear"),
                    }
        if bl_static:
            rec.update(bl_static)
        if "llm_ssp585" in rec and "llm_ssp126" in rec:
            if rec["llm_ssp585"] is not None and rec["llm_ssp126"] is not None:
                rec["llm_delta_585_126"] = float(rec["llm_ssp585"]) - float(rec["llm_ssp126"])
        sp = slice_pass.get((country, province, variety), {})
        rec["understanding_pass_all_ssp"] = sp.get("passed_all_ssp", False)
        rec["understanding_pass_any_ssp"] = sp.get("passed_any_ssp", False)
        wide_rows.append(rec)
    return pd.DataFrame(wide_rows)


def write_p0_reports(
    out_dir: Path | None = None,
    *,
    artifacts_dir: Path | None = None,
) -> dict[str, Path]:
    """Write all P0 outputs; return paths written."""
    root = Path(out_dir or (project_root() / "outputs" / "reports"))
    root.mkdir(parents=True, exist_ok=True)
    art = artifacts_dir or default_artifacts_dir()

    manifest = build_experiment_manifest(artifacts_dir=art)
    manifest_path = root / "experiment_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    understanding = evaluate_all_artifacts(art)
    understanding["experiment_manifest"] = str(manifest_path)
    u_json = root / "understanding_summary.json"
    u_json.write_text(json.dumps(understanding, indent=2, ensure_ascii=False), encoding="utf-8")

    u_md = root / "understanding_summary.md"
    u_md.write_text(_format_understanding_md(understanding, manifest), encoding="utf-8")

    long_df = build_benchmark_long_table(art)
    long_csv = root / "batch_benchmark_long.csv"
    long_df.to_csv(long_csv, index=False)

    wide_df = build_benchmark_2080_wide(art)
    wide_csv = root / "batch_benchmark_2080.csv"
    wide_df.to_csv(wide_csv, index=False)

    slices_csv = root / "understanding_by_slice.csv"
    pd.DataFrame(understanding["slices"]).to_csv(slices_csv, index=False)

    runs_csv = root / "understanding_by_run.csv"
    pd.DataFrame(understanding["runs"]).to_csv(runs_csv, index=False)

    return {
        "manifest": manifest_path,
        "understanding_json": u_json,
        "understanding_md": u_md,
        "benchmark_long": long_csv,
        "benchmark_2080": wide_csv,
        "understanding_slices": slices_csv,
        "understanding_runs": runs_csv,
    }


def _format_understanding_md(understanding: dict[str, Any], manifest: dict[str, Any]) -> str:
    lines = [
        "# Batch experiment — understanding quality report",
        "",
        f"Generated from **{understanding['n_artifacts']}** artifacts "
        f"({understanding['n_catalog_slices']} catalog slices).",
        "",
        "## Reproducibility",
        "",
        f"- Git: `{manifest.get('git', {}).get('commit', 'n/a')}` "
        f"(branch {manifest.get('git', {}).get('branch')}, dirty={manifest.get('git', {}).get('dirty')})",
        f"- LLM model key: `{manifest.get('llm', {}).get('model_key')}`",
        f"- Artifacts: `{manifest.get('artifacts', {}).get('directory')}`",
        "",
        "## Summary",
        "",
        f"| Metric | Value |",
        f"|--------|-------|",
        f"| Slices with artifact | {understanding['n_artifacts']} / {understanding['n_catalog_slices']} |",
        f"| Runs (3 SSP × slices) | {understanding['n_runs']} |",
        f"| Run PASS (rubric) | {understanding['run_pass_count']} / {understanding['n_runs']} |",
        f"| Slice PASS all SSP | {understanding['slice_pass_all_ssp']} |",
        f"| Slice PASS any SSP | {understanding['slice_pass_any_ssp']} |",
        f"| Runs with retrieval in proof | {understanding['run_proof_has_retrieval']} / {understanding['n_runs']} |",
        f"| Runs missing RAG proof citation (validation_issues) | {understanding.get('runs_missing_retrieval_proof', 0)} / {understanding['n_runs']} |",
        f"| Runs with any validation failure | {understanding.get('runs_validation_failed', 0)} / {understanding['n_runs']} |",
        f"| Runs empty variety_recommendations_2080 | {understanding['runs_empty_variety_recommendations']} |",
        "",
        "## CoT / Public Reasoning Trace Metrics",
        "",
        f"| Metric | Value |",
        f"|--------|-------|",
        f"| Mean reasoning present rate | {understanding.get('cot_metrics', {}).get('reasoning_present_rate_mean', 0.0):.2f} |",
        f"| Mean climate-number citation rate | {understanding.get('cot_metrics', {}).get('climate_number_rate_mean', 0.0):.2f} |",
        f"| Mean proof citation coverage | {understanding.get('cot_metrics', {}).get('proof_citation_rate_mean', 0.0):.2f} |",
        f"| Runs with all years containing reasoning | {understanding.get('cot_metrics', {}).get('runs_with_full_reasoning', 0)} / {understanding['n_runs']} |",
        f"| Runs with all years citing climate numbers | {understanding.get('cot_metrics', {}).get('runs_with_full_climate_numbers', 0)} / {understanding['n_runs']} |",
        f"| Chemistry warning count | {understanding.get('cot_metrics', {}).get('chemistry_warning_count', 0)} |",
        "",
        "## Rubric (PASS = mechanism≥2, evidence≥1, no warnings)",
        "",
    ]
    for k, v in understanding.get("rubric_levels", {}).items():
        lines.append(f"- **{k}**: {v}")
    lines.extend(["", "## Top warnings", ""])
    for msg, cnt in understanding.get("top_warnings", [])[:15]:
        lines.append(f"- ({cnt}×) {msg}")
    lines.extend(
        [
            "",
            "## Failed slices (no SSP passed)",
            "",
        ]
    )
    failed = [s for s in understanding.get("slices", []) if not s.get("passed_any_ssp")]
    if not failed:
        lines.append("_None — every slice has at least one passing SSP run._")
    else:
        for s in failed[:30]:
            lines.append(
                f"- {s['country']} / {s['province']} / {s['variety']}: {', '.join(s.get('warnings_union', [])[:3])}"
            )
    lines.extend(["", "## Slice PASS all SSP", ""])
    passed_all = [s for s in understanding.get("slices", []) if s.get("passed_all_ssp")]
    for s in passed_all[:20]:
        lines.append(f"- {s['country']} / {s['province']} / {s['variety']}")
    if len(passed_all) > 20:
        lines.append(f"- … and {len(passed_all) - 20} more")
    return "\n".join(lines) + "\n"
