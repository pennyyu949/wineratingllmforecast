"""In-process predict for one validate slice (shared by cli predict and batch)."""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from config import FUTURE_TARGET_YEARS, SSP_SCENARIO_IDS
from wineclimate.agents.meteorologist_core import run_meteorologist
from wineclimate.agents.structurer_core import run_structurer
from wineclimate.agents.visualizer_core import build_rating_intervals
from wineclimate.terroir.geo import slice_geo_from_structurer
from wineclimate.experiment.slice_eligibility import require_experiment_eligible
from wineclimate.logging_setup import current_log_path, predict_log_stem
from wineclimate.winemag.dashboard_artifacts import load_artifact

logger = logging.getLogger(__name__)


def artifact_path_for_slice(country: str, province: str, variety: str) -> Path | None:
    log_path = current_log_path()
    if not log_path:
        return None
    out_dir = log_path.parent / "artifacts"
    return out_dir / f"{predict_log_stem(country, province, variety)}_result.json"


def run_local_predict_slice(
    country: str,
    province: str,
    variety: str,
    *,
    ssps: list[str],
    n_runs: int = 1,
    model_key: str,
    allow_low_quality: bool = False,
    write_artifact: bool = True,
) -> dict[str, Any]:
    """
    Run Structurer → Meteorologist (per SSP) → intervals for one slice.

    Returns payload with geo, structurer, meteorologist_runs, intervals, result_file, or raises.
    """
    st = run_structurer(country, province, variety)
    structurer_json = st.model_dump(mode="json")
    geo = slice_geo_from_structurer(structurer_json)
    meta = st.meta
    if not allow_low_quality:
        require_experiment_eligible(
            country,
            province,
            variety,
            ssp=ssps[0] if ssps else "ssp126",
        )

    runs: list[dict[str, Any]] = []
    for ssp in ssps:
        for _ in range(n_runs):
            logger.info("meteorologist %s/%s/%s ssp=%s", country, province, variety, ssp)
            runs.append(
                run_meteorologist(
                    st,
                    ssp=ssp,
                    target_years=list(FUTURE_TARGET_YEARS),
                    model_key=model_key,
                    skip_experiment_gate=True,
                ).model_dump(mode="json")
            )

    intervals = build_rating_intervals(runs)
    out_path: Path | None = None
    if write_artifact:
        out_path = artifact_path_for_slice(country, province, variety)
        if out_path:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            artifact = {
                "geo": geo,
                "structurer": structurer_json,
                "meteorologist_runs": runs,
                "intervals": intervals,
                "retrieval_by_ssp": {
                    str(r.get("ssp", "unknown")): r.get("retrieval")
                    for r in runs
                    if isinstance(r, dict)
                },
                "experiment_gate": {
                    "data_quality": meta.data_quality,
                    "data_quality_score": meta.data_quality_score,
                    "experiment_recommended": meta.experiment_recommended,
                    "quality_notes": meta.quality_notes,
                },
            }
            from wineclimate.experiment.variety_recommendations import (
                reconcile_artifact_poor_alternatives,
            )

            artifact = reconcile_artifact_poor_alternatives(artifact)
            runs = artifact.get("meteorologist_runs") or runs
            intervals = build_rating_intervals(runs)
            artifact["intervals"] = intervals
            out_path.write_text(
                json.dumps(artifact, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            logger.info("Wrote result JSON: %s", out_path)
            try:
                from wineclimate.experiment.variety_recommendations import (
                    align_province_artifacts_on_disk,
                )

                rep = align_province_artifacts_on_disk(country, province)
                if rep.get("aligned"):
                    logger.info(
                        "Province variety consensus %s/%s: %s (%d artifacts)",
                        country,
                        province,
                        rep.get("consensus"),
                        rep.get("aligned"),
                    )
            except Exception as exc:
                logger.warning("Province variety alignment skipped: %s", exc)

    return {
        "geo": geo,
        "structurer": structurer_json,
        "meteorologist_runs": runs,
        "intervals": intervals,
        "result_file": str(out_path) if out_path else None,
    }


def _artifact_path_fixed(country: str, province: str, variety: str) -> Path:
    log_path = current_log_path()
    base = log_path.parent / "artifacts" if log_path else Path("outputs/logs/artifacts")
    return base / f"{predict_log_stem(country, province, variety)}_result.json"


def rerun_ssps_for_slice(
    country: str,
    province: str,
    variety: str,
    ssps_to_rerun: list[str],
    *,
    model_key: str,
    allow_low_quality: bool = False,
    artifact_path_override: Path | str | None = None,
) -> dict[str, Any]:
    """
    Re-run only listed SSPs; merge with existing passed runs in artifact.
    """
    out_path = Path(artifact_path_override) if artifact_path_override else _artifact_path_fixed(
        country, province, variety
    )
    existing_runs: list[dict[str, Any]] = []
    structurer_dump: dict[str, Any] | None = None
    gate: dict[str, Any] | None = None

    if out_path.is_file():
        art = load_artifact(out_path)
        structurer_dump = art.get("structurer")
        gate = art.get("experiment_gate")
        for run in art.get("meteorologist_runs") or []:
            if isinstance(run, dict) and str(run.get("ssp")) not in ssps_to_rerun:
                existing_runs.append(run)

    st = run_structurer(country, province, variety)
    fresh_structurer = st.model_dump(mode="json")
    geo = slice_geo_from_structurer(fresh_structurer)
    meta = st.meta
    if not allow_low_quality:
        require_experiment_eligible(
            country,
            province,
            variety,
            ssp=ssps_to_rerun[0] if ssps_to_rerun else "ssp126",
        )

    new_runs: list[dict[str, Any]] = []
    for ssp in ssps_to_rerun:
        logger.info("rerun meteorologist %s/%s/%s ssp=%s", country, province, variety, ssp)
        new_runs.append(
            run_meteorologist(
                st,
                ssp=ssp,
                target_years=list(FUTURE_TARGET_YEARS),
                model_key=model_key,
                skip_experiment_gate=True,
            ).model_dump(mode="json")
        )

    by_ssp: dict[str, dict[str, Any]] = {}
    for run in existing_runs + new_runs:
        ssp = str(run.get("ssp", "unknown"))
        by_ssp[ssp] = run
    merged = [by_ssp[s] for s in SSP_SCENARIO_IDS if s in by_ssp]

    intervals = build_rating_intervals(merged)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    artifact = {
        "geo": geo,
        "structurer": structurer_dump or fresh_structurer,
        "meteorologist_runs": merged,
        "intervals": intervals,
        "retrieval_by_ssp": {
            str(r.get("ssp", "unknown")): r.get("retrieval") for r in merged if isinstance(r, dict)
        },
        "experiment_gate": gate
        or {
            "data_quality": meta.data_quality,
            "data_quality_score": meta.data_quality_score,
            "experiment_recommended": meta.experiment_recommended,
            "quality_notes": meta.quality_notes,
        },
    }
    from wineclimate.experiment.variety_recommendations import reconcile_artifact_poor_alternatives

    artifact = reconcile_artifact_poor_alternatives(artifact)
    merged = artifact.get("meteorologist_runs") or merged
    intervals = build_rating_intervals(merged)
    artifact["meteorologist_runs"] = merged
    artifact["intervals"] = intervals
    out_path.write_text(json.dumps(artifact, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Wrote merged artifact: %s (%d runs)", out_path, len(merged))
    return {
        "geo": geo,
        "structurer": artifact["structurer"],
        "meteorologist_runs": merged,
        "intervals": intervals,
        "result_file": str(out_path),
        "reran_ssps": ssps_to_rerun,
    }


def slice_artifact_complete(path: Path, *, expected_runs: int) -> bool:
    """True if artifact exists with enough meteorologist runs."""
    if not path.is_file():
        return False
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return False
    runs = data.get("meteorologist_runs")
    return isinstance(runs, list) and len(runs) >= expected_runs
