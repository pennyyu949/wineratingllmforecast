"""Select Meteorologist SSP runs to rerun based on understanding rubric."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from wineclimate.experiment.batch_reports import _retrieval_ids
from wineclimate.experiment.understanding import (
    artifact_has_identical_ssp_ratings,
    assess_meteorologist_understanding,
    extract_runs_from_artifact,
    run_has_assertive_chemistry,
)
from wineclimate.winemag.dashboard_artifacts import default_artifacts_dir, index_artifacts, load_artifact


def _assess_run(run: dict[str, Any]) -> bool:
    rids = _retrieval_ids(run)
    return assess_meteorologist_understanding(
        run, retrieval_ids=rids, require_retrieval=False
    ).passed


def slices_to_rerun(
    *,
    artifacts_dir: Path | None = None,
    mode: str = "failed_runs",
) -> list[dict[str, Any]]:
    """
    Return slice targets for Meteorologist rerun.

    Modes
    -----
    failed_runs
        Rerun only SSP jobs that failed the rubric (default).
    not_any_ssp
        Slices with zero passing SSP — rerun all SSPs present in the artifact.
    not_all_ssp
        Slices where at least one SSP failed — rerun only failed SSPs (same SSP
        set as failed_runs, but only for slices that have at least one pass).
    assertive_chemistry
        Rerun SSPs with assertive unobserved-chemistry wording (excludes may/likely).
    identical_ssp_ratings
        Rerun all SSPs when cross-SSP mean ratings differ by < 0.05 (slice-level).
    """
    if mode not in (
        "failed_runs",
        "not_any_ssp",
        "not_all_ssp",
        "assertive_chemistry",
        "identical_ssp_ratings",
    ):
        raise ValueError(f"Unknown mode: {mode}")

    art_dir = artifacts_dir or default_artifacts_dir()
    idx = index_artifacts(art_dir)
    targets: list[dict[str, Any]] = []

    for _, row in idx[idx["has_artifact"]].iterrows():
        path = Path(row["artifact_path"])
        art = load_artifact(path)
        runs = [r for r in extract_runs_from_artifact(art) if isinstance(r, dict)]
        if not runs:
            continue

        if mode == "assertive_chemistry":
            ssps_to_rerun = sorted(
                {
                    str(r.get("ssp")).strip()
                    for r in runs
                    if r.get("ssp") and run_has_assertive_chemistry(r)
                }
            )
            if not ssps_to_rerun:
                continue
            targets.append(
                {
                    "country": str(row["country"]),
                    "province": str(row["province"]),
                    "variety": str(row["variety"]),
                    "artifact_path": path,
                    "ssps_to_rerun": ssps_to_rerun,
                    "n_failed": len(ssps_to_rerun),
                    "n_passed": len(runs) - len(ssps_to_rerun),
                }
            )
            continue

        if mode == "identical_ssp_ratings":
            if not artifact_has_identical_ssp_ratings(runs):
                continue
            ssps_to_rerun = sorted(
                {str(r.get("ssp")).strip() for r in runs if r.get("ssp")}
            )
            if not ssps_to_rerun:
                continue
            targets.append(
                {
                    "country": str(row["country"]),
                    "province": str(row["province"]),
                    "variety": str(row["variety"]),
                    "artifact_path": path,
                    "ssps_to_rerun": ssps_to_rerun,
                    "n_failed": len(ssps_to_rerun),
                    "n_passed": 0,
                }
            )
            continue

        failed_ssps: list[str] = []
        passed_ssps: list[str] = []
        for run in runs:
            ssp = str(run.get("ssp") or "").strip()
            if not ssp:
                continue
            if _assess_run(run):
                passed_ssps.append(ssp)
            else:
                failed_ssps.append(ssp)

        if mode == "not_any_ssp":
            if passed_ssps or not failed_ssps:
                continue
            ssps_to_rerun = sorted({str(r.get("ssp")) for r in runs if r.get("ssp")})
        elif mode == "not_all_ssp":
            if not failed_ssps or not passed_ssps:
                continue
            ssps_to_rerun = sorted(set(failed_ssps))
        else:  # failed_runs
            if not failed_ssps:
                continue
            ssps_to_rerun = sorted(set(failed_ssps))

        targets.append(
            {
                "country": str(row["country"]),
                "province": str(row["province"]),
                "variety": str(row["variety"]),
                "artifact_path": path,
                "ssps_to_rerun": ssps_to_rerun,
                "n_failed": len(failed_ssps),
                "n_passed": len(passed_ssps),
            }
        )

    return targets
