"""Persist province×variety slices that are ready for dashboard / reports."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from config import SSP_SCENARIO_IDS
from wineclimate.cli.slice_local import slice_artifact_complete
from wineclimate.data.world.catalog import attach_holdout_row_counts, load_validate_catalog
from wineclimate.experiment.slice_eligibility import filter_catalog_for_experiment
from wineclimate.logging_setup import predict_log_stem
from wineclimate.paths import project_root
from wineclimate.winemag.dashboard_artifacts import artifact_path, default_artifacts_dir


def default_display_pairs_csv() -> Path:
    return project_root() / "outputs" / "reports" / "display_pairs.csv"


def default_display_pairs_json() -> Path:
    return project_root() / "outputs" / "reports" / "display_pairs.json"


def meteorologist_ssps_in_artifact(path: Path) -> set[str]:
    if not path.is_file():
        return set()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return set()
    runs = data.get("meteorologist_runs") or []
    return {
        str(r.get("ssp")).strip()
        for r in runs
        if isinstance(r, dict) and r.get("ssp")
    }


def collect_display_ready_pairs(
    *,
    artifacts_dir: Path | None = None,
    expected_ssps: tuple[str, ...] | None = None,
    only_experiment_recommended: bool = True,
    ssp_for_eligibility: str = "ssp126",
) -> pd.DataFrame:
    """
    Rows from the validate catalog that meet experiment requirements and have a
    complete batch artifact (all expected SSP meteorologist runs on disk).
    """
    root = artifacts_dir or default_artifacts_dir()
    ssps = tuple(expected_ssps or SSP_SCENARIO_IDS)
    expected_runs = len(ssps)

    if only_experiment_recommended:
        cat = filter_catalog_for_experiment(ssp=ssp_for_eligibility, only_recommended=True)
    else:
        cat = load_validate_catalog()
    cat = attach_holdout_row_counts(cat, ssp=ssp_for_eligibility)

    rows: list[dict[str, Any]] = []
    for _, row in cat.iterrows():
        c, p, v = str(row["country"]).strip(), str(row["province"]).strip(), str(row["variety"]).strip()
        path = artifact_path(c, p, v, base=root)
        complete = slice_artifact_complete(path, expected_runs=expected_runs)
        present = meteorologist_ssps_in_artifact(path)
        ssps_ok = complete and set(ssps).issubset(present)
        if not ssps_ok:
            continue
        rows.append(
            {
                "country": c,
                "province": p,
                "variety": v,
                "n_samples": int(row.get("n_samples", 0)),
                "n_meteorologist_runs": len(present),
                "ssps": ",".join(sorted(present & set(ssps))),
                "holdout_validation": int(row.get("holdout_n", 0) or 0) > 0,
                "artifact_path": str(path),
            }
        )
    if not rows:
        return pd.DataFrame(
            columns=[
                "country",
                "province",
                "variety",
                "n_samples",
                "n_meteorologist_runs",
                "ssps",
                "holdout_validation",
                "artifact_path",
            ]
        )
    out = pd.DataFrame(rows)
    return out.sort_values(["country", "province", "variety"]).reset_index(drop=True)


def save_display_pairs_manifest(
    *,
    artifacts_dir: Path | None = None,
    expected_ssps: tuple[str, ...] | None = None,
    csv_path: Path | None = None,
    json_path: Path | None = None,
    only_experiment_recommended: bool = True,
) -> tuple[Path, Path]:
    """Write CSV + JSON manifests under ``outputs/reports/``."""
    ssps = tuple(expected_ssps or SSP_SCENARIO_IDS)
    df = collect_display_ready_pairs(
        artifacts_dir=artifacts_dir,
        expected_ssps=ssps,
        only_experiment_recommended=only_experiment_recommended,
    )
    csv_out = csv_path or default_display_pairs_csv()
    json_out = json_path or default_display_pairs_json()
    csv_out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_out, index=False, encoding="utf-8")

    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "expected_ssps": list(ssps),
        "only_experiment_recommended": only_experiment_recommended,
        "n_pairs": int(len(df)),
        "pairs": df.to_dict(orient="records"),
    }
    json_out.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return csv_out, json_out


def load_display_pairs_manifest(
    *,
    csv_path: Path | None = None,
    json_path: Path | None = None,
) -> pd.DataFrame | None:
    """Load saved display-ready pairs, or None if no manifest exists."""
    csv_p = csv_path or default_display_pairs_csv()
    if csv_p.is_file():
        return pd.read_csv(csv_p)
    json_p = json_path or default_display_pairs_json()
    if json_p.is_file():
        data = json.loads(json_p.read_text(encoding="utf-8"))
        pairs = data.get("pairs")
        if isinstance(pairs, list) and pairs:
            return pd.DataFrame(pairs)
    return None


def filter_index_to_display_pairs(idx: pd.DataFrame, display: pd.DataFrame | None) -> pd.DataFrame:
    """Restrict artifact index rows to the saved display-ready manifest."""
    if display is None or display.empty or idx.empty:
        return idx
    keys = {
        (str(r.country).strip(), str(r.province).strip(), str(r.variety).strip())
        for r in display.itertuples(index=False)
    }
    mask = idx.apply(
        lambda r: (str(r["country"]).strip(), str(r["province"]).strip(), str(r["variety"]).strip())
        in keys,
        axis=1,
    )
    return idx[mask].copy()


def slice_key_tuple(country: str, province: str, variety: str) -> tuple[str, str, str]:
    return str(country).strip(), str(province).strip(), str(variety).strip()


def predict_artifact_stem(country: str, province: str, variety: str) -> str:
    return predict_log_stem(country, province, variety)
