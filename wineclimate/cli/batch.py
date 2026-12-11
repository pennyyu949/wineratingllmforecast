#!/usr/bin/env python3
"""Batch predict validate slices (experiment-eligible by default)."""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import httpx

from config import LLM_MODELS, SSP_SCENARIO_IDS, resolve_llm_model_key
from wineclimate.data.world.catalog import load_statistical_validate_catalog, load_validate_catalog
from wineclimate.env import load_dotenv_if_present
from wineclimate.logging_setup import configure_logging, current_log_path, predict_log_stem

logger = logging.getLogger(__name__)


def _load_catalog(args: argparse.Namespace):
    ssp = args.ssps[0] if args.ssps else "ssp126"
    if args.include_low_quality:
        cat = load_statistical_validate_catalog(ssp=ssp)
        n_total = len(cat)
    else:
        cat = load_validate_catalog(ssp=ssp)
        n_total = len(load_statistical_validate_catalog(ssp=ssp))
    if args.country:
        cat = cat[cat["country"].astype(str).str.strip() == args.country.strip()]
    if args.province:
        cat = cat[cat["province"].astype(str).str.strip() == args.province.strip()]
    if args.variety:
        cat = cat[cat["variety"].astype(str).str.strip() == args.variety.strip()]
    if args.limit:
        cat = cat.head(args.limit)
    return cat, n_total


def main() -> None:
    load_dotenv_if_present()
    p = argparse.ArgumentParser(description="Batch prediction for validate catalog")
    p.add_argument("--all-validate-slices", action="store_true")
    p.add_argument("--country", default=None)
    p.add_argument("--province", default=None, help="Filter to one province (with --country)")
    p.add_argument("--variety", default=None, help="Filter to one variety")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument(
        "--ssps",
        "--ssp",
        dest="ssps",
        nargs="+",
        default=list(SSP_SCENARIO_IDS),
        metavar="SSP",
        help="SSP ids for each slice job (default: all three)",
    )
    p.add_argument("--n-runs", type=int, default=1)
    p.add_argument("--gateway", default="http://127.0.0.1:8000")
    p.add_argument(
        "--local",
        action="store_true",
        help="Run in-process (no Docker/gateway); writes per-slice artifacts",
    )
    p.add_argument(
        "--resume",
        action="store_true",
        help="Skip slices whose artifact already has all SSP runs (local only)",
    )
    p.add_argument(
        "--force",
        action="store_true",
        help="Re-run every slice even if artifact is complete (local only; implies no resume skip)",
    )
    p.add_argument(
        "--delay",
        type=float,
        default=0.5,
        help="Seconds between slices (default 0.5)",
    )
    p.add_argument(
        "--include-low-quality",
        action="store_true",
        help="Include slices failing experiment_recommended / anomaly gate",
    )
    p.add_argument(
        "--model",
        default=None,
        choices=sorted(LLM_MODELS.keys()),
        help="LLM_MODELS key (default: gpt-4o, or env LLM_MODEL)",
    )
    p.add_argument("--log-file", default=None)
    p.add_argument("--log-dir", default=None)
    p.add_argument("--log-level", default=None, choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    args = p.parse_args()
    model_key = resolve_llm_model_key(args.model)

    batch_name = "batch"
    if args.country:
        batch_name += f"_{args.country}"
    if args.province:
        batch_name += f"_{args.province}"
    if args.limit:
        batch_name += f"_limit{args.limit}"

    log_path = configure_logging(
        run_name=batch_name,
        log_file=Path(args.log_file) if args.log_file else None,
        log_dir=args.log_dir,
        level=args.log_level,
    )
    print(f"Log file: {log_path}", file=sys.stderr)

    cat, n_total = _load_catalog(args)

    logger.info(
        "batch start local=%s model=%s slices=%s/%s ssps=%s resume=%s",
        args.local,
        model_key,
        len(cat),
        n_total,
        args.ssps,
        args.resume,
    )
    print(
        f"Running {len(cat)} slices (catalog {n_total}; "
        f"gate={'off' if args.include_low_quality else 'on'}; local={args.local})",
        file=sys.stderr,
    )

    expected_runs = len(args.ssps) * args.n_runs
    results: list[dict] = []

    if args.local:
        from wineclimate.cli.slice_local import run_local_predict_slice, slice_artifact_complete

        artifacts_dir = log_path.parent / "artifacts"
        artifacts_dir.mkdir(parents=True, exist_ok=True)

        for idx, row in enumerate(cat.itertuples(index=False), start=1):
            country = str(row.country)
            province = str(row.province)
            variety = str(row.variety)
            body = {
                "country": country,
                "province": province,
                "variety": variety,
                "ssps": args.ssps,
                "n_runs": args.n_runs,
                "model_key": model_key,
            }
            msg = f"[{idx}/{len(cat)}] {country} / {province} / {variety}"
            print(msg, file=sys.stderr)
            logger.info(msg)

            art_path = artifacts_dir / f"{predict_log_stem(country, province, variety)}_result.json"
            if (
                args.resume
                and not args.force
                and slice_artifact_complete(art_path, expected_runs=expected_runs)
            ):
                logger.info("skip (resume): %s", art_path)
                results.append(
                    {
                        "slice": body,
                        "status": "skipped",
                        "result_file": str(art_path),
                    }
                )
                continue

            try:
                payload = run_local_predict_slice(
                    country,
                    province,
                    variety,
                    ssps=list(args.ssps),
                    n_runs=args.n_runs,
                    model_key=model_key,
                    allow_low_quality=args.include_low_quality,
                )
                results.append(
                    {
                        "slice": body,
                        "status": "ok",
                        "result_file": payload.get("result_file"),
                        "n_runs": len(payload.get("meteorologist_runs") or []),
                    }
                )
            except ValueError as e:
                logger.warning("gate rejected: %s", e)
                results.append({"slice": body, "status": "gate_rejected", "error": str(e)})
            except Exception as e:
                logger.exception("batch slice failed: %s", body)
                results.append({"slice": body, "status": "error", "error": str(e)})

            if args.delay > 0 and idx < len(cat):
                time.sleep(args.delay)
    else:
        for idx, row in enumerate(cat.itertuples(index=False), start=1):
            body = {
                "country": row.country,
                "province": row.province,
                "variety": row.variety,
                "ssps": args.ssps,
                "n_runs": args.n_runs,
                "model_key": model_key,
                "only_experiment_recommended": not args.include_low_quality,
                "allow_low_quality": args.include_low_quality,
            }
            msg = f"[{idx}/{len(cat)}] {body['country']} / {body['province']} / {body['variety']}"
            print(msg, file=sys.stderr)
            logger.info(msg)
            try:
                r = httpx.post(f"{args.gateway.rstrip('/')}/jobs/predict", json=body, timeout=600.0)
                if r.status_code == 422:
                    results.append({"slice": body, "status": "gate_rejected", "error": r.json()})
                else:
                    r.raise_for_status()
                    results.append({"slice": body, "status": "ok", "job_id": r.json().get("job_id")})
            except Exception as e:
                logger.exception("batch slice failed: %s", body)
                results.append({"slice": body, "status": "error", "error": str(e)})
            if args.delay > 0 and idx < len(cat):
                time.sleep(args.delay)

    ok = sum(1 for r in results if r.get("status") == "ok")
    skipped = sum(1 for r in results if r.get("status") == "skipped")
    failed = len(results) - ok - skipped

    if args.local and ok > 0:
        from wineclimate.experiment.variety_recommendations import align_all_provinces_with_artifacts

        align_reports = align_all_provinces_with_artifacts()
        for ar in align_reports:
            logger.info(
                "province variety consensus %s/%s: %s (%d artifacts)",
                ar.get("country"),
                ar.get("province"),
                ar.get("consensus"),
                ar.get("aligned"),
            )
        if align_reports:
            print(
                "Aligned variety_recommendations_2080 by provincial consensus (all regions):",
                file=sys.stderr,
            )
            for ar in align_reports:
                print(
                    f"  {ar.get('country')} / {ar.get('province')}: {ar.get('consensus')} "
                    f"({ar['aligned']} files)",
                    file=sys.stderr,
                )

    summary = {
        "completed": len(results),
        "ok": ok,
        "skipped": skipped,
        "failed": failed,
        "n_slices_run": len(cat),
        "n_catalog_total": n_total,
        "local": args.local,
        "ssps": args.ssps,
        "model_key": model_key,
        "experiment_gate": not args.include_low_quality,
        "log_file": str(current_log_path()) if current_log_path() else None,
        "results": results,
    }
    if current_log_path():
        summary_path = current_log_path().parent / "artifacts" / f"{batch_name}_summary.json"
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        logger.info("Wrote batch summary: %s", summary_path)
        summary["summary_file"] = str(summary_path)

    if args.local:
        from wineclimate.winemag.display_pairs import save_display_pairs_manifest

        csv_p, json_p = save_display_pairs_manifest(
            expected_ssps=tuple(args.ssps),
            only_experiment_recommended=not args.include_low_quality,
        )
        logger.info("Wrote display-ready pairs: %s", csv_p)
        summary["display_pairs_csv"] = str(csv_p)
        summary["display_pairs_json"] = str(json_p)
        try:
            n_disp = len(json.loads(json_p.read_text(encoding="utf-8")).get("pairs") or [])
        except (OSError, ValueError):
            n_disp = 0
        summary["display_pairs_n"] = n_disp
        print(f"Display-ready pairs: {n_disp} → {csv_p}", file=sys.stderr)

    print(json.dumps(summary, indent=2, ensure_ascii=False))

    if failed > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
