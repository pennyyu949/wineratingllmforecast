#!/usr/bin/env python3
"""Run a single validate-slice prediction via gateway or in-process."""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import httpx

from config import LLM_MODELS, SSP_SCENARIO_IDS, resolve_llm_model_key
from wineclimate.env import load_dotenv_if_present
from wineclimate.logging_setup import configure_logging, current_log_path, predict_log_stem

logger = logging.getLogger(__name__)


def main() -> None:
    load_dotenv_if_present()
    p = argparse.ArgumentParser(description="Predict wine ratings for one validate slice")
    p.add_argument("--country", required=True)
    p.add_argument("--province", required=True)
    p.add_argument("--variety", required=True)
    p.add_argument(
        "--ssps",
        "--ssp",
        dest="ssps",
        nargs="+",
        default=list(SSP_SCENARIO_IDS),
        metavar="SSP",
        help="One or more SSP ids (default: ssp126 ssp245 ssp585). Example: --ssps ssp126 ssp245 ssp585",
    )
    p.add_argument("--n-runs", type=int, default=1)
    p.add_argument("--gateway", default="http://127.0.0.1:8000")
    p.add_argument("--local", action="store_true", help="Run in-process (no HTTP)")
    p.add_argument(
        "--allow-low-quality",
        action="store_true",
        help="Run LLM even if experiment_recommended=false or anomalies present",
    )
    p.add_argument(
        "--with-viz",
        action="store_true",
        help="Include rating_intervals in artifact (local only; default on)",
    )
    p.add_argument(
        "--model",
        default=None,
        choices=sorted(LLM_MODELS.keys()),
        help="LLM_MODELS key (default: gpt-4o, or env LLM_MODEL)",
    )
    p.add_argument(
        "--log-file",
        default=None,
        help="Log file path (default: outputs/logs/predict_<slice>_<timestamp>.log)",
    )
    p.add_argument("--log-dir", default=None, help="Log directory when --log-file omitted")
    p.add_argument(
        "--log-level",
        default=None,
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level (default: INFO or env LOG_LEVEL)",
    )
    args = p.parse_args()
    model_key = resolve_llm_model_key(args.model)

    log_path = configure_logging(
        run_name=predict_log_stem(args.country, args.province, args.variety),
        log_file=Path(args.log_file) if args.log_file else None,
        log_dir=args.log_dir,
        level=args.log_level,
    )
    print(f"Log file: {log_path}", file=sys.stderr)
    logger.info(
        "predict country=%s province=%s variety=%s ssps=%s local=%s model=%s allow_low_quality=%s",
        args.country,
        args.province,
        args.variety,
        args.ssps,
        args.local,
        model_key,
        args.allow_low_quality,
    )

    if args.local:
        from wineclimate.cli.slice_local import run_local_predict_slice
        from wineclimate.experiment.slice_eligibility import require_experiment_eligible

        try:
            if not args.allow_low_quality:
                require_experiment_eligible(
                    args.country,
                    args.province,
                    args.variety,
                    ssp=args.ssps[0] if args.ssps else "ssp126",
                )
            payload = run_local_predict_slice(
                args.country,
                args.province,
                args.variety,
                ssps=list(args.ssps),
                n_runs=args.n_runs,
                model_key=model_key,
                allow_low_quality=args.allow_low_quality,
            )
        except ValueError as e:
            print(str(e), file=sys.stderr)
            sys.exit(2)
        payload["log_file"] = str(current_log_path()) if current_log_path() else None
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return

    body = {
        "country": args.country,
        "province": args.province,
        "variety": args.variety,
        "ssps": args.ssps,
        "n_runs": args.n_runs,
        "model_key": model_key,
        "allow_low_quality": args.allow_low_quality,
        "only_experiment_recommended": not args.allow_low_quality,
    }
    r = httpx.post(f"{args.gateway.rstrip('/')}/jobs/predict", json=body, timeout=600.0)
    if r.status_code == 422:
        print(r.text, file=sys.stderr)
        sys.exit(2)
    r.raise_for_status()
    print(json.dumps(r.json(), indent=2))


if __name__ == "__main__":
    main()
