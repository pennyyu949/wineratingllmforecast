"""API gateway / orchestrator (port 8000)."""
from __future__ import annotations

import os
import uuid
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from config import FUTURE_TARGET_YEARS, SSP_SCENARIO_IDS
from services.common import catalog_records, require_validate_slice
from wineclimate.experiment.slice_eligibility import require_experiment_eligible
from wineclimate.paths import project_root

app = FastAPI(title="Wine Climate Gateway", version="1.0.0")

STRUCTURER_URL = os.environ.get("STRUCTURER_URL", "http://127.0.0.1:8001")
METEOROLOGIST_URL = os.environ.get("METEOROLOGIST_URL", "http://127.0.0.1:8002")
VISUALIZER_URL = os.environ.get("VISUALIZER_URL", "http://127.0.0.1:8003")

_JOBS: dict[str, dict[str, Any]] = {}


class PredictJobRequest(BaseModel):
    country: str
    province: str
    variety: str
    ssps: list[str] = Field(default_factory=lambda: list(SSP_SCENARIO_IDS))
    n_runs: int = 1
    model_key: str | None = None
    target_years: list[int] = Field(default_factory=lambda: list(FUTURE_TARGET_YEARS))
    only_experiment_recommended: bool = True
    allow_low_quality: bool = False


@app.get("/health")
async def health():
    status = {"gateway": "ok"}
    async with httpx.AsyncClient(timeout=5.0) as client:
        for name, base in [
            ("structurer", STRUCTURER_URL),
            ("meteorologist", METEOROLOGIST_URL),
            ("visualizer", VISUALIZER_URL),
        ]:
            try:
                r = await client.get(f"{base}/health")
                status[name] = r.json() if r.is_success else r.status_code
            except Exception as e:
                status[name] = f"error: {e}"
    return status


@app.get("/catalog/slices")
def catalog_slices():
    return {"slices": catalog_records(), "count": len(catalog_records())}


@app.post("/jobs/predict")
async def jobs_predict(req: PredictJobRequest):
    require_validate_slice(req.country, req.province, req.variety)
    job_id = str(uuid.uuid4())
    _JOBS[job_id] = {"status": "running", "request": req.model_dump()}

    async with httpx.AsyncClient(timeout=600.0) as client:
        sr = await client.post(
            f"{STRUCTURER_URL}/structure",
            json={
                "country": req.country,
                "province": req.province,
                "variety": req.variety,
                "ssp": req.ssps[0] if req.ssps else "ssp126",
            },
        )
        if sr.status_code == 422:
            raise HTTPException(422, detail=sr.json())
        sr.raise_for_status()
        structurer = sr.json()

        if req.only_experiment_recommended and not req.allow_low_quality:
            try:
                require_experiment_eligible(
                    req.country,
                    req.province,
                    req.variety,
                    ssp=req.ssps[0] if req.ssps else "ssp126",
                )
            except ValueError as e:
                raise HTTPException(
                    422,
                    detail={
                        "error": "experiment_gate",
                        "message": str(e),
                        "meta": structurer.get("meta"),
                    },
                ) from e

        runs: list[dict] = []
        for ssp in req.ssps:
            for _ in range(max(1, req.n_runs)):
                pr = await client.post(
                    f"{METEOROLOGIST_URL}/predict",
                    json={
                        "structurer_output": structurer,
                        "ssp": ssp,
                        "target_years": req.target_years,
                        "model_key": req.model_key,
                        "skip_experiment_gate": True,
                    },
                )
                pr.raise_for_status()
                runs.append(pr.json())

        vr = await client.post(
            f"{VISUALIZER_URL}/visualize",
            json={"structurer_output": structurer, "meteorologist_runs": runs},
        )
        vr.raise_for_status()
        viz = vr.json()

    out_dir = project_root() / "outputs" / "jobs" / job_id
    out_dir.mkdir(parents=True, exist_ok=True)
    import json

    (out_dir / "structurer.json").write_text(json.dumps(structurer, indent=2), encoding="utf-8")
    (out_dir / "runs.json").write_text(json.dumps(runs, indent=2), encoding="utf-8")
    (out_dir / "visualization.json").write_text(json.dumps(viz, indent=2), encoding="utf-8")
    retrieval_summaries = [
        {"ssp": r.get("ssp"), "pathway_counts": (r.get("retrieval") or {}).get("pathway_counts")}
        for r in runs
        if isinstance(r, dict)
    ]
    if retrieval_summaries:
        (out_dir / "retrieval.json").write_text(
            json.dumps(retrieval_summaries, indent=2),
            encoding="utf-8",
        )

    result = {
        "job_id": job_id,
        "structurer": structurer,
        "meteorologist_runs": runs,
        "visualization": viz,
        "output_dir": str(out_dir),
    }
    _JOBS[job_id] = {"status": "completed", "result": result}
    return result


@app.get("/jobs/{job_id}")
def jobs_get(job_id: str):
    job = _JOBS.get(job_id)
    if not job:
        raise HTTPException(404, detail="job not found")
    return job
