"""Meteorologist microservice (port 8002)."""
from __future__ import annotations

from typing import Any

from fastapi import FastAPI
from pydantic import BaseModel, Field

from config import FUTURE_TARGET_YEARS
from services.common import require_validate_slice
from wineclimate.agents.meteorologist_core import run_meteorologist
from wineclimate.agents.schemas.structurer import StructurerOutput

app = FastAPI(title="Wine Meteorologist", version="1.0.0")


class PredictRequest(BaseModel):
    structurer_output: dict[str, Any]
    ssp: str = "ssp126"
    target_years: list[int] = Field(default_factory=lambda: list(FUTURE_TARGET_YEARS))
    model_key: str | None = None
    skip_experiment_gate: bool = False


@app.get("/health")
def health():
    return {"status": "ok", "service": "meteorologist"}


@app.post("/predict")
def predict(req: PredictRequest):
    st = StructurerOutput.model_validate(req.structurer_output)
    require_validate_slice(st.region.country, st.region.province, st.variety)
    out = run_meteorologist(
        st,
        ssp=req.ssp,
        target_years=req.target_years,
        model_key=req.model_key,
        skip_experiment_gate=req.skip_experiment_gate,
    )
    return out.model_dump(mode="json")
