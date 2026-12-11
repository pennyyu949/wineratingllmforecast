"""Structurer microservice (port 8001)."""
from __future__ import annotations

from fastapi import FastAPI
from pydantic import BaseModel

from services.common import require_validate_slice
from wineclimate.agents.structurer_core import run_structurer

app = FastAPI(title="Wine Structurer", version="1.0.0")


class StructureRequest(BaseModel):
    country: str
    province: str
    variety: str
    ssp: str = "ssp126"


@app.get("/health")
def health():
    return {"status": "ok", "service": "structurer"}


@app.post("/structure")
def structure(req: StructureRequest):
    require_validate_slice(req.country, req.province, req.variety)
    out = run_structurer(req.country, req.province, req.variety, ssp=req.ssp)
    return out.model_dump(mode="json")
