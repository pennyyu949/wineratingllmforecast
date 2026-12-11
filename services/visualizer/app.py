"""Visualizer microservice (port 8003)."""
from __future__ import annotations

from typing import Any

from fastapi import FastAPI
from pydantic import BaseModel, Field

from wineclimate.agents.visualizer_core import (
    build_global_map_layers,
    build_rating_intervals,
    build_scenario_comparison,
)

app = FastAPI(title="Wine Visualizer", version="1.0.0")


class VisualizeRequest(BaseModel):
    structurer_output: dict[str, Any] | None = None
    meteorologist_runs: list[dict[str, Any]] = Field(default_factory=list)


@app.get("/health")
def health():
    return {"status": "ok", "service": "visualizer"}


@app.post("/visualize")
def visualize(req: VisualizeRequest):
    intervals = build_rating_intervals(req.meteorologist_runs)
    comparison = build_scenario_comparison(intervals).to_dict(orient="records")
    maps = build_global_map_layers(meteorologist_runs_2080=req.meteorologist_runs)
    return {
        "rating_intervals": intervals,
        "scenario_comparison": comparison,
        "global_map_layers": maps,
    }
