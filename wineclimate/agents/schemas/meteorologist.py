"""Pydantic schemas for Meteorologist agent."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator


class EvidenceItem(BaseModel):
    type: str
    field: str | None = None
    month: int | None = None
    metric: str | None = None
    value: str | float | int | None = None
    ref: str | None = None
    cultivar: str | None = None
    note: str | None = None


class ProofClaim(BaseModel):
    statement: str
    evidence: list[EvidenceItem] = Field(default_factory=list)


class ProofBlock(BaseModel):
    claims: list[ProofClaim] = Field(default_factory=list)


def _coerce_impact(value: object) -> Literal["positive", "negative", "neutral"]:
    if value in ("positive", "negative", "neutral"):
        return value  # type: ignore[return-value]
    if isinstance(value, str):
        low = value.strip().lower()
        if low in ("positive", "negative", "neutral"):
            return low  # type: ignore[return-value]
    return "neutral"


def _coerce_key_factors(value: object) -> list[dict[str, Any]]:
    if value is None:
        return []
    if not isinstance(value, list):
        return []
    out: list[dict[str, Any]] = []
    for item in value:
        if isinstance(item, str):
            out.append({"factor": item, "impact": "neutral", "description": item})
        elif isinstance(item, dict):
            out.append(
                {
                    "factor": str(item.get("factor") or item.get("name") or "factor"),
                    "impact": _coerce_impact(item.get("impact", "neutral")),
                    "description": str(item.get("description") or item.get("factor") or ""),
                }
            )
    return out


class KeyFactor(BaseModel):
    factor: str
    impact: Literal["positive", "negative", "neutral"] = "neutral"
    description: str = ""

    @field_validator("impact", mode="before")
    @classmethod
    def _impact_from_llm(cls, v: object) -> Literal["positive", "negative", "neutral"]:
        return _coerce_impact(v)


class ReasoningTrace(BaseModel):
    """Public, auditable reasoning trace; not hidden chain-of-thought."""

    evidence: str = ""
    mechanism: str = ""
    impact: str = ""
    uncertainty: str = ""


class PredictionItem(BaseModel):
    year: int
    predicted_rating: float
    growth_suitability: float = 0.7
    confidence: float = 0.5
    reasoning: str = ""
    reasoning_trace: ReasoningTrace | None = None
    key_factors: list[KeyFactor] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _coerce_prediction_from_llm(cls, data: object) -> object:
        if not isinstance(data, dict):
            return data
        from models.validation import _normalize_prediction_item

        return _normalize_prediction_item(data)

    @field_validator("key_factors", mode="before")
    @classmethod
    def _key_factors_from_llm(cls, v: object) -> list[dict[str, Any]]:
        return _coerce_key_factors(v)


class VarietyRecommendation(BaseModel):
    variety: str
    suitability_score: float
    rationale: str = ""

    @model_validator(mode="before")
    @classmethod
    def _coerce_from_llm(cls, data: object) -> object:
        if not isinstance(data, dict):
            return data
        score = data.get("suitability_score")
        if score is None:
            score = data.get("score", data.get("suitability"))
        if score is not None:
            try:
                s = float(score)
                if s > 1.0 and s <= 100.0:
                    s /= 100.0
                data = {**data, "suitability_score": max(0.0, min(1.0, s))}
            except (TypeError, ValueError):
                data = {**data, "suitability_score": 0.5}
        elif "variety" in data:
            data = {**data, "suitability_score": 0.5}
        if not data.get("rationale"):
            data = {
                **data,
                "rationale": str(data.get("reason") or data.get("description") or ""),
            }
        return data


class MeteorologistOutput(BaseModel):
    country: str
    province: str
    variety: str
    ssp: str
    predictions: list[PredictionItem] = Field(default_factory=list)
    proof: ProofBlock = Field(default_factory=ProofBlock)
    variety_recommendations_2080: list[VarietyRecommendation] = Field(default_factory=list)
    overall_key_factors: list[dict[str, Any]] = Field(default_factory=list)
    retrieval: dict[str, Any] | None = None
    ablation: dict[str, Any] | None = None
    validation_ok: bool = True
    validation_issues: list[str] = Field(default_factory=list)
