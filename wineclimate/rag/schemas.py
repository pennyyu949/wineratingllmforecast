"""Pydantic models for RAG retrieval."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

Pathway = Literal["variety", "context", "geosim", "envsim"]


class KnowledgePassage(BaseModel):
    id: str
    pathway: Pathway
    source: str
    content: str
    score: float = 0.0
    source_weight: float = 1.0
    geosim_km: float | None = None
    envsim_score: float | None = None
    attention_weight: float | None = None
    evidence_n: int | None = None
    composite_score: float | None = None
    retrieval_similarity: float | None = None
    source_reliability: float | None = None
    pathway_prior: float | None = None
    source_tier: str | None = None
    source_tier_label: str | None = None
    retrieval_method: str | None = None
    source_citation: str | None = None
    tags: list[str] = Field(default_factory=list)


class RetrievalBundle(BaseModel):
    passages: list[KnowledgePassage] = Field(default_factory=list)
    query_summary: str = ""
    pathway_counts: dict[str, int] = Field(default_factory=dict)
    consistency_notes: list[str] = Field(default_factory=list)

    def passage_ids(self) -> set[str]:
        return {p.id for p in self.passages}

    def model_dump_for_prompt(self) -> dict[str, Any]:
        return {
            "passages": [p.model_dump(mode="json") for p in self.passages],
            "pathway_counts": self.pathway_counts,
            "consistency_notes": self.consistency_notes,
        }
