"""Structured RAG-to-prompt: composite ranking, top-N selection, explicit attribution."""
from __future__ import annotations

import logging
import math
import re
from typing import Any, Literal

from config import (
    RAG_PROMPT_TOP_N,
    RAG_SCORE_W_PRIOR,
    RAG_SCORE_W_RELIABILITY,
    RAG_SCORE_W_SIMILARITY,
)
from wineclimate.rag.consistency import parse_evidence_n
from wineclimate.rag.literature_journals import matches_candidate_journal
from wineclimate.rag.schemas import KnowledgePassage, RetrievalBundle
from wineclimate.rag.source_attribution import build_source_attribution, format_attributed_passage

logger = logging.getLogger(__name__)

SourceTier = Literal[
    "peer_reviewed_journal",
    "authoritative_species_db",
    "validate_slice_empirical",
    "expert_prompt_bank",
    "scholarly_literature",
    "grey_literature_web",
]

_TIER_RELIABILITY: dict[SourceTier, float] = {
    "peer_reviewed_journal": 1.0,
    "authoritative_species_db": 0.92,
    "validate_slice_empirical": 0.86,
    "expert_prompt_bank": 0.72,
    "scholarly_literature": 0.78,
    "grey_literature_web": 0.48,
}

_PATHWAY_PRIOR: dict[str, float] = {
    "variety": 0.88,
    "context": 0.82,
    "geosim": 0.80,
    "envsim": 0.85,
}

_VENUE_LINE = re.compile(r"^\s*-\s*\*\*Venue\*\*:\s*(.+)$", re.I | re.M)


def _infer_retrieval_method(p: KnowledgePassage) -> str:
    if p.geosim_km is not None:
        return "GeoSim (Haversine)"
    if p.envsim_score is not None:
        return "EnvSim (climate vector)"
    if p.pathway in ("variety", "context"):
        return "BM25+dense hybrid"
    return "retrieval"


def _venue_from_content(content: str) -> str:
    for line in content.splitlines():
        m = _VENUE_LINE.match(line.strip())
        if m:
            return m.group(1).strip()
    return ""


def classify_source_tier(p: KnowledgePassage) -> SourceTier:
    src = str(p.source or "")
    content = p.content or ""

    if src.startswith("slice:"):
        return "validate_slice_empirical"
    if "jones_2012" in src.lower() or "jones" in src.lower() and p.pathway == "variety":
        return "authoritative_species_db"

    if src.startswith("literature:") or p.pathway == "geosim":
        venue = _venue_from_content(content)
        if venue and matches_candidate_journal(venue):
            return "peer_reviewed_journal"
        if "candidate_journal" in (p.tags or []):
            return "peer_reviewed_journal"
        if "scholar" in content.lower() or "google scholar" in content.lower():
            return "scholarly_literature"
        return "grey_literature_web"

    if p.pathway in ("variety", "context"):
        if "jones" in src.lower():
            return "authoritative_species_db"
        return "expert_prompt_bank"

    return "expert_prompt_bank"


def source_reliability_score(p: KnowledgePassage) -> float:
    tier = classify_source_tier(p)
    base = _TIER_RELIABILITY[tier]
    n = parse_evidence_n(p)
    if n > 0:
        base *= 1.0 + 0.08 * min(math.log1p(n) / math.log1p(500), 1.0)
    return min(base, 1.0)


def pathway_prior_score(p: KnowledgePassage) -> float:
    return _PATHWAY_PRIOR.get(str(p.pathway), 0.75)


def retrieval_similarity_score(p: KnowledgePassage) -> float:
    """Normalize raw retrieval score to [0, 1] (pathway-specific signals)."""
    if p.envsim_score is not None:
        return max(0.0, min(1.0, float(p.envsim_score)))
    if p.geosim_km is not None:
        from wineclimate.rag.geosim import geosim_score_from_km

        return geosim_score_from_km(float(p.geosim_km))
    raw = max(0.0, float(p.score))
    return raw / (raw + 1.0) if raw > 0 else 0.0


def composite_passage_score(p: KnowledgePassage) -> tuple[float, dict[str, float]]:
    sim = retrieval_similarity_score(p)
    rel = source_reliability_score(p)
    prior = pathway_prior_score(p)
    s = (
        RAG_SCORE_W_SIMILARITY * sim
        + RAG_SCORE_W_RELIABILITY * rel
        + RAG_SCORE_W_PRIOR * prior
    )
    return s, {"similarity": sim, "reliability": rel, "pathway_prior": prior}


def _tier_label(tier: SourceTier) -> str:
    labels = {
        "peer_reviewed_journal": "Peer-reviewed journal",
        "authoritative_species_db": "Authoritative species / maturity database (Jones)",
        "validate_slice_empirical": "Validate-slice empirical calibration (WineMag)",
        "expert_prompt_bank": "Expert prompt-bank prior",
        "scholarly_literature": "Scholarly literature (non-tier-1 venue)",
        "grey_literature_web": "Grey literature / web",
    }
    return labels.get(tier, tier)


def rank_and_select_for_prompt(
    passages: list[KnowledgePassage],
    *,
    top_n: int | None = None,
) -> list[KnowledgePassage]:
    """Score, sort, keep top-N passages for structured prompt injection."""
    n_keep = top_n if top_n is not None else RAG_PROMPT_TOP_N
    if not passages:
        return []

    scored: list[KnowledgePassage] = []
    for p in passages:
        s, parts = composite_passage_score(p)
        tier = classify_source_tier(p)
        scored.append(
            p.model_copy(
                update={
                    "composite_score": round(s, 4),
                    "retrieval_similarity": round(parts["similarity"], 4),
                    "source_reliability": round(parts["reliability"], 4),
                    "pathway_prior": round(parts["pathway_prior"], 4),
                    "source_tier": tier,
                    "source_tier_label": _tier_label(tier),
                    "retrieval_method": _infer_retrieval_method(p),
                    "source_citation": build_source_attribution(p),
                }
            )
        )
    scored.sort(
        key=lambda x: (x.composite_score or 0.0, x.retrieval_similarity or 0.0),
        reverse=True,
    )
    return scored[:n_keep]


def format_structured_retrieval_bundle(bundle: RetrievalBundle) -> str:
    """Attributed passages: [Source: author et al. year - publication, Relevance: score] content."""
    if not bundle.passages:
        return "(No retrieved passages; use prior knowledge and structured stats only.)"

    lines = [
        "STRUCTURED RETRIEVED KNOWLEDGE — weight evidence by Relevance (composite score) and Source credibility:",
        f"Top {len(bundle.passages)} passages after conflict filter; ranking: "
        f"{RAG_SCORE_W_SIMILARITY:.0%} retrieval similarity + "
        f"{RAG_SCORE_W_RELIABILITY:.0%} source reliability + "
        f"{RAG_SCORE_W_PRIOR:.0%} pathway prior.",
        "In proof.evidence use type=retrieval and ref=<passage_id> shown under each passage.",
        "",
    ]

    if bundle.consistency_notes:
        lines.append("SOURCE CONSISTENCY (do not cite suppressed conflicting sources):")
        lines.extend(f"- {note}" for note in bundle.consistency_notes)
        lines.append("")

    for p in bundle.passages:
        lines.append(format_attributed_passage(p))
        lines.append("")

    return "\n".join(lines).rstrip()
