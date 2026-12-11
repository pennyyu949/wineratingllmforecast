"""Attention-based fusion of multi-pathway RAG candidates (scaled dot-product + pathway balance)."""
from __future__ import annotations

import logging
import math
from typing import Any

import numpy as np

from config import (
    RAG_FUSION_ATTENTION_TEMP,
    RAG_FUSION_EVIDENCE_LOG_WEIGHT,
    RAG_FUSION_PATHWAY_BALANCE,
    RAG_FUSION_RETRIEVAL_LOG_WEIGHT,
)
from wineclimate.rag.consistency import parse_evidence_n
from wineclimate.rag.schemas import KnowledgePassage

logger = logging.getLogger(__name__)

_PATHWAY_LOG_PRIOR: dict[str, float] = {
    "variety": math.log(1.15),
    "context": math.log(1.0),
    "geosim": math.log(1.1),
    "envsim": math.log(1.12),
}


def build_fusion_query(structurer: dict[str, Any], *, ssp: str) -> str:
    """Single query vector target for cross-attention over fused passages."""
    region = structurer.get("region") or {}
    trends = structurer.get("trends") or {}
    yearly = structurer.get("yearly_series") or []
    tail = yearly[-2:] if yearly else []
    climate_bits = " ".join(
        f"T{y.get('gs_mean_temp_c')} P{y.get('gs_total_prec_mm')}" for y in tail if isinstance(y, dict)
    )
    return (
        f"{structurer.get('variety')} {region.get('country')} {region.get('province')} {ssp} "
        f"wine climate forecast rating {trends.get('rating')} {trends.get('gs_temp')} "
        f"{trends.get('gs_prec')} growing season terroir calibration literature {climate_bits}"
    )


def _dedupe_candidates(candidates: list[KnowledgePassage]) -> list[KnowledgePassage]:
    best: dict[str, KnowledgePassage] = {}
    for p in candidates:
        prev = best.get(p.id)
        if prev is None or p.score > prev.score:
            best[p.id] = p
    return list(best.values())


def _softmax(logits: np.ndarray, temperature: float) -> np.ndarray:
    if len(logits) == 0:
        return logits
    t = max(float(temperature), 1e-6)
    z = logits / t
    z = z - float(np.max(z))
    e = np.exp(z)
    return e / (float(e.sum()) + 1e-9)


def attention_fuse_passages(
    candidates: list[KnowledgePassage],
    *,
    query: str,
    temperature: float | None = None,
    retrieval_log_weight: float | None = None,
    evidence_log_weight: float | None = None,
    pathway_balance: bool | None = None,
) -> list[KnowledgePassage]:
    """
    Fuse per-pathway top-k passages with scaled dot-product attention.

    logits_i = (q · k_i) / sqrt(d) + w_r * log(1 + retrieval_score_i) + log(pathway_prior)
    Optional pathway balance: multiply passage weights by softmax(mean logits per pathway).
    """
    unique = _dedupe_candidates(candidates)
    if not unique:
        return []

    temp = RAG_FUSION_ATTENTION_TEMP if temperature is None else temperature
    w_r = RAG_FUSION_RETRIEVAL_LOG_WEIGHT if retrieval_log_weight is None else retrieval_log_weight
    w_n = RAG_FUSION_EVIDENCE_LOG_WEIGHT if evidence_log_weight is None else evidence_log_weight
    balance = RAG_FUSION_PATHWAY_BALANCE if pathway_balance is None else pathway_balance

    from wineclimate.rag.store import embed_texts

    q_mat = embed_texts([query], fit=False)
    k_mat = embed_texts([p.content for p in unique], fit=False)
    q = q_mat[0]
    d = q.shape[0]
    scale = math.sqrt(max(d, 1))
    qn = np.linalg.norm(q)
    if qn < 1e-9:
        attn_logits = np.zeros(len(unique), dtype=float)
    else:
        kn = np.linalg.norm(k_mat, axis=1)
        kn = np.where(kn < 1e-9, 1e-9, kn)
        attn_logits = (k_mat @ q) / (kn * qn * scale)

    if w_r > 0:
        retrieval = np.array([max(0.0, float(p.score)) for p in unique], dtype=float)
        attn_logits = attn_logits + w_r * np.log1p(retrieval)

    for i, p in enumerate(unique):
        attn_logits[i] += _PATHWAY_LOG_PRIOR.get(str(p.pathway), 0.0)
        if w_n > 0:
            attn_logits[i] += w_n * math.log1p(parse_evidence_n(p))

    weights = _softmax(attn_logits, temp)

    if balance and len(unique) > 1:
        pathway_groups: dict[str, list[int]] = {}
        for i, p in enumerate(unique):
            pathway_groups.setdefault(str(p.pathway), []).append(i)
        n_pw = len(pathway_groups)
        pw_logits = np.array(
            [float(np.max(attn_logits[idxs])) for idxs in pathway_groups.values()],
            dtype=float,
        )
        pw = _softmax(pw_logits, temp)
        pw_map = dict(zip(pathway_groups.keys(), pw))
        for i, p in enumerate(unique):
            weights[i] *= pw_map.get(str(p.pathway), 1.0 / n_pw) * n_pw
        weights /= float(weights.sum()) + 1e-9

    ranked = sorted(zip(unique, weights), key=lambda x: x[1], reverse=True)
    fused: list[KnowledgePassage] = []
    for p, w in ranked:
        fused.append(
            p.model_copy(
                update={
                    "score": round(float(w) * 10.0, 4),
                    "attention_weight": round(float(w), 6),
                }
            )
        )
    logger.debug(
        "Attention fusion: n=%s pathways=%s top_w=%.4f",
        len(fused),
        {p.pathway for p, _ in ranked},
        ranked[0][1] if ranked else 0.0,
    )
    return fused
