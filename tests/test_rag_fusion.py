"""Attention-based multi-pathway RAG fusion."""
from __future__ import annotations

import numpy as np

from wineclimate.rag.fusion import _dedupe_candidates, _softmax, attention_fuse_passages
from wineclimate.rag.schemas import KnowledgePassage


def _passage(pid: str, pathway: str, content: str, score: float) -> KnowledgePassage:
    return KnowledgePassage(
        id=pid,
        pathway=pathway,  # type: ignore[arg-type]
        source=f"src:{pid}",
        content=content,
        score=score,
    )


def test_dedupe_keeps_higher_score():
    a = _passage("x", "variety", "alpha calibration jones", 0.5)
    b = _passage("x", "variety", "alpha calibration jones duplicate", 0.9)
    out = _dedupe_candidates([a, b])
    assert len(out) == 1
    assert out[0].score == 0.9


def test_attention_fuse_orders_by_query_similarity(monkeypatch):
    def fake_embed(texts, *, fit=False):
        del fit
        out = np.zeros((len(texts), 4), dtype=float)
        for i, t in enumerate(texts):
            if "pinot" in t.lower() and "query" not in t.lower():
                out[i, 0] = 1.0
            elif "query pinot" in t.lower():
                out[i, 0] = 1.0
            else:
                out[i, 1] = 1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        norms = np.where(norms < 1e-9, 1e-9, norms)
        return out / norms

    monkeypatch.setattr("wineclimate.rag.store.embed_texts", fake_embed)

    candidates = [
        _passage("1", "variety", "cabernet generic wine", 0.95),
        _passage("2", "geosim", "pinot noir oregon climate study", 0.4),
        _passage("3", "envsim", "syrah hot region", 0.8),
    ]
    fused = attention_fuse_passages(
        candidates,
        query="query pinot oregon forecast",
        pathway_balance=False,
        retrieval_log_weight=0.0,
    )
    assert fused[0].id == "2"
    assert fused[0].attention_weight is not None
    assert abs(sum(p.attention_weight or 0.0 for p in fused) - 1.0) < 0.01


def test_softmax_sums_to_one():
    w = _softmax(np.array([1.0, 2.0, 0.5]), 1.0)
    assert abs(float(w.sum()) - 1.0) < 1e-6
