"""RAG source consistency: larger-sample evidence wins on conflict."""
from __future__ import annotations

from wineclimate.rag.consistency import parse_evidence_n, resolve_source_conflicts
from wineclimate.rag.schemas import KnowledgePassage


def _p(pid: str, content: str, *, n: int | None = None) -> KnowledgePassage:
    return KnowledgePassage(
        id=pid,
        pathway="envsim",
        source=f"slice:x",
        content=content,
        score=0.5,
        evidence_n=n,
    )


def test_parse_evidence_n_from_slice_text():
    p = _p("a", "Validate slice: FR / Bordeaux / Merlot (N=420 reviews).", n=None)
    assert parse_evidence_n(p) == 420


def test_conflict_keeps_larger_n():
    warm = _p(
        "warm",
        "Growing season temperature warming increases wine rating quality.",
        n=80,
    )
    cool = _p(
        "cool",
        "Cooler temperatures lower temperature decline in rating quality.",
        n=400,
    )
    kept, notes = resolve_source_conflicts([warm, cool])
    assert len(kept) == 1
    assert kept[0].id == "cool"
    assert notes
    assert "400" in notes[0] or "cool" in notes[0]


def test_conflict_tiebreak_when_attention_weight_none():
    """Equal N and None attention_weight must not raise (batch Italy/Piedmont)."""
    a = _p(
        "a",
        "Growing season temperature warming increases wine rating quality.",
        n=100,
    )
    b = _p(
        "b",
        "Cooler temperatures lower temperature decline in rating quality.",
        n=100,
    )
    kept, notes = resolve_source_conflicts([a, b])
    assert len(kept) == 1
    assert notes
