"""Structured RAG-to-prompt: composite score and top-N selection."""
from __future__ import annotations

from wineclimate.rag.prompt_integration import (
    classify_source_tier,
    composite_passage_score,
    rank_and_select_for_prompt,
    source_reliability_score,
)
from wineclimate.rag.schemas import KnowledgePassage


def _p(**kw) -> KnowledgePassage:
    base = dict(
        id="test:1",
        pathway="geosim",
        source="literature:foo",
        content="Abstract about warming.",
        score=0.5,
    )
    base.update(kw)
    return KnowledgePassage(**base)


def test_peer_reviewed_beats_grey_literature():
    peer = _p(
        source="literature:peer",
        content="## Metadata\n- **Venue**: Nature Climate Change\n## Abstract\nWarming.",
        tags=["candidate_journal"],
    )
    grey = _p(
        source="literature:grey",
        content="## Metadata\n- **Source**: Google Scholar ingest\n## Abstract\nWarming.",
        score=0.9,
    )
    assert classify_source_tier(peer) == "peer_reviewed_journal"
    assert classify_source_tier(grey) == "scholarly_literature"
    assert source_reliability_score(peer) > source_reliability_score(grey)


def test_jones_tier_authoritative():
    jones = _p(
        pathway="variety",
        source="jones_2012_climate_maturity_groupings.json",
        content="Jones cultivar maturity window",
    )
    assert classify_source_tier(jones) == "authoritative_species_db"


def test_rank_keeps_top_n_by_composite():
    passages = [
        _p(id="low", score=0.1, source="literature:a", content="## Source**: web"),
        _p(
            id="high",
            score=0.4,
            source="slice:FR:Bordeaux:Merlot",
            content="Validate slice (N=500 reviews). rating grow temperature",
            pathway="envsim",
            envsim_score=0.9,
            evidence_n=500,
        ),
        _p(id="mid", score=0.3, source="ssp_scenarios_climate.md", pathway="context", content="SSP"),
        _p(id="x1", score=0.2, source="lit:1", content="web"),
        _p(id="x2", score=0.2, source="lit:2", content="web"),
        _p(id="x3", score=0.2, source="lit:3", content="web"),
    ]
    top = rank_and_select_for_prompt(passages, top_n=5)
    assert len(top) == 5
    assert top[0].id == "high"
    assert all(p.composite_score is not None for p in top)
