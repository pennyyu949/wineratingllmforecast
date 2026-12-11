"""Source attribution line formatting for RAG prompt injection."""
from __future__ import annotations

from wineclimate.rag.schemas import KnowledgePassage
from wineclimate.rag.source_attribution import (
    build_source_attribution,
    format_attributed_passage,
    format_authors_et_al,
    passage_body_for_prompt,
)


def test_authors_et_al():
    assert format_authors_et_al("RE Davis, RA Dimon, GV Jones") == "Davis et al."
    assert format_authors_et_al("Smith") == "Smith"


def test_literature_attribution_line():
    content = """# Climate on Burgundy
## Metadata
- **Authors**: RE Davis, RA Dimon, GV Jones, B Bois
- **Year**: 2019
- **Venue**: OENO One

## Abstract

Growing season temperature drives quality.
"""
    p = KnowledgePassage(
        id="lit:geosim:1",
        pathway="geosim",
        source="literature:vintage:test",
        content=content,
        composite_score=0.812,
    )
    assert build_source_attribution(p) == "Davis et al. 2019 - OENO One"
    out = format_attributed_passage(p)
    assert out.startswith("[Source: Davis et al. 2019 - OENO One, Relevance: 0.812")
    assert "(passage_id: lit:geosim:1)" in out
    assert "Growing season temperature" in out
    assert "## Metadata" not in passage_body_for_prompt(content)
