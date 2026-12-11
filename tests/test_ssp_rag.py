"""SSP scenario content in RAG index and retrieval queries."""
from __future__ import annotations

from wineclimate.rag.chunking import chunk_prompt_bank
from wineclimate.rag.ssp_climate import ssp_literature_query_suffix, ssp_rag_query
from wineclimate.ssp_labels import ssp_display_name


def test_ssp_display_name():
    assert ssp_display_name("ssp126") == "SSP1-2.6"
    assert ssp_display_name("ssp245") == "SSP2-4.5"
    assert ssp_display_name("SSP585") == "SSP5-8.5"


def test_ssp_scenarios_chunked_for_rag():
    chunks = chunk_prompt_bank()
    ssp_chunks = [c for c in chunks if "ssp_scenarios_climate" in c.get("source", "")]
    assert ssp_chunks
    text = " ".join(c["text"] for c in ssp_chunks).lower()
    assert "ssp1-2.6" in text or "ssp126" in text
    assert "ssp5-8.5" in text or "ssp585" in text


def test_ssp_rag_query_includes_active_scenario():
    q = ssp_rag_query({"variety": "Pinot Noir", "region": {"country": "FR", "province": "Bordeaux"}}, ssp="ssp585")
    assert "ssp585" in q
    assert "SSP5-8.5" in q or "8.5" in q


def test_ssp_literature_suffix_covers_three_scenarios():
    s = ssp_literature_query_suffix("ssp245").lower()
    assert "ssp1-2.6" in s
    assert "ssp2-4.5" in s
    assert "ssp5-8.5" in s
