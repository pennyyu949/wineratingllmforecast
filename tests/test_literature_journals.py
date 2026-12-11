"""Candidate journal helpers for RAG literature search."""
from __future__ import annotations

from wineclimate.rag.literature_journals import (
    CANDIDATE_JOURNALS,
    matches_candidate_journal,
    scholar_search_queries,
)


def test_food_chemistry_is_one_of_defaults():
    assert "Food Chemistry" in CANDIDATE_JOURNALS
    assert len(CANDIDATE_JOURNALS) >= 3
    assert "OENO One" not in CANDIDATE_JOURNALS


def test_matches_food_chemistry_venue():
    assert matches_candidate_journal("Food Chemistry")
    assert matches_candidate_journal("FOOD CHEMISTRY, Elsevier")


def test_matches_nature_family():
    assert matches_candidate_journal("Nature Climate Change")
    assert matches_candidate_journal("Nature Food")
    assert matches_candidate_journal("Nature")
    assert not matches_candidate_journal("Journal of Human Nature and Wine Studies")


def test_nature_in_default_candidates():
    assert "Nature Climate Change" in CANDIDATE_JOURNALS
    assert "Nature Food" in CANDIDATE_JOURNALS


def test_scholar_queries_include_journal_passes():
    qs = scholar_search_queries(
        "wine climate projection",
        candidate_journals=("Food Chemistry", "Climatic Change"),
    )
    assert len(qs) == 3
    assert any("Food Chemistry" in q for q in qs[1:])
    assert any("Climatic Change" in q for q in qs[1:])
