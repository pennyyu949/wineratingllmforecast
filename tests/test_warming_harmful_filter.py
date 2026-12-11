"""Tests for warming-harmful RAG ablation filter."""
from __future__ import annotations

from wineclimate.rag.schemas import KnowledgePassage
from wineclimate.rag.warming_harmful_filter import (
    is_warming_harmful_text,
    partition_warming_harmful_passages,
)


def _passage(content: str, pid: str = "test:1") -> KnowledgePassage:
    return KnowledgePassage(id=pid, pathway="context", source="test", content=content)


def test_warming_harmful_detected():
    text = (
        "Climate change warming in this wine region may reduce grape quality "
        "and increase heat stress risk for premium viticulture."
    )
    assert is_warming_harmful_text(text)


def test_neutral_warming_kept():
    text = "Growing season warming averaged +1.3 °C across global wine regions during 1950–2000."
    assert not is_warming_harmful_text(text)


def test_beneficial_warming_kept():
    text = (
        "Cool climate Pinot Noir regions may benefit from mild warming, "
        "improving ripening and extending the growing season for wine quality."
    )
    assert not is_warming_harmful_text(text)


def test_partition_removes_harmful_only():
    harmful = _passage(
        "Higher temperatures and warming threaten wine quality decline in vineyards.",
        "bad:1",
    )
    neutral = _passage("SSP5-8.5 projects higher radiative forcing by 2100.", "ok:1")
    kept, excluded = partition_warming_harmful_passages([harmful, neutral])
    assert [p.id for p in kept] == ["ok:1"]
    assert [p.id for p in excluded] == ["bad:1"]
