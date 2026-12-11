"""RAG corroboration of historical climate–quality claims (no paid LLM)."""
from __future__ import annotations

import pandas as pd

from wineclimate.experiment.rag_corroboration import (
    best_supporting_excerpts,
    claim_support_summary,
    division_of_labor,
    focus_excerpt,
    label_passage_claims,
    meteorologist_temperature_support,
    retrieve_claim_passages,
)


def test_label_jones_and_mechanistic_passages():
    jones = (
        "Jones (2012) cultivar: Pinot Noir\n"
        '{"name": "Pinot Noir", "t_min_premium": 14.0, "t_max_premium": 16.0, '
        '"outside_band": "under-ripe or over-ripe; typicity readily lost"}'
    )
    modest = (
        "Conversely, modest warming in cool marginal climates can improve "
        "ripening reliability and wine quality—impacts are non-uniform."
    )
    harm = (
        "When mean temperature exceeds a cultivar’s ideal maturity climate, "
        "sugars rise before flavor maturity and acidity declines."
    )
    non_uniform = (
        "allow for gradual shifts and variety-specific thresholds rather than "
        "assuming all regions respond identically to +1 °C."
    )
    labels_j = label_passage_claims(jones)
    labels_m = label_passage_claims(modest)
    labels_h = label_passage_claims(harm)
    labels_n = label_passage_claims(non_uniform)
    assert "variety_windows" in labels_j
    assert "beyond_window_harms" in labels_j
    assert "modest_warming_can_help" in labels_m
    assert "beyond_window_harms" in labels_h
    assert "non_uniform_response" in labels_n


def test_retrieve_prompt_bank_supports_all_four_claims():
    passages = retrieve_claim_passages(index=None, top_k=6)
    support = claim_support_summary(passages)
    assert set(support["claim_id"]) == {
        "variety_windows",
        "modest_warming_can_help",
        "beyond_window_harms",
        "non_uniform_response",
    }
    for _, row in support.iterrows():
        assert int(row["n_supporting"]) >= 1, row["claim_id"]
        assert "retrieval_relevance_at_k" in row
        assert int(row["n_unique_sources"]) >= 1
    excerpts = best_supporting_excerpts(passages)
    assert excerpts["supports_claim"].all()
    modest = excerpts.loc[excerpts["claim_id"].eq("modest_warming_can_help"), "excerpt"].iloc[0]
    assert "modest warming" in modest.lower()
    harm = excerpts.loc[excerpts["claim_id"].eq("beyond_window_harms"), "excerpt"].iloc[0]
    assert "exceed" in harm.lower() or "sugar" in harm.lower()


def test_focus_excerpt_keeps_claim_sentence():
    blob = (
        "When mean temperature exceeds a cultivar’s ideal maturity climate, "
        "sugars rise before flavor. Conversely, modest warming in cool marginal "
        "climates can improve ripening reliability and wine quality."
    )
    modest = focus_excerpt(blob, "modest_warming_can_help")
    harm = focus_excerpt(blob, "beyond_window_harms")
    assert "modest warming" in modest.lower()
    assert "exceeds a cultivar" in harm.lower()
    assert modest != harm


def test_retrieve_uses_synthetic_chunks_only():
    chunks = [
        {
            "text": "Jones t_min_premium Pinot Noir 14 Cabernet Sauvignon 17 cultivar-specific band",
            "source": "synth_jones",
            "pathway": "variety",
        },
        {
            "text": "unrelated soil mineralogy paragraph with no climate words",
            "source": "synth_other",
            "pathway": "context",
        },
    ]
    passages = retrieve_claim_passages(index=None, chunks=chunks, top_k=3)
    variety = passages.loc[passages["claim_id"].eq("variety_windows")]
    assert not variety.empty
    assert "synth_jones" in set(variety["source"])
    assert variety["supports_claim"].any()


def test_meteorologist_temperature_support_ignores_blank():
    factors = pd.DataFrame(
        [
            {
                "temperature_mechanism": "over-ripening / sugar",
                "weight": 10.0,
                "delta_rating": -2.0,
            },
            {
                "temperature_mechanism": "ripening support",
                "weight": 5.0,
                "delta_rating": 0.4,
            },
            {"temperature_mechanism": "", "weight": 99.0, "delta_rating": 0.0},
        ]
    )
    out = meteorologist_temperature_support(factors)
    assert list(out["temperature_mechanism"]) == [
        "over-ripening / sugar",
        "ripening support",
    ]
    assert abs(float(out.loc[0, "share"]) - 10.0 / 15.0) < 1e-6


def test_division_of_labor_keeps_score_rise_statistical():
    labor = division_of_labor()
    rise = labor.loc[labor["question"].str.contains("2001")]
    assert not rise.empty
    assert "prove" in str(rise.iloc[0]["cannot_do"]).lower()
