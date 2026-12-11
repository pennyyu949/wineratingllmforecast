"""Provincial alignment for variety_recommendations_2080."""
from __future__ import annotations

from wineclimate.experiment.variety_recommendations import (
    PROVINCE_CONSENSUS_NOTE,
    RETAIN_SUITABLE_NOTE,
    align_run_variety_recommendation,
    apply_province_consensus_to_run,
    build_province_variety_alignment_prompt_section,
    compute_province_consensus_alts_for_catalog,
    effective_alt_variety_display,
    normalize_suitable_retain_recommendation,
    pick_alternative_when_poor,
    ranked_catalog_alternative_candidates,
    reconcile_variety_recommendation_if_poor,
)
from wineclimate.experiment.suitability_thresholds import SUITABILITY_SUITABLE_MIN


def _run(ssp: str, alt: str, gs: float = 0.7) -> dict:
    return {
        "ssp": ssp,
        "predictions": [{"year": 2080, "growth_suitability": gs, "predicted_rating": 88.0}],
        "variety_recommendations_2080": [
            {"variety": alt, "suitability_score": 0.72, "rationale": "llm"},
        ],
    }


def test_align_syrah_slice_retains_syrah_when_consensus_is_syrah():
    consensus = {"ssp126": "Syrah"}
    run = align_run_variety_recommendation(
        _run("ssp126", "Mourvèdre", gs=0.48),
        current_variety="Syrah",
        province_consensus=consensus,
        country="US",
        province="California",
    )
    rec = run["variety_recommendations_2080"][0]
    assert rec["variety"] == "Syrah"
    assert PROVINCE_CONSENSUS_NOTE in rec["rationale"]


def test_align_suitable_cabernet_retains_when_consensus_is_syrah():
    """Still-suitable slices must not be forced to a provincial switch."""
    consensus = {"ssp126": "Syrah"}
    run = align_run_variety_recommendation(
        _run("ssp126", "Syrah", gs=0.72),
        current_variety="Cabernet Sauvignon",
        province_consensus=consensus,
        country="US",
        province="California",
    )
    rec = run["variety_recommendations_2080"][0]
    assert rec["variety"] == "Cabernet Sauvignon"
    assert RETAIN_SUITABLE_NOTE in rec["rationale"]
    assert effective_alt_variety_display(
        "Cabernet Sauvignon", "Syrah", 0.72, alt_score=0.72
    ) is None


def test_align_marginal_cabernet_gets_syrah_when_consensus_is_syrah():
    consensus = {"ssp126": "Syrah"}
    run = align_run_variety_recommendation(
        _run("ssp126", "Syrah", gs=0.48),
        current_variety="Cabernet Sauvignon",
        province_consensus=consensus,
        country="US",
        province="California",
    )
    assert run["variety_recommendations_2080"][0]["variety"] == "Syrah"


def test_build_province_alignment_prompt_mentions_province():
    text = build_province_variety_alignment_prompt_section(
        "US", "California", "Pinot Noir"
    )
    assert "PROVINCIAL 2080 VARIETY ALIGNMENT" in text
    assert "California" in text
    assert "Pinot Noir" in text


def test_apply_province_consensus_noop_without_consensus():
    run = _run("ssp126", "Syrah")
    out = apply_province_consensus_to_run(
        run,
        country="XX",
        province="Nowhere",
        current_variety="Syrah",
    )
    assert out["variety_recommendations_2080"][0]["variety"] == "Syrah"


def test_pick_alternative_uses_llm_second_when_first_is_current():
    run = {
        "ssp": "ssp585",
        "predictions": [{"year": 2080, "growth_suitability": 0.35, "predicted_rating": 82.0}],
        "variety_recommendations_2080": [
            {"variety": "Pinot Noir", "suitability_score": 0.35, "rationale": "retain"},
            {"variety": "Cabernet Sauvignon", "suitability_score": 0.58, "rationale": "warmer shift"},
        ],
    }
    recs = pick_alternative_when_poor(
        run,
        country="New Zealand",
        province="Central Otago",
        current_variety="Pinot Noir",
    )
    assert recs[0]["variety"] == "Cabernet Sauvignon"
    assert "warmer" in recs[0]["rationale"]


def test_ranked_catalog_candidates_merged_not_province_first_only():
    ranked = ranked_catalog_alternative_candidates(
        "New Zealand", "Marlborough", "Pinot Noir"
    )
    assert ranked[0]["variety"] == "Cabernet Sauvignon"
    assert len(ranked) >= 1


def test_reconcile_poor_pinot_nz_central_otago_suggests_country_alt():
    run = {
        "ssp": "ssp585",
        "predictions": [{"year": 2080, "growth_suitability": 0.35, "predicted_rating": 82.0}],
        "variety_recommendations_2080": [
            {
                "variety": "Pinot Noir",
                "suitability_score": 0.35,
                "rationale": "llm retained pinot",
            }
        ],
    }
    out = reconcile_variety_recommendation_if_poor(
        run,
        country="New Zealand",
        province="Central Otago",
        variety="Pinot Noir",
    )
    rec = out["variety_recommendations_2080"][0]
    assert rec["variety"] != "Pinot Noir"
    assert rec["variety"] == "Cabernet Sauvignon"


def test_effective_alt_none_when_poor_and_same_variety():
    assert (
        effective_alt_variety_display("Pinot Noir", "Pinot Noir", 0.35) is None
    )
    assert effective_alt_variety_display("Pinot Noir", "Cabernet Sauvignon", 0.35) == "Cabernet Sauvignon"


def test_effective_alt_none_when_suitable_and_uplift_below_threshold():
    assert (
        effective_alt_variety_display(
            "Cabernet Sauvignon", "Syrah", 0.72, alt_score=0.74
        )
        is None
    )


def test_normalize_suitable_retain_rewrites_syrah_rec_to_current():
    run = _run("ssp126", "Syrah", gs=0.68)
    out = normalize_suitable_retain_recommendation(
        run, current_variety="Cabernet Sauvignon"
    )
    assert out["variety_recommendations_2080"][0]["variety"] == "Cabernet Sauvignon"


def test_build_province_alignment_prompt_requires_retain_when_suitable():
    text = build_province_variety_alignment_prompt_section(
        "US", "California", "Cabernet Sauvignon"
    )
    assert str(SUITABILITY_SUITABLE_MIN) in text
    assert "retaining" in text.lower() or "retain" in text.lower()
