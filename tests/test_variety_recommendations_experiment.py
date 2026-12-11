"""P0 variety_recommendations_2080 backfill and validation."""
from __future__ import annotations

from models.validation import (
    _normalize_variety_recommendations,
    missing_variety_recommendation_2080,
    normalize_meteorologist_result,
    validate_meteorologist_result,
)
from wineclimate.experiment.variety_recommendations import (
    CATALOG_FALLBACK_NOTE,
    catalog_fallback_variety_recommendation_2080,
    ensure_variety_recommendation_2080,
    has_variety_recommendation_2080,
)


def test_keep_highest_suitability_only():
    recs = [
        {"variety": "Chardonnay", "suitability_score": 0.75},
        {"variety": "Pinot Noir", "suitability_score": 0.85},
        {"variety": "Riesling", "suitability_score": 0.65},
    ]
    out = _normalize_variety_recommendations(recs)
    assert len(out) == 1
    assert out[0]["variety"] == "Pinot Noir"
    assert out[0]["suitability_score"] == 0.85


def test_normalize_drops_higher_scored_white_recommendation():
    recs = [
        {"variety": "Chardonnay", "suitability_score": 0.99},
        {"variety": "Syrah", "suitability_score": 0.72},
    ]
    out = _normalize_variety_recommendations(recs)
    assert len(out) == 1
    assert out[0]["variety"] == "Syrah"


def test_catalog_fallback_picks_sibling_variety():
    recs = catalog_fallback_variety_recommendation_2080(
        "US", "Oregon", "Pinot Noir"
    )
    assert len(recs) == 1
    assert recs[0]["variety"] != "Pinot Noir"
    assert CATALOG_FALLBACK_NOTE in recs[0]["rationale"]


def test_ensure_fills_empty_recommendation():
    run = {"variety_recommendations_2080": []}
    ensure_variety_recommendation_2080(
        run, country="US", province="Oregon", variety="Pinot Noir"
    )
    assert has_variety_recommendation_2080(run)
    assert not missing_variety_recommendation_2080(run)


def test_normalize_with_slice_context_fills_fallback():
    reasoning = (
        "Future gs_temp 18.2°C and precipitation 410 mm support Pinot Noir ripening and wine quality. "
        "Acidity risk may rise with heat; inferred from temperature, not measured."
    )
    raw = {
        "predictions": [{"year": 2030, "predicted_rating": 88.0, "reasoning": reasoning}],
        "proof": {
            "claims": [
                {"statement": "Climate supports ripening.", "evidence": [{"type": "prior", "note": "b"}]},
                {"statement": "Rating trend stable.", "evidence": [{"type": "yearly_stat", "field": "trends.rating"}]},
            ]
        },
    }
    out = normalize_meteorologist_result(
        raw,
        [2030],
        country="US",
        province="Oregon",
        variety="Pinot Noir",
    )
    assert has_variety_recommendation_2080(out)
    ok, errs = validate_meteorologist_result(out, [2030], retrieval_ids=None)
    assert ok, errs
