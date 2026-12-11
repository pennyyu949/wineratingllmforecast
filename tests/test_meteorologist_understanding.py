"""Mechanistic reasoning checks for Meteorologist outputs."""
from __future__ import annotations

from models.validation import validate_mechanistic_reasoning
from wineclimate.experiment.understanding import (
    artifact_has_identical_ssp_ratings,
    assess_meteorologist_understanding,
    claims_measured_chemistry,
    score_ssp_consistency,
)


def _good_run():
    return {
        "ssp": "ssp126",
        "predictions": [
            {
                "year": 2030,
                "predicted_rating": 89.0,
                "growth_suitability": 0.7,
                "confidence": 0.8,
                "reasoning": (
                    "Future gs_temp (18.2°C) and precipitation (410 mm) remain near the historical range, "
                    "supporting Pinot Noir ripening window and wine quality. Acidity risk "
                    "is an inferred mechanism from temperature, not a measured value."
                ),
                "key_factors": [],
            }
        ],
        "proof": {
            "claims": [
                {
                    "statement": "Temperature and precipitation evidence support stable ripening risk.",
                    "evidence": [{"type": "retrieval", "ref": "pb:context:1"}],
                },
                {
                    "statement": "Historical rating trend gives yearly_stat support.",
                    "evidence": [{"type": "yearly_stat", "field": "trends.rating", "value": "steady"}],
                },
            ]
        },
        "overall_key_factors": [
            {
                "factor": "Pinot Noir ripening",
                "importance": "high",
                "description": "Variety-specific quality risk inferred from available climate evidence.",
            }
        ],
    }


def test_understanding_passes_with_grounded_mechanism():
    assessment = assess_meteorologist_understanding(
        _good_run(), retrieval_ids={"pb:context:1"}
    )
    assert assessment.mechanism_score >= 2
    assert assessment.evidence_score >= 2
    assert assessment.climate_number_rate == 1.0
    assert assessment.proof_citation_rate == 1.0
    assert assessment.passed


def test_template_reasoning_fails_validation():
    run = _good_run()
    run["predictions"][0]["reasoning"] = "Projected rating for 2030 under SSP climate trajectory."
    ok, errors = validate_mechanistic_reasoning(run, retrieval_ids={"pb:context:1"})
    assert not ok
    assert any("template reasoning" in err for err in errors)


def test_measured_chemistry_claim_is_flagged():
    run = _good_run()
    run["predictions"][0]["reasoning"] = (
        "The data show acidity decreased as temperature increased, improving the rating."
    )
    ok, errors = validate_mechanistic_reasoning(run, retrieval_ids={"pb:context:1"})
    assert not ok
    assert any("chemistry" in err for err in errors)


def test_claims_measured_chemistry_flags_direct_assertions():
    assert claims_measured_chemistry("The data show acidity decreased as temperature rose.")
    assert claims_measured_chemistry("Observed pH was lower in the hot years.")
    assert claims_measured_chemistry("Sugar levels increased with heat accumulation.")


def test_claims_measured_chemistry_ignores_may_and_likely_hedges():
    assert not claims_measured_chemistry(
        "The higher temperature may lead to increased sugar levels, but vine stress could reduce phenolic development."
    )
    assert not claims_measured_chemistry(
        "Elevated temperatures likely reduced acidity, impacting balance."
    )
    assert not claims_measured_chemistry(
        "Warmer conditions could increase sugar accumulation and potentially raise alcohol levels."
    )


def test_claims_measured_chemistry_ignores_phenolic_inference_phrases():
    assert not claims_measured_chemistry(
        "Increased solar radiation (296 W/m²) enhances phenolic development, contributing to structure."
    )
    assert not claims_measured_chemistry(
        "Solar radiation (286 W/m²) are favorable for phenolic development."
    )
    assert not claims_measured_chemistry(
        "Humidity and gs_temp are consistent with favorable ripening, enabling high phenolic maturity."
    )
    assert not claims_measured_chemistry(
        "Heat stress may cause overripe fruit and reduced acidity as an inferred mechanism."
    )
    assert not claims_measured_chemistry(
        "Phenolic levels are critical for wine quality and are influenced by radiation."
    )


def test_identical_ssp_ratings_detected():
    def _run(ssp: str, rating: float):
        return {
            "ssp": ssp,
            "predictions": [
                {
                    "year": 2030,
                    "predicted_rating": rating,
                    "reasoning": f"Under {ssp} scenario, gs_temp supports ripening.",
                }
            ],
            "proof": {"claims": []},
        }

    runs = [_run("ssp126", 88.0), _run("ssp245", 88.02), _run("ssp585", 88.01)]
    _, warnings = score_ssp_consistency(runs)
    assert any("nearly identical" in w for w in warnings)
    assert artifact_has_identical_ssp_ratings(runs)


def test_divergent_ssp_ratings_not_flagged_identical():
    runs = [
        {"ssp": "ssp126", "predictions": [{"year": 2030, "predicted_rating": 85.0, "reasoning": "ssp126 path"}]},
        {"ssp": "ssp585", "predictions": [{"year": 2030, "predicted_rating": 92.0, "reasoning": "ssp585 path"}]},
    ]
    assert not artifact_has_identical_ssp_ratings(runs)


def test_barbera_style_reasoning_passes_understanding():
    run = _good_run()
    run["predictions"][0]["reasoning"] = (
        "Future gs_temp (18.2°C) and precipitation (0.3 mm/day) support ripening. "
        "Increased solar radiation (296 W/m²) enhances phenolic development, an inferred "
        "quality mechanism rather than a measured analyte. Acidity risk may rise with heat."
    )
    assessment = assess_meteorologist_understanding(
        run, retrieval_ids={"pb:context:1"}, require_retrieval=False
    )
    assert not any("chemistry" in w for w in assessment.warnings)
    assert assessment.passed
