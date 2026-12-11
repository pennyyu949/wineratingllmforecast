"""Meteorologist per-year reasoning normalization and detection."""
from __future__ import annotations

from models.validation import (
    near_term_rating_warnings,
    is_empty_or_template_reasoning,
    missing_reasoning_years,
    normalize_meteorologist_result,
)


def test_normalize_leaves_reasoning_empty_not_template():
    raw = {"predictions": [{"year": 2030, "predicted_rating": 88.0}]}
    out = normalize_meteorologist_result(raw, [2030])
    assert out["predictions"][0]["reasoning"] == ""


def test_normalize_preserves_real_reasoning():
    text = (
        "2030 gs_temp 17.5C is near historical Oregon Pinot range; ripening window risk is inferred, "
        "supporting a stable rating."
    )
    raw = {"predictions": [{"year": 2030, "predicted_rating": 88.0, "reasoning": text}]}
    out = normalize_meteorologist_result(raw, [2030])
    assert out["predictions"][0]["reasoning"] == text


def test_normalize_preserves_optional_reasoning_trace():
    raw = {
        "predictions": [
            {
                "year": 2030,
                "predicted_rating": 88.0,
                "reasoning": "2030 gs_temp 17.5C supports ripening and a stable rating.",
                "reasoning_trace": {
                    "evidence": "2030 gs_temp 17.5C",
                    "mechanism": "ripening window remains suitable",
                    "impact": "stable rating",
                    "uncertainty": "chemistry is inferred, not measured",
                },
            }
        ]
    }
    out = normalize_meteorologist_result(raw, [2030])
    assert out["predictions"][0]["reasoning_trace"]["evidence"] == "2030 gs_temp 17.5C"


def test_template_reasoning_detected():
    assert is_empty_or_template_reasoning(
        "Projected rating for 2040 under SSP climate trajectory."
    )


def test_missing_reasoning_years():
    raw = {
        "predictions": [
            {"year": 2030, "predicted_rating": 88.0, "reasoning": "Valid text about temperature."},
            {"year": 2040, "predicted_rating": 87.0},
        ]
    }
    assert missing_reasoning_years(raw, [2030, 2040]) == [2040]


def test_near_term_rating_warnings_detect_optimistic_2030():
    yearly = [{"year": 2015, "rating_mean": 85.0}, {"year": 2017, "rating_mean": 84.0}]
    raw = {
        "predictions": [
            {"year": 2020, "predicted_rating": 86.0},
            {"year": 2030, "predicted_rating": 92.0},
        ]
    }
    warns = near_term_rating_warnings(raw, yearly, max_jump_vs_recent=6.0)
    assert any("2030" in w for w in warns)
