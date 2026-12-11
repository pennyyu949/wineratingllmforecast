"""Future-forecast literature filters (horizon ≥ 2020)."""
from __future__ import annotations

from wineclimate.rag.literature_filters import (
    future_forecast_score,
    has_forecast_horizon_from_2020,
    horizon_years_in_text,
)


def test_horizon_years_extracted():
    assert 2030 in horizon_years_in_text("Projections for 2030 and 2080 under SSP5-8.5")


def test_future_projection_paper_accepted():
    assert has_forecast_horizon_from_2020(
        "Climate change impacts on global wine suitability by 2050",
        "We project wine quality under SSP scenarios through 2080.",
    )


def test_historical_vintage_only_rejected():
    assert not has_forecast_horizon_from_2020(
        "The effect of climate on Burgundy vintage quality rankings",
        "Historical rankings from 1961–2015 compared across growing seasons.",
    )


def test_future_score_higher_for_projection():
    hi = future_forecast_score(
        "Wine and climate change",
        "Future projections to 2050 and 2080 under RCP8.5 scenarios.",
    )
    lo = future_forecast_score(
        "Burgundy vintages",
        "Historical vintage rankings 1961-2015.",
    )
    assert hi > lo
