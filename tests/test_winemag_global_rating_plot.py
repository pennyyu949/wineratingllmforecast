from __future__ import annotations

from pathlib import Path

import pandas as pd

from scripts.plot_winemag_global_rating import build_summary, rating_quality_fail_count, yearly_rating_summary


def test_yearly_rating_summary_aggregates_numeric_years_and_ratings():
    df = pd.DataFrame(
        {
            "Year": ["2019", "2019", "bad", "2020"],
            "Rating": [88, "92", 95, None],
        }
    )

    out = yearly_rating_summary(df)

    assert len(out) == 1
    assert int(out.iloc[0]["Year"]) == 2019
    assert int(out.iloc[0]["n_samples"]) == 2
    assert float(out.iloc[0]["mean_rating"]) == 90.0


def test_rating_quality_fail_counts_numeric_out_of_scale_only():
    df = pd.DataFrame({"Rating": [80, 100, 79, 101, None, "bad"]})

    assert rating_quality_fail_count(df) == 2


def test_build_summary_reports_rating_span_and_quality_fail():
    df = pd.DataFrame({"Year": [2018, 2020, 2020], "Rating": [87, 91, 79]})
    yearly = yearly_rating_summary(df)

    summary = build_summary(df, yearly, source=Path("historical.csv"))

    assert summary["rating_start_year"] == 2018
    assert summary["rating_end_year"] == 2020
    assert summary["rating_rows"] == 3
    assert summary["quality_fail"] == 1
