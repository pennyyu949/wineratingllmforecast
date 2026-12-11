"""WineMag editorial rating quality tiers."""
from __future__ import annotations

from wineclimate.winemag.rating_quality import (
    classify_winemag_rating,
    format_winemag_quality_short,
    winemag_quality_reference_table,
)


def test_classify_boundaries():
    assert classify_winemag_rating(100).label == "Classic"
    assert classify_winemag_rating(98).label == "Classic"
    assert classify_winemag_rating(97).label == "Superb"
    assert classify_winemag_rating(94).label == "Superb"
    assert classify_winemag_rating(93).label == "Excellent"
    assert classify_winemag_rating(90).label == "Excellent"
    assert classify_winemag_rating(89).label == "Very Good"
    assert classify_winemag_rating(87).label == "Very Good"
    assert classify_winemag_rating(86).label == "Good"
    assert classify_winemag_rating(83).label == "Good"
    assert classify_winemag_rating(82).label == "Acceptable"
    assert classify_winemag_rating(80).label == "Acceptable"


def test_below_scale_returns_none():
    assert classify_winemag_rating(79) is None
    assert classify_winemag_rating(None) is None
    assert format_winemag_quality_short(79) == "—"


def test_reference_table_rows():
    tbl = winemag_quality_reference_table()
    assert len(tbl) == 6
    assert tbl.iloc[0]["Quality"] == "Classic"
    assert tbl.iloc[-1]["Quality"] == "Acceptable"
