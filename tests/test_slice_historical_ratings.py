"""Per-review historical ratings for dashboard scatter."""
from __future__ import annotations

import pandas as pd

from wineclimate.data.world.slice_ratings import slice_historical_ratings


def test_slice_historical_ratings_one_row_per_review():
    hist = pd.DataFrame(
        {
            "Country": ["US", "US", "US"],
            "Province": ["Oregon", "Oregon", "Oregon"],
            "Variety": ["Pinot Noir", "Pinot Noir", "Pinot Noir"],
            "Year": [1996, 1996, 1997],
            "Rating": [88.0, 92.0, 90.0],
        }
    )
    out = slice_historical_ratings(hist, "US", "Oregon", "Pinot Noir")
    assert len(out) == 3
    assert set(out.columns) == {"year", "rating"}
    y1996 = out[out["year"] == 1996]["rating"].tolist()
    assert sorted(y1996) == [88.0, 92.0]
