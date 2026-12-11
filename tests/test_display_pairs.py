"""Display-ready province×variety manifest."""
from __future__ import annotations

import json
from pathlib import Path

from wineclimate.winemag.display_pairs import (
    collect_display_ready_pairs,
    filter_index_to_display_pairs,
    save_display_pairs_manifest,
)


def test_save_and_load_manifest(tmp_path: Path) -> None:
    art = tmp_path / "artifacts"
    art.mkdir()
    runs = [{"ssp": s, "predictions": [{"year": 2080, "predicted_rating": 90.0}]} for s in ("ssp126", "ssp245", "ssp585")]
    payload = {"meteorologist_runs": runs}
    (art / "predict_FR_Bordeaux_Cabernet_Sauvignon_result.json").write_text(
        json.dumps(payload), encoding="utf-8"
    )
    csv_p = tmp_path / "display_pairs.csv"
    json_p = tmp_path / "display_pairs.json"
    save_display_pairs_manifest(
        artifacts_dir=art,
        csv_path=csv_p,
        json_path=json_p,
        only_experiment_recommended=False,
    )
    assert csv_p.is_file()
    data = json.loads(json_p.read_text(encoding="utf-8"))
    assert data["n_pairs"] >= 0


def test_filter_index_to_display_pairs() -> None:
    import pandas as pd

    idx = pd.DataFrame(
        [
            {"country": "US", "province": "CA", "variety": "A", "has_artifact": True},
            {"country": "US", "province": "CA", "variety": "B", "has_artifact": False},
        ]
    )
    disp = pd.DataFrame([{"country": "US", "province": "CA", "variety": "A"}])
    out = filter_index_to_display_pairs(idx, disp)
    assert len(out) == 1
    assert out.iloc[0]["variety"] == "A"
