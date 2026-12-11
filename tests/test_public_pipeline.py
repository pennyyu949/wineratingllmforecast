"""Public package surface for the four forecast stages."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from meteorologist import run_meteorologist
from quality_check import (
    assess_meteorologist_understanding,
    assess_slice_data_quality_detailed,
    require_experiment_eligible,
    validate_meteorologist_result,
)
from retriever import empty_retrieval_bundle, retrieve_for_forecast
from structurer import run_structurer


def test_public_stages_are_callable() -> None:
    assert callable(run_structurer)
    assert callable(retrieve_for_forecast)
    assert callable(empty_retrieval_bundle)
    assert callable(run_meteorologist)
    assert callable(assess_slice_data_quality_detailed)
    assert callable(require_experiment_eligible)
    assert callable(validate_meteorologist_result)
    assert callable(assess_meteorologist_understanding)
