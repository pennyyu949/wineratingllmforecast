"""Experiment eligibility filtering."""
from __future__ import annotations

from wineclimate.experiment.slice_eligibility import filter_catalog_for_experiment
from wineclimate.data.world.catalog import load_statistical_validate_catalog, load_validate_catalog


def test_filter_catalog_subset():
    stat = load_statistical_validate_catalog()
    exp = load_validate_catalog()
    filtered = filter_catalog_for_experiment(stat, only_recommended=True, exclude_anomalies=True)
    assert len(filtered) == len(exp)
    assert len(exp) <= len(stat)
    assert len(exp) >= 80
