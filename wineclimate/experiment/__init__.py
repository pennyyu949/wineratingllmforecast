"""Experiment eligibility and catalog filtering for benchmark runs."""
from wineclimate.experiment.slice_eligibility import (
    assess_slice_eligibility,
    filter_catalog_for_experiment,
    require_experiment_eligible,
)

__all__ = [
    "assess_slice_eligibility",
    "filter_catalog_for_experiment",
    "require_experiment_eligible",
]
