"""Unified experiment catalog: dashboard, batch, and holdout scrape."""
from __future__ import annotations

from wineclimate.data.world.catalog import (
    KNOWN_NO_HOLDOUT_SLICES,
    load_holdout_scrape_targets,
    load_slice_catalog,
    load_statistical_validate_catalog,
    load_validate_catalog,
)
from wineclimate.experiment.slice_eligibility import filter_catalog_for_experiment


def test_load_validate_catalog_equals_experiment_scope():
    assert len(load_validate_catalog()) == len(load_slice_catalog("experiment"))
    assert len(load_validate_catalog()) <= len(load_statistical_validate_catalog())


def test_load_validate_catalog_matches_filter_catalog_for_experiment():
    stat = load_statistical_validate_catalog()
    assert len(load_validate_catalog()) == len(
        filter_catalog_for_experiment(stat)
    )


def test_holdout_scrape_targets_subset_of_experiment_catalog():
    exp = load_validate_catalog()
    scrape = load_holdout_scrape_targets(only_missing_holdout=True)
    assert len(scrape) <= len(exp)
    keys_exp = set(zip(exp["country"], exp["province"], exp["variety"]))
    keys_sc = set(zip(scrape["country"], scrape["province"], scrape["variety"]))
    assert keys_sc <= keys_exp


def test_melon_not_in_experiment_catalog():
    exp = load_validate_catalog()
    assert not (
        (exp["country"] == "France")
        & (exp["province"] == "Loire Valley")
        & (exp["variety"] == "Melon")
    ).any()


def test_known_no_holdout_slices_excluded_from_scrape_targets():
    """Manual WE search: no 2017–2020 rows — do not re-scrape."""
    scrape = load_holdout_scrape_targets(only_missing_holdout=True)
    keys = set(zip(scrape["country"], scrape["province"], scrape["variety"]))
    assert scrape.empty
    for c, p, v in KNOWN_NO_HOLDOUT_SLICES:
        assert (c, p, v) not in keys


def test_us_pinot_excluded_when_holdout_rows_present():
    """US California Pinot has scraped holdout in merged CSV — skip re-scrape by default."""
    scrape = load_holdout_scrape_targets(
        countries=("US",),
        provinces=("California",),
        only_missing_holdout=True,
    )
    varieties = set(scrape["variety"])
    assert "Pinot Noir" not in varieties
