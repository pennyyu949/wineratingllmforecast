"""National vineyard area aligned to wine years."""
from __future__ import annotations

from wineclimate.winemag.vineyard import national_vineyard_area_ha_for_year


def test_exact_year_match():
    by_year = {2010: 400_000.0, 2012: 415_000.0}
    assert national_vineyard_area_ha_for_year(by_year, 2012) == 415_000.0


def test_forward_fill_prior_stat_year():
    by_year = {2010: 400_000.0, 2012: 415_000.0}
    assert national_vineyard_area_ha_for_year(by_year, 2011) == 400_000.0


def test_no_prior_year_returns_none():
    by_year = {2010: 400_000.0}
    assert national_vineyard_area_ha_for_year(by_year, 2000) is None
