"""Meteorologist run log formatting."""
from __future__ import annotations

from wineclimate.agents.meteorologist_log import (
    _description_informative,
    _overall_factor_fields,
)


def test_description_informative_rejects_name_echo():
    assert not _description_informative("Humidity", "Humidity")
    assert not _description_informative("Precipitation", "Precipitation levels")
    assert _description_informative(
        "Humidity",
        "Higher gs_mean_huss in 2070–2080 raises fungal pressure and uneven ripening risk.",
    )


def test_overall_factor_fields_from_string():
    assert _overall_factor_fields("Temperature") == ("Temperature", "medium", "Temperature")
