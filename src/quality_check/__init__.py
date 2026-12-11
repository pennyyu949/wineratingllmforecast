"""Quality Check.

Three checks, kept separate from the forecast itself:

- slice data quality and experiment eligibility (before a forecast)
- Meteorologist JSON, rating scale, and mechanistic reasoning (after a forecast)
- understanding rubric on a saved artifact (proof citations and reasoning trace)
"""

from __future__ import annotations

from typing import Any


def assess_slice_data_quality_detailed(*args: Any, **kwargs: Any):
    from wineclimate.rag.data_quality import assess_slice_data_quality_detailed as _assess

    return _assess(*args, **kwargs)


def require_experiment_eligible(*args: Any, **kwargs: Any):
    from wineclimate.experiment.slice_eligibility import require_experiment_eligible as _require

    return _require(*args, **kwargs)


def validate_meteorologist_result(*args: Any, **kwargs: Any):
    from models.validation import validate_meteorologist_result as _validate

    return _validate(*args, **kwargs)


def assess_meteorologist_understanding(*args: Any, **kwargs: Any):
    from wineclimate.experiment.understanding import assess_meteorologist_understanding as _assess

    return _assess(*args, **kwargs)


__all__ = [
    "assess_slice_data_quality_detailed",
    "require_experiment_eligible",
    "validate_meteorologist_result",
    "assess_meteorologist_understanding",
]
