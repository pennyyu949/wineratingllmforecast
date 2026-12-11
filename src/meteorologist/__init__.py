"""Stage 3 — Meteorologist.

One LLM call per SSP (and optional repeat run). Returns 2017–2080 rating
forecasts, growth suitability, a proof object, and a mechanistic reasoning trace.
"""

from __future__ import annotations

from typing import Any


def run_meteorologist(*args: Any, **kwargs: Any):
    from wineclimate.agents.meteorologist_core import run_meteorologist as _run

    return _run(*args, **kwargs)


__all__ = ["run_meteorologist"]
