"""Stage 1 — Structurer.

Builds one region × variety record: yearly ratings, growing-season climate,
trends, coordinates, elevation, and a data-quality flag. No LLM call.
"""

from __future__ import annotations

from typing import Any


def run_structurer(*args: Any, **kwargs: Any):
    from wineclimate.agents.structurer_core import run_structurer as _run

    return _run(*args, **kwargs)


__all__ = ["run_structurer"]
