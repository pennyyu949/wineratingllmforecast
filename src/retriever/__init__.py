"""Stage 2 — Retriever.

Multi-pathway retrieval (variety, context, geosim, envsim) over a local
literature index. Passages are conflict-filtered and ranked before they are
inserted into the Meteorologist prompt.
"""

from __future__ import annotations

from typing import Any


def retrieve_for_forecast(*args: Any, **kwargs: Any):
    from wineclimate.rag.retriever import retrieve_for_forecast as _retrieve

    return _retrieve(*args, **kwargs)


def empty_retrieval_bundle():
    from wineclimate.rag.retriever import empty_retrieval_bundle as _empty

    return _empty()


__all__ = ["retrieve_for_forecast", "empty_retrieval_bundle"]
