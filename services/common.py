"""Shared helpers for FastAPI services."""
from __future__ import annotations

from fastapi import HTTPException

from wineclimate.data.world.catalog import is_validate_slice, load_validate_catalog


def require_validate_slice(country: str, province: str, variety: str) -> None:
    if not is_validate_slice(country, province, variety):
        raise HTTPException(
            status_code=422,
            detail={
                "error": "not_validate_slice",
                "message": f"(Country, Province, Variety) must have N>=100 samples: "
                f"{country!r} / {province!r} / {variety!r}",
            },
        )


def catalog_records() -> list[dict]:
    cat = load_validate_catalog()
    return cat.to_dict(orient="records")
