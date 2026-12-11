"""Human-readable WineMag province / growing-region labels for figures and tables."""
from __future__ import annotations

CHILE_CENTRAL_VALLEY_LABEL = "Central Valley"

# Inland Valle Central sub-appellations in WineMag — merged to Central Valley for publication.
# Casablanca Valley and Leyda Valley are coastal; kept as separate growing regions.
_CHILE_CENTRAL_VALLEY_PROVINCES: frozenset[str] = frozenset(
    {
        "Central Valley",
        "Maipo Valley",
        "Colchagua Valley",
        "Curicó Valley",
        "Maule Valley",
    }
)

_PROVINCE_DISPLAY_ALIASES: dict[tuple[str, str], str] = {
    ("Argentina", "Mendoza Province"): "Mendoza",
    ("France", "Burgundy"): "Bourgogne",
    ("US", "New York"): "New York State",
}

# Reverse map from publication labels back to internal geo / artifact keys.
_PROVINCE_GEO_LOOKUP_ALIASES: dict[tuple[str, str], tuple[str, str]] = {
    ("France", "Bourgogne"): ("France", "Burgundy"),
    ("Argentina", "Mendoza"): ("Argentina", "Mendoza Province"),
    ("US", "New York State"): ("US", "New York"),
}


def province_geo_lookup_key(country: str, province: str) -> tuple[str, str]:
    """Map publication-facing growing-region names back to internal geo keys."""
    c = str(country or "").strip()
    p = str(province or "").strip()
    return _PROVINCE_GEO_LOOKUP_ALIASES.get((c, p), (c, p))


def province_display_label(country: str, province: str) -> str:
    """Map internal province keys to publication-facing growing-region names."""
    c = str(country or "").strip()
    p = str(province or "").strip()
    if not p:
        return p
    alias = _PROVINCE_DISPLAY_ALIASES.get((c, p))
    if alias:
        return alias
    if c == "Chile" and p in _CHILE_CENTRAL_VALLEY_PROVINCES:
        return CHILE_CENTRAL_VALLEY_LABEL
    return p


def catalog_growing_region_label(row: object) -> str:
    """Growing-region label for experiment catalog rows (country + province)."""
    if hasattr(row, "get"):
        country = row.get("country")
        province = row.get("province")
        region_display = row.get("region_display")
    else:
        country = province = region_display = None
    p = str(province or "").strip()
    if p:
        return province_display_label(str(country or ""), p)
    return str(region_display or "").strip() or p


def sort_growing_region_labels(regions: list[str]) -> list[str]:
    """Publication-friendly order (Bordeaux, Casablanca, California, …); unknown names last."""
    unique = [str(r).strip() for r in regions if str(r).strip()]
    if not unique:
        return []
    preferred = (
        "Bordeaux",
        "Bourgogne",
        "Casablanca Valley",
        "California",
        "Central Italy",
        "Central Valley",
        "Galilee",
        "Leyda Valley",
        "Loire Valley",
        "Marlborough",
        "Mendoza",
        "New York State",
        "Northeastern Italy",
        "Oregon",
        "South Australia",
        "Stellenbosch",
        "Tuscany",
        "Virginia",
        "Washington",
    )
    rank = {name: idx for idx, name in enumerate(preferred)}

    def _sort_key(name: str) -> tuple[int, str]:
        return (rank.get(name, 10_000), name.casefold())

    return sorted(dict.fromkeys(unique), key=_sort_key)


def join_growing_region_labels(regions: list[str]) -> str:
    """Semicolon-separated growing regions in publication order."""
    return "; ".join(sort_growing_region_labels(regions))
