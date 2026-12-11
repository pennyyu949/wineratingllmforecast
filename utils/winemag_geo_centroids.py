"""Approximate WGS84 centroids for WineMag dashboard province-level regions."""
from __future__ import annotations

# (country, province) -> (lat, lon); province strings match WineMag after cleaning.
PROVINCE_CENTROIDS: dict[tuple[str, str], tuple[float, float]] = {
    ("Argentina", "Mendoza Province"): (-33.08, -68.83),
    ("Australia", "South Australia"): (-34.93, 138.60),
    ("Australia", "Western Australia"): (-33.95, 115.86),
    ("Austria", "Burgenland"): (47.80, 16.85),
    ("Chile", "Casablanca Valley"): (-33.40, -71.41),
    ("Chile", "Central Valley"): (-34.50, -71.23),
    ("Chile", "Colchagua Valley"): (-34.48, -71.24),
    ("Chile", "Curicó Valley"): (-34.98, -71.23),
    ("Chile", "Leyda Valley"): (-33.60, -71.70),
    ("Chile", "Maipo Valley"): (-33.68, -70.61),
    ("Chile", "Maule Valley"): (-35.43, -71.57),
    ("Israel", "Galilee"): (32.95, 35.30),
    ("France", "Alsace"): (48.05, 7.36),
    ("France", "Beaujolais"): (46.16, 4.72),
    ("France", "Bordeaux"): (44.84, -0.58),
    ("France", "Burgundy"): (47.02, 4.83),
    ("France", "Languedoc-Roussillon"): (43.61, 3.88),
    ("France", "Loire Valley"): (47.39, 0.69),
    ("France", "Rhône Valley"): (44.56, 4.75),
    ("France", "Southwest France"): (44.04, 1.44),
    ("Italy", "Central Italy"): (42.50, 12.50),
    ("Italy", "Lombardy"): (45.46, 10.00),
    ("Italy", "Northeastern Italy"): (45.74, 12.24),
    ("Italy", "Piedmont"): (44.70, 8.00),
    ("Italy", "Sicily & Sardinia"): (37.50, 14.02),
    ("Italy", "Southern Italy"): (40.85, 16.60),
    ("Italy", "Tuscany"): (43.46, 11.05),
    ("Italy", "Veneto"): (45.44, 11.00),
    ("New Zealand", "Central Otago"): (-45.03, 169.20),
    ("New Zealand", "Marlborough"): (-41.51, 173.96),
    ("Portugal", "Alentejano"): (38.57, -7.91),
    ("Portugal", "Alentejo"): (38.57, -7.91),
    ("Portugal", "Douro"): (41.16, -7.55),
    ("Portugal", "Dão"): (40.51, -7.87),
    ("Portugal", "Lisboa"): (38.72, -9.14),
    ("Portugal", "Tejo"): (39.24, -8.42),
    ("Spain", "Catalonia"): (41.39, 1.70),
    ("Spain", "Central Spain"): (40.42, -3.70),
    ("Spain", "Levante"): (39.47, -0.38),
    ("Spain", "Northern Spain"): (42.47, -2.45),
    ("South Africa", "Stellenbosch"): (-33.93, 18.87),
    ("US", "California"): (38.50, -122.30),
    ("US", "New York"): (42.45, -76.50),
    ("US", "Oregon"): (45.00, -123.04),
    ("US", "Virginia"): (38.00, -78.50),
    ("US", "Washington"): (46.20, -119.20),
}

# Approximate median vineyard elevation (m) for EnvSim / terroir (province-level).
PROVINCE_ELEVATION_M: dict[tuple[str, str], float] = {
    ("Argentina", "Mendoza Province"): 950.0,
    ("Australia", "South Australia"): 380.0,
    ("Australia", "Western Australia"): 220.0,
    ("Austria", "Burgenland"): 180.0,
    ("Chile", "Casablanca Valley"): 380.0,
    ("Chile", "Central Valley"): 520.0,
    ("Chile", "Colchagua Valley"): 420.0,
    ("Chile", "Curicó Valley"): 280.0,
    ("Chile", "Leyda Valley"): 220.0,
    ("Chile", "Maipo Valley"): 650.0,
    ("Chile", "Maule Valley"): 320.0,
    ("Israel", "Galilee"): 520.0,
    ("France", "Alsace"): 240.0,
    ("France", "Beaujolais"): 280.0,
    ("France", "Bordeaux"): 45.0,
    ("France", "Burgundy"): 270.0,
    ("France", "Languedoc-Roussillon"): 150.0,
    ("France", "Loire Valley"): 90.0,
    ("France", "Rhône Valley"): 220.0,
    ("France", "Southwest France"): 180.0,
    ("Italy", "Central Italy"): 320.0,
    ("Italy", "Lombardy"): 280.0,
    ("Italy", "Northeastern Italy"): 180.0,
    ("Italy", "Piedmont"): 320.0,
    ("Italy", "Sicily & Sardinia"): 380.0,
    ("Italy", "Southern Italy"): 420.0,
    ("Italy", "Tuscany"): 280.0,
    ("Italy", "Veneto"): 120.0,
    ("New Zealand", "Central Otago"): 320.0,
    ("New Zealand", "Marlborough"): 80.0,
    ("Portugal", "Alentejano"): 220.0,
    ("Portugal", "Alentejo"): 220.0,
    ("Portugal", "Douro"): 380.0,
    ("Portugal", "Dão"): 480.0,
    ("Portugal", "Lisboa"): 120.0,
    ("Portugal", "Tejo"): 90.0,
    ("Spain", "Catalonia"): 320.0,
    ("Spain", "Central Spain"): 720.0,
    ("Spain", "Levante"): 420.0,
    ("Spain", "Northern Spain"): 480.0,
    ("South Africa", "Stellenbosch"): 180.0,
    ("US", "California"): 280.0,
    ("US", "New York"): 280.0,
    ("US", "Oregon"): 180.0,
    ("US", "Virginia"): 220.0,
    ("US", "Washington"): 380.0,
}

_COUNTRY_ELEVATION_M: dict[str, float] = {
    "Argentina": 900.0,
    "Australia": 300.0,
    "Austria": 350.0,
    "Chile": 450.0,
    "France": 200.0,
    "Israel": 500.0,
    "Italy": 300.0,
    "New Zealand": 200.0,
    "Portugal": 250.0,
    "South Africa": 200.0,
    "Spain": 450.0,
    "US": 300.0,
}

_COUNTRY_CENTROIDS: dict[str, tuple[float, float]] = {
    "Argentina": (-34.60, -58.38),
    "Australia": (-25.27, 133.78),
    "Austria": (47.52, 14.55),
    "Chile": (-35.68, -71.54),
    "France": (46.23, 2.21),
    "Israel": (31.05, 34.85),
    "Italy": (41.87, 12.57),
    "South Africa": (-30.56, 22.94),
    "New Zealand": (-40.90, 174.89),
    "Portugal": (39.40, -8.22),
    "Spain": (40.46, -3.75),
    "US": (39.83, -98.58),
}


def _province_centroid_exact(country: str, province: str) -> tuple[float, float] | None:
    c = str(country or "").strip()
    p = str(province or "").strip()
    if not c or not p:
        return None
    hit = PROVINCE_CENTROIDS.get((c, p))
    if hit:
        return hit
    for (cc, pp), coord in PROVINCE_CENTROIDS.items():
        if cc == c and pp.lower() == p.lower():
            return coord
    return None


def _province_elevation_exact(country: str, province: str) -> float | None:
    c = str(country or "").strip()
    p = str(province or "").strip()
    if not c or not p:
        return None
    hit = PROVINCE_ELEVATION_M.get((c, p))
    if hit is not None:
        return float(hit)
    for (cc, pp), elev in PROVINCE_ELEVATION_M.items():
        if cc == c and pp.lower() == p.lower():
            return float(elev)
    return None


def province_elevation_m(country: str, province: str) -> float | None:
    """Median vineyard elevation (m) for a WineMag province, or country fallback."""
    c = str(country or "").strip()
    p = str(province or "").strip()
    if not c:
        return None
    hit = _province_elevation_exact(c, p)
    if hit is not None:
        return hit
    return _COUNTRY_ELEVATION_M.get(c)


def province_centroid(country: str, province: str) -> tuple[float, float] | None:
    c = str(country or "").strip()
    p = str(province or "").strip()
    if not c:
        return None
    hit = _province_centroid_exact(c, p)
    if hit:
        return hit
    return _COUNTRY_CENTROIDS.get(c)


def province_centroid_with_source(country: str, province: str) -> tuple[float | None, float | None, str]:
    """Return ``(lat, lon, source)`` where source is ``province``, ``country_fallback``, or ``missing``."""
    c = str(country or "").strip()
    p = str(province or "").strip()
    hit = _province_centroid_exact(c, p)
    if hit:
        return hit[0], hit[1], "province"
    country_hit = _COUNTRY_CENTROIDS.get(c)
    if country_hit:
        return country_hit[0], country_hit[1], "country_fallback"
    return None, None, "missing"
