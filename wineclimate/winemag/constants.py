"""WineMag dashboard / ETL constants."""
from __future__ import annotations

import re

from wineclimate.paths import project_root

DEFAULT_CSV = project_root() / "datasets" / "world" / "winemag-data-130k-v2.csv"
DEFAULT_VINEYARD_XLSX = project_root() / "datasets" / "world" / "vineyard.xlsx"
DEFAULT_SAMPLE_GEO_CACHE = project_root() / "datasets" / "world" / "winemag_sample_geo_cache.csv"

# Countries excluded from the world validate pipeline (climate + LLM experiments).
# China is not in scope (no validate slices; vineyard area not joined).
EXCLUDED_WINEMAG_COUNTRIES: frozenset[str] = frozenset({"China"})

# WineMag country -> vineyard.xlsx ``Region/Country`` (in-scope countries only).
WINEMAG_COUNTRY_TO_VINEYARD_REGION: dict[str, str] = {
    "US": "United States of America",
    "England": "United Kingdom",
    "Luxembourg": "Luxemburg",
    "Macedonia": "Republic of North Macedonia",
}

MIN_SAMPLES_PER_SLICE = 100
HOLDOUT_YEARS: tuple[int, ...] = (2017, 2018, 2019, 2020)
VAL_2425_YEARS: tuple[int, ...] = (2024, 2025)
WHOLE_WORLD_CHOICE = "Whole world"
REGION_MERGE_LOW = 62.0
REGION_MERGE_HIGH = 85.0
DEFAULT_VARIETY_MERGE_THRESHOLD = 88.0
ENABLE_SAMPLE_LLM_GEO = False
PREP_DATA_CACHE_VERSION = 2

DROP_PROVINCE_OR_REGION1_OTHER = frozenset({"other", "others"})
DROP_VARIETY_EXACT = frozenset({"red blend"})

# WineMag catalog variety strings that are unambiguously white (red-wine experiment scope).
# Kept in sync with Italy audit rows tagged ``explicit_white_grape``.
EXPLICIT_WHITE_GRAPE_VARIETIES: frozenset[str] = frozenset(
    s.casefold()
    for s in (
        "Verdicchio",
        "Turbiana",
        "Friulano",
        "Pinot Bianco",
        "Pinot Blanc",
        "Grillo",
        "Fiano",
        "Greco",
        "Vernaccia",
        "Garganega",
        "Glera",
        "Trebbiano",
        "Catarratto",
        "Cortese",
        "Arneis",
        "Pecorino",
        "Ribolla Gialla",
        "Carricante",
        "Insolia",
        "Macabeo",
        "Xarel-lo",
        "Parellada",
        "Viura",
        "Albariño",
        "Albarino",
        "Assyrtiko",
        "Furmint",
        "Müller-Thurgau",
        "Muller-Thurgau",
        "Muscat",
        "Moscato",
        "Muscat Blanc",
        "Melon",
        "Melon de Bourgogne",
        "Muscadet",
        "Torrontés",
        "Torrontes",
    )
)

NON_RED_VARIETY_RES = tuple(
    re.compile(p, re.I)
    for p in (
        r"\br[oó]s[eé]\b",
        r"\bwhite\b",
        r"\b(blanc|blanco)\b",
        r"\b(riesling|chardonnay|sparkling|champagne|prosecco|cava|sherry)\b",
        r"\b(sparkling|champagne)\s+blend\b",
        r"white\s*[- ]?\s*blend",
        r"\bwhite\s+port\b",
        r"\bport\b",
        r"\b(vermouth|aperitif|ap[eé]ritif)\b",
        r"\b(ice\s+wine|eiswein|icewine)\b",
        r"\b(fruit\s+wine|sangria|mulled)\b",
        r"\b(cider|mead|sake)\b",
        r"\borange\s+wine\b",
        r"\borange\s+muscat\b",
        r"\bpinot\s+gris\b",
        r"\bpinot\s+grigio\b",
        r"\bgew[uü]rztraminer\b",
        r"\b(viognier|vermentino|albari[nñ]o|semillon|chenin|verdejo|furmint)\b",
        r"\b(moscato|moscatel)\b",
        r"\b(gr[uü]ner\s+veltliner|gruener\s+veltliner)\b",
        r"\b(tokaji|sauternes)\b",
        r"\b(pedro\s+xim[eé]nez|palomino|air[eé]n)\b",
        r"\b(verdicchio|turbiana|friulano|garganega|glera|grillo|fiano|vernaccia)\b",
        r"\bgreco\b",
        r"\bpinot\s+bianco\b",
        r"\bpinot\s+blanc\b",
        r"\b(catarratto|cortese|arneis|pecorino|ribolla)\b",
        r"\b(trebbiano|ugni\s+blanc)\b",
    )
)

YEAR_FROM_TITLE_RE = re.compile(r"\b((?:19|20)\d{2})\b")
