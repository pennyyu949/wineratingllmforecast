"""
WineMag → macro region (config.PREPROCESSED_DIRS) and vintage-from-title helpers.

Used by scripts/winemag_climate_year_gap_report.py and
scripts/archive/build_winemag_region_variety_align.py.
"""
from __future__ import annotations

import re
from typing import Optional, Set, Tuple

import pandas as pd

_TITLE_YEAR_RE = re.compile(r"\b(19\d{2}|20[0-2]\d)\b")

# WineMag ``variety`` strings that indicate a white (or white-dominant) listing — out of scope
# for this project's red-focused regional climate grids. Checked for every macro after exact
# regional label matches fail.
_WHITE_WINE_VARIETY_SUBSTRINGS: Tuple[str, ...] = (
    "white blend",
    "white-blend",
    "white wine",
    "white bordeaux",
    "bordeaux blanc",
    "sauvignon blanc",
    "semillon",
    "sémillon",
    "muscadelle",
    "riesling",
    "gewürztraminer",
    "gewurztraminer",
    "pinot gris",
    "pinot grigio",
    "pinot blanc",
    "chardonnay",
    "chenin blanc",
    "viura",
    "verdejo",
    "vermentino",
    "trebbiano",
    "ugni blanc",
    "moscato",
    "moscatel",
    "furmint",
    "assyrtiko",
    "albariño",
    "albarino",
    "torrontés",
    "torrontes",
    "vernaccia",
    "cortese",
    "arneis",
    "pecorino",
    "verdicchio",
    "grüner veltliner",
    "gruner veltliner",
    "müller-thurgau",
    "muller-thurgau",
    "white zinfandel",
    "palomino",
    "pedro ximénez",
    "pedro ximenez",
    "macabeo",
    "xarel-lo",
    "xarel·lo",
    "parellada",
    "glera",
    "melon de bourgogne",
    "muscadet",
    "fiano",
    "greco bianco",
    "ribolla gialla",
    "carricante",
    "insolia",
    "grillo",
    "catarratto",
    "viognier",
)

# Rosé / pink wine listings — not in scope for red-only regional climate studies.
_ROSE_WINE_SUBSTRINGS: Tuple[str, ...] = (
    "rosé",
    "rosado",
    "rosato",
    "rosé blend",
    "rose blend",
    "pink moscato",
)


def _listing_variety_suggests_rose_wine(wl: str) -> bool:
    if not wl:
        return False
    if any(s in wl for s in _ROSE_WINE_SUBSTRINGS):
        return True
    t = wl.strip()
    if t == "rose" or t.startswith("rose ") or " rose " in f" {t} ":
        if "montrose" in wl:
            return False
        return True
    if "blush" in wl:
        return True
    return False


def _listing_variety_suggests_white_wine(wl: str) -> bool:
    if not wl:
        return False
    if wl.startswith("white ") or " white " in f" {wl} ":
        return True
    return any(tok in wl for tok in _WHITE_WINE_VARIETY_SUBSTRINGS)


# WineMag ``variety`` strings allowed to map onto the Bordeaux ``Cabernet Sauvignon/Merlot`` study grid.
BORDEAUX_CAB_MERLOT_ALLOWED_WM_VARIETIES_LOWER: frozenset = frozenset(
    (
        "bordeaux-style red blend",
        "merlot-cabernet sauvignon",
        "cabernet sauvignon-merlot",
        "merlot-cabernet",
        "merlot-cabernet franc",
    )
)

# WineMag ``variety`` strings allowed to map onto the Burgundy ``Pinot Noir`` study grid.
BURGUNDY_PINOT_ALLOWED_WM_VARIETIES_LOWER: frozenset = frozenset(
    (
        "pinot noir",
        "pinot noir-gamay",
    )
)


def _vintage_int_from_title_string(t: str) -> Optional[int]:
    """
    Pick a plausible **wine vintage** from ``title``, not vineyard block numbers.

    WineMag titles often include both the real vintage (e.g. 2014) and a numeric
    block name (e.g. ``1906 Block``). Taking the **last** 4-digit match wrongly
    uses the block number; we prefer years in a modern magazine-era window, then
    older plausible vintages.
    """
    years = [int(m.group(1)) for m in _TITLE_YEAR_RE.finditer(t)]
    if not years:
        return None
    ys = [y for y in years if 1800 <= y <= 2035]
    if not ys:
        return None
    tier1 = [y for y in ys if 1985 <= y <= 2030]
    if tier1:
        return max(tier1)
    tier2 = [y for y in ys if 1950 <= y <= 1984]
    if tier2:
        return max(tier2)
    tier3 = [y for y in ys if 1900 <= y <= 1949]
    if tier3:
        return max(tier3)
    return max(ys)


def parse_vintage_from_title(titles: pd.Series) -> pd.Series:
    out: list[Optional[int]] = []
    for t in titles.astype(str):
        y = _vintage_int_from_title_string(t)
        out.append(y)
    return pd.Series(out, index=titles.index, dtype="Int64")


def assign_winemag_macro(df: pd.DataFrame) -> pd.Series:
    """Return macro region key or pd.NA. Order: specific country/region rules first."""
    c = df["country"].astype(str).str.strip().str.lower()
    p = df["province"].fillna("").astype(str).str.lower()
    r1 = df["region_1"].fillna("").astype(str).str.lower()
    comb = p + " " + r1

    macro = pd.Series(pd.NA, index=df.index, dtype="string")

    chile = c == "chile"
    chile_ok = p.str.contains(
        r"colchagua|maipo|maule|casablanca|rapel|leyda|cachapoal|curic[óo]|"
        r"central valley|aconcagua|limar[ií]?|san antonio|elqui|bio|peumo|lontu|"
        r"marchigue|lolol|itata|coelemu|loncomilla|san clemente|ñuble|nuble|"
        r"curicó|maipo valley|rapel valley",
        case=False,
        na=False,
    )
    macro = macro.mask(chile & chile_ok, "Central Valley")

    sa = c.str.contains("south africa", na=False)
    sa_ok = comb.str.contains(
        r"stellenbosch|western cape|coastal region|paarl|franschhoek|wellington|"
        r"robertson|swartland|overberg|elgin|walker bay|darling|klein karoo|cederberg|"
        r"somerset west|durbanville|hemel|helderberg|breede|bot river|tulbagh|constantia|"
        r"cape town|mitchell|worcester|little karoo|bonnievale|prince albert|calitzdorp",
        case=False,
        na=False,
    )
    macro = macro.mask(sa & sa_ok & macro.isna(), "Coastal Region")

    us = c == "us"
    ca_ok = (
        p.isin(["california", "central valley"])
        | p.str.contains(
            r"napa|sonoma|paso|temecula|lodi|santa cruz|santa barbara|monterey|"
            r"sierra foothills|mendocino|livermore|carneros",
            case=False,
            na=False,
        )
        | r1.str.contains(
            r"napa|sonoma|paso|central coast|carneros|alexander|russian river|"
            r"dry creek|lodi|mendocino|monterey|santa barbara|"
            r"lake county|santa ynez|edna valley|arroyo grande|santa maria|"
            r"sonoma coast|sonoma mountain|moon mountain|rockpile|chiles valley|"
            r"oakville|rutherford|st\. helena|calistoga|howell mountain|"
            r"diamond mountain|spring mountain|mt\. veeder|yountville|"
            r"stags leap|coombsville|wild horse valley|los carneros",
            case=False,
            na=False,
        )
    )
    not_pnw_only = ~p.isin(["oregon", "washington"])
    macro = macro.mask(us & ca_ok & not_pnw_only & macro.isna(), "California")

    fr = c == "france"
    macro = macro.mask(fr & comb.str.contains("bordeaux", case=False, na=False) & macro.isna(), "Bordeaux")
    burg = comb.str.contains(
        r"burgundy|bourgogne|chablis|nuit|vosne|gevrey|morey|pommard|volnay|meursault|"
        r"puligny|chassagne|aloxe|corton|savigny|beaune|mâcon|macon|gevrey|chambolle|"
        r"givry|mercurey|rully|montagny|givry|monthelie|auxey|pernand|saint-romain|"
        r"saint-aubin|saint romain|irancy|marsannay|fixin|brochon",
        case=False,
        na=False,
    ) & ~comb.str.contains("beaujolais", case=False, na=False)
    macro = macro.mask(fr & burg & macro.isna(), "Burgundy")

    sp = c == "spain"
    macro = macro.mask(sp & comb.str.contains("rioja", case=False, na=False) & macro.isna(), "Rioja")

    it = c == "italy"
    it_tusc = p.isin(["tuscany", "toscana"]) | comb.str.contains(
        r"chianti|brunello|montalcino|bolgheri|carmignano|vernaccia|maremma|"
        r"san gimignano|montepulciano|morellino|vino nobile|elba",
        case=False,
        na=False,
    )
    macro = macro.mask(it & it_tusc & macro.isna(), "Toscana")

    au = c == "australia"
    macro = macro.mask(au & p.str.contains("south australia", case=False, na=False) & macro.isna(), "South Australia")

    de = c == "germany"
    de_rpf = p.str.contains(
        r"mosel|pfalz|rheinhessen|rheingau|nahe|ahr|mittelrhein|hessische bergstr",
        case=False,
        na=False,
    )
    macro = macro.mask(de & de_rpf & macro.isna(), "Rheinland-Pfalz")

    return macro


def match_winemag_variety_to_regional(
    wm_variety: str,
    macro: str,
    regional_varieties: Set[str],
) -> Tuple[Optional[str], str]:
    """
    Map a WineMag ``variety`` string to a ``grape_variety`` label used in regional CSVs.

    Bordeaux + ``Cabernet Sauvignon/Merlot`` study: only ``BORDEAUX_CAB_MERLOT_ALLOWED_WM_VARIETIES_LOWER``.
    Burgundy + ``Pinot Noir`` study: only ``BURGUNDY_PINOT_ALLOWED_WM_VARIETIES_LOWER``.

    Returns (regional_grape_variety_or_None, reason_code).
    """
    raw = (wm_variety or "").strip()
    if not raw or raw.lower() == "nan":
        return None, "empty"
    wl = raw.lower()
    if not regional_varieties:
        return None, "no_regional_varieties"

    lower_map = {v.lower(): v for v in regional_varieties}
    if raw in regional_varieties:
        return raw, "exact"
    if wl in lower_map:
        return lower_map[wl], "exact_ci"

    if _listing_variety_suggests_white_wine(wl):
        return None, "white_wine_excluded"

    if _listing_variety_suggests_rose_wine(wl):
        return None, "rose_wine_excluded"

    if macro == "South Australia" and wl == "syrah" and "Shiraz" in regional_varieties:
        return "Shiraz", "synonym_syrah_shiraz"

    if macro == "Rioja" and "Tempranillo" in regional_varieties:
        if "tempranillo" in wl:
            return "Tempranillo", "rioja_tempranillo_family"

    if macro == "Toscana" and "Sangiovese" in regional_varieties:
        if any(
            k in wl
            for k in (
                "sangiovese",
                "chianti",
                "brunello",
                "vino nobile",
                "morellino",
                "carmignano",
            )
        ):
            return "Sangiovese", "toscana_sangiovese_family"

    # One study grape per regional CSV when the climate grid lists a single ``grape_variety``.
    # Bordeaux ``Cabernet Sauvignon/Merlot``: only explicit WineMag blend listings in the allowlist.
    if len(regional_varieties) == 1:
        only = next(iter(regional_varieties))
        if macro == "Bordeaux" and only == "Cabernet Sauvignon/Merlot":
            if wl.strip() not in BORDEAUX_CAB_MERLOT_ALLOWED_WM_VARIETIES_LOWER:
                return None, "bordeaux_cab_merlot_allowlist_excluded"
            return only, "bordeaux_cab_merlot_allowlist"
        if macro == "Burgundy" and only == "Pinot Noir":
            if wl.strip() not in BURGUNDY_PINOT_ALLOWED_WM_VARIETIES_LOWER:
                return None, "burgundy_pinot_allowlist_excluded"
            return only, "burgundy_pinot_allowlist"
        return only, "single_regional_study_variety"

    for v in regional_varieties:
        if "/" in v or " and " in v.lower():
            sep = "/" if "/" in v else " and "
            parts = [t.strip().lower() for t in v.replace(" and ", "/").split("/")]
            if wl in parts:
                return v, "blend_token_exact"

    return None, "no_match"
