"""Province-level region keys and display labels for WineMag."""
from __future__ import annotations

import pandas as pd

from wineclimate.winemag.constants import YEAR_FROM_TITLE_RE

GEO_TAIL_SINGLE_WORDS = frozenset(
    {
        "southern",
        "northern",
        "central",
        "eastern",
        "western",
        "inner",
        "upper",
        "lower",
        "southeastern",
        "southwestern",
        "northeastern",
        "northwestern",
    }
)


def norm_geo(x) -> str:
    if x is None or (isinstance(x, float) and pd.isna(x)):
        return ""
    s = str(x).strip()
    if not s or s.lower() == "nan":
        return ""
    return s


def region_label_row(country, province, region_1) -> str:
    c = norm_geo(country)
    p = norm_geo(province)
    r = norm_geo(region_1)
    parts: list[str] = []
    if c:
        parts.append(c)
    if p and r:
        pl, rl = p.lower(), r.lower()
        if rl == pl:
            parts.append(p)
        elif rl.startswith(pl + " "):
            parts.append(r)
        else:
            suff = " " + pl
            if rl.endswith(suff):
                tail = r[: -len(suff)].strip()
                if tail and tail.lower() not in GEO_TAIL_SINGLE_WORDS:
                    parts.append(p)
                    if tail:
                        parts.append(tail)
                else:
                    parts.append(p)
                    parts.append(r)
            else:
                parts.append(p)
                if rl != pl:
                    parts.append(r)
    elif p:
        parts.append(p)
    elif r:
        parts.append(r)
    if not parts:
        return "(unknown)"
    out: list[str] = []
    for s in parts:
        if not out or out[-1].lower() != s.lower():
            out.append(s)
    return " — ".join(out)


def province_level_region_key(country, province, region_1) -> str:
    if norm_geo(province):
        return region_label_row(country, province, None)
    return region_label_row(country, None, region_1)


def province_level_region_display(province, region_1) -> str:
    if norm_geo(province):
        return region_label_row(None, province, None)
    return region_label_row(None, None, region_1)


def year_from_title(title) -> int | None:
    if title is None or (isinstance(title, float) and pd.isna(title)):
        return None
    m = YEAR_FROM_TITLE_RE.search(str(title))
    return int(m.group(1)) if m else None
