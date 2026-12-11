"""
Cluster near-duplicate WineMag text labels (region_1, variety) for dashboards / ETL.

Uses ``rapidfuzz`` when installed; otherwise a lightweight token-overlap score.

``region_1`` clustering also collapses administrative duplicates within the same
``(country, province)``, e.g. **Monterey** vs **Monterey County** (same ``_admin_geo_core``),
before fuzzy token-set merges. Hyphenated multi-region strings are excluded from that rule.
"""
from __future__ import annotations

import re
from collections import Counter
from typing import Callable, Iterable

import pandas as pd

try:
    from rapidfuzz import fuzz

    def _token_set_ratio(a: str, b: str) -> float:
        return float(fuzz.token_set_ratio(a, b))

except ImportError:

    def _token_sort_key(s: str) -> list[str]:
        return sorted(re.findall(r"[A-Za-z]+", s.lower()))

    def _token_set_ratio(a: str, b: str) -> float:
        ta, tb = _token_sort_key(a), _token_sort_key(b)
        if not ta or not tb:
            return 0.0
        ca, cb = Counter(ta), Counter(tb)
        inter = sum((ca & cb).values())
        union = sum((ca | cb).values())
        return 100.0 * inter / union if union else 0.0


# First token of region_1: allow "low-threshold" merges only when not in this set
# (e.g. Central Coast vs Central Valley scores ~70 and would otherwise merge at low=62).
_AMBIGUOUS_REGION_LEADERS = frozenset(
    {
        "central",
        "north",
        "south",
        "east",
        "west",
        "san",
        "santa",
        "los",
        "new",
        "el",
        "la",
        "st",
        "st.",
        "upper",
        "lower",
        "inner",
        "outer",
        "mid",
        "middle",
    }
)


def _first_token(s: str) -> str | None:
    s = str(s).strip()
    if not s or s.lower() == "nan":
        return None
    if "-" in s:
        return None
    parts = re.split(r"\s+", s)
    if not parts:
        return None
    return re.sub(r"[^A-Za-z]", "", parts[0]).lower() or None


_STYLE_COLOR_BLEND_RE = re.compile(
    r"-style\s+(?:red|white|ros[eé])\s+blend\b",
    re.I,
)
_GENERIC_COLOR_BLEND_RE = re.compile(
    r"^(?:red|white|ros[eé])\s+blend$",
    re.I,
)


def _wine_style_blend_vs_generic_conflict(a: str, b: str) -> bool:
    """Do not collapse e.g. ``Rhône-style Red Blend`` into bare ``Red Blend`` (token-set score ≈ 100)."""
    a, b = a.strip(), b.strip()
    if not a or not b:
        return False
    if _STYLE_COLOR_BLEND_RE.search(a) and _GENERIC_COLOR_BLEND_RE.match(b):
        return True
    if _STYLE_COLOR_BLEND_RE.search(b) and _GENERIC_COLOR_BLEND_RE.match(a):
        return True
    return False


_GRAPE_BLEND_RE = re.compile(r"^(.+)\s+blend$", re.I)


def _wine_grape_blend_vs_base_conflict(a: str, b: str) -> bool:
    """Do not collapse e.g. ``Tempranillo Blend`` into ``Tempranillo`` (token-set score ≈ 100)."""
    a, b = a.strip(), b.strip()
    if not a or not b:
        return False
    for blend_label, base_label in ((a, b), (b, a)):
        m = _GRAPE_BLEND_RE.match(blend_label)
        if m and m.group(1).strip().lower() == base_label.lower():
            return True
    return False


def _wine_style_color_conflict(a: str, b: str) -> bool:
    """Block merges like Bordeaux-style Red vs White Blend."""

    def _has_word(s: str, w: str) -> bool:
        return re.search(rf"\b{re.escape(w)}\b", s.lower()) is not None

    la, lb = a.lower(), b.lower()
    red_a = _has_word(la, "red") or " rouge" in la
    white_a = _has_word(la, "white") or " blanc" in la
    red_b = _has_word(lb, "red") or " rouge" in lb
    white_b = _has_word(lb, "white") or " blanc" in lb
    if (red_a and white_b) or (white_a and red_b):
        return True
    rose_a = _has_word(la, "rosé") or _has_word(la, "rose")
    rose_b = _has_word(lb, "rosé") or _has_word(lb, "rose")
    if (red_a and rose_b) or (rose_a and red_b) or (white_a and rose_b) or (rose_a and white_b):
        return True
    return False


class _UF:
    __slots__ = ("p", "rank")

    def __init__(self, n: int) -> None:
        self.p = list(range(n))
        self.rank = [0] * n

    def find(self, i: int) -> int:
        while self.p[i] != i:
            self.p[i] = self.p[self.p[i]]
            i = self.p[i]
        return i

    def union(self, i: int, j: int) -> None:
        ri, rj = self.find(i), self.find(j)
        if ri == rj:
            return
        if self.rank[ri] < self.rank[rj]:
            self.p[ri] = rj
        elif self.rank[ri] > self.rank[rj]:
            self.p[rj] = ri
        else:
            self.p[rj] = ri
            self.rank[ri] += 1


_ADMIN_GEO_SUFFIXES = (
    " county",
    " parish",
    " municipio",
)


def _admin_geo_core(name: str) -> str | None:
    """
    Normalise ``region_1`` for administrative suffix collapsing (e.g. Monterey vs Monterey County).

    Returns ``None`` when the label should not participate (multi-region hyphenated strings).
    """
    t = str(name).strip().lower()
    if not t or t == "nan":
        return None
    if "-" in t:
        return None
    changed = True
    while changed:
        changed = False
        for suf in _ADMIN_GEO_SUFFIXES:
            if t.endswith(suf):
                t = t[: -len(suf)].strip()
                changed = True
                break
    if len(t) < 2:
        return None
    return t


def _pair_merge_region1_admin(a: str, b: str) -> bool:
    """Merge ``X`` with ``X County`` / ``X Parish`` / … within the same province."""
    if a == b:
        return False
    if "-" in a or "-" in b:
        return False
    ca, cb = _admin_geo_core(a), _admin_geo_core(b)
    if ca is None or cb is None:
        return False
    return ca == cb


def _pair_merge_region1(a: str, b: str, *, low: float, high: float) -> bool:
    if a == b:
        return True
    if "-" in a or "-" in b:
        return False
    if _pair_merge_region1_admin(a, b):
        return True
    s = _token_set_ratio(a, b)
    if s >= high:
        return True
    if s < low:
        return False
    fa, fb = _first_token(a), _first_token(b)
    if not fa or not fb or fa != fb:
        return False
    if fa in _AMBIGUOUS_REGION_LEADERS:
        return False
    return True


def _pair_merge_variety(a: str, b: str, *, threshold: float) -> bool:
    if a == b:
        return True
    if (
        _wine_style_color_conflict(a, b)
        or _wine_style_blend_vs_generic_conflict(a, b)
        or _wine_grape_blend_vs_base_conflict(a, b)
    ):
        return False
    return _token_set_ratio(a, b) >= threshold


def _uf_cluster(
    labels: list[str],
    counts: dict[str, int],
    *,
    pair_merge: Callable[[str, str], bool],
) -> dict[str, str]:
    n = len(labels)
    if n == 0:
        return {}
    if n == 1:
        return {labels[0]: labels[0]}
    uf = _UF(n)
    for i in range(n):
        for j in range(i + 1, n):
            if pair_merge(labels[i], labels[j]):
                uf.union(i, j)
    roots: dict[int, list[str]] = {}
    for i, lab in enumerate(labels):
        r = uf.find(i)
        roots.setdefault(r, []).append(lab)
    mapping: dict[str, str] = {}
    for members in roots.values():
        canon = max(members, key=lambda m: (counts.get(m, 0), len(m), m))
        for m in members:
            mapping[m] = canon
    return mapping


def build_region1_canonical_map(
    df: pd.DataFrame,
    *,
    low: float = 62.0,
    high: float = 85.0,
) -> dict[tuple[str, str, str], str]:
    """
    Map raw ``(country, province, region_1)`` to a canonical ``region_1`` label within that
    country/province slice.

    Hyphenated multi-region strings (``Sonoma County-Napa County``) are never merged.
    """
    need = {"country", "province", "region_1"}
    if not need.issubset(df.columns):
        return {}
    w = df[list(need)].copy()
    w["country"] = w["country"].fillna("").astype(str).str.strip()
    w["province"] = w["province"].fillna("").astype(str).str.strip()
    w["region_1"] = w["region_1"].fillna("").astype(str).str.strip()
    w = w[w["region_1"].ne("") & w["region_1"].str.lower().ne("nan")]
    if w.empty:
        return {}
    counts = w["region_1"].value_counts().to_dict()
    out: dict[tuple[str, str, str], str] = {}

    for (c, p), grp in w.groupby(["country", "province"], sort=False):
        uniq = sorted(set(grp["region_1"].tolist()), key=lambda s: (-counts.get(s, 0), s))
        if len(uniq) == 1:
            u = uniq[0]
            out[(c, p, u)] = u
            continue

        def pm(a: str, b: str) -> bool:
            return _pair_merge_region1(a, b, low=low, high=high)

        local = _uf_cluster(uniq, counts, pair_merge=pm)
        for raw, canon in local.items():
            out[(c, p, raw)] = canon
    return out


def build_variety_canonical_map(df: pd.DataFrame, *, threshold: float) -> dict[str, str]:
    """Global fuzzy merge on ``variety`` (after strip). Disabled when ``threshold <= 0``."""
    if threshold <= 0 or "variety" not in df.columns:
        return {}
    v = df["variety"].fillna("").astype(str).str.strip()
    v = v[v.ne("") & v.str.lower().ne("nan")]
    if v.empty:
        return {}
    uniq = sorted(set(v.tolist()), key=lambda s: s)
    counts = v.value_counts().to_dict()

    def pm(a: str, b: str) -> bool:
        return _pair_merge_variety(a, b, threshold=threshold)

    return _uf_cluster(uniq, counts, pair_merge=pm)


def apply_canonical_maps(
    df: pd.DataFrame,
    *,
    region1_map: dict[tuple[str, str, str], str] | None,
    variety_map: dict[str, str] | None,
) -> pd.DataFrame:
    out = df.copy()
    if region1_map:
        cc = out["country"].fillna("").astype(str).str.strip()
        pp = out["province"].fillna("").astype(str).str.strip()
        rr = out["region_1"].fillna("").astype(str).str.strip()
        triples = list(zip(cc, pp, rr))
        out["region_1"] = [region1_map.get(t, t[2]) for t in triples]

    if variety_map:
        vv = out["variety"].fillna("").astype(str).str.strip()
        out["variety"] = vv.map(lambda x: variety_map.get(x, x) if x else x)
    return out


def cluster_stats(raw: Iterable[str], canon: Iterable[str]) -> tuple[int, int]:
    raw_l, canon_l = list(raw), list(canon)
    if not raw_l:
        return 0, 0
    merged = sum(1 for a, b in zip(raw_l, canon_l) if a != b)
    groups = len({c for c in canon_l})
    return merged, groups
