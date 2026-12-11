"""Repository path helpers (single source for project root)."""
from __future__ import annotations

from pathlib import Path

_ROOT: Path | None = None


def project_root() -> Path:
    """Repo root (directory containing ``config.py``)."""
    global _ROOT
    if _ROOT is None:
        here = Path(__file__).resolve().parent
        candidate = here.parent
        if (candidate / "config.py").is_file():
            _ROOT = candidate
        else:
            _ROOT = here.parent
    return _ROOT
