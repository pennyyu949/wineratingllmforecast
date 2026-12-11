"""File + console logging for WineClimate CLI and agents."""
from __future__ import annotations

import logging
import os
import re
import sys
from datetime import datetime
from pathlib import Path

from wineclimate.paths import project_root

_CONFIGURED = False
_LOG_PATH: Path | None = None


def _slug(text: str, *, max_len: int = 80) -> str:
    s = re.sub(r"[^\w.\-]+", "_", str(text).strip())
    return (s[:max_len] if s else "run").strip("_")


def default_log_dir() -> Path:
    return project_root() / "outputs" / "logs"


def predict_log_stem(country: str, province: str, variety: str) -> str:
    return _slug(f"predict_{country}_{province}_{variety}")


def configure_logging(
    *,
    run_name: str = "wineclimate",
    log_dir: Path | str | None = None,
    log_file: Path | str | None = None,
    level: str | None = None,
    console: bool = True,
) -> Path:
    """
    Configure root logging once per process.

    Env:
        LOG_LEVEL — DEBUG, INFO, WARNING (default INFO)
        LOG_FILE — explicit log file path (overrides auto naming)
        LOG_DIR — directory for auto-named logs (default outputs/logs)
        LOG_CONSOLE — set to 0/false to disable console handler
    """
    global _CONFIGURED, _LOG_PATH
    if _CONFIGURED and _LOG_PATH is not None:
        return _LOG_PATH

    env_file = os.environ.get("LOG_FILE", "").strip()
    if log_file is None and env_file:
        log_file = Path(env_file)

    if log_file is None:
        base = Path(log_dir) if log_dir else default_log_dir()
        if not base.is_absolute():
            base = project_root() / base
        base.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_file = base / f"{_slug(run_name)}_{ts}.log"
    else:
        log_file = Path(log_file)
        if not log_file.is_absolute():
            log_file = project_root() / log_file
        log_file.parent.mkdir(parents=True, exist_ok=True)

    lvl_name = (level or os.environ.get("LOG_LEVEL", "INFO")).upper()
    level_no = getattr(logging, lvl_name, logging.INFO)

    if console and os.environ.get("LOG_CONSOLE", "1").strip().lower() in ("0", "false", "no"):
        console = False

    fmt = logging.Formatter(
        "%(asctime)s %(levelname)s [%(name)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    handlers: list[logging.Handler] = [logging.FileHandler(log_file, encoding="utf-8")]
    if console:
        handlers.append(logging.StreamHandler(sys.stdout))

    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(level_no)
    for h in handlers:
        h.setFormatter(fmt)
        root.addHandler(h)

    _CONFIGURED = True
    _LOG_PATH = log_file.resolve()
    logging.getLogger("wineclimate").info("Log file: %s", _LOG_PATH)
    return _LOG_PATH


def current_log_path() -> Path | None:
    return _LOG_PATH
