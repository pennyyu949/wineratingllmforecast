"""Load ``.env`` once per process (OpenAI keys, WineMag path overrides)."""
from __future__ import annotations

import os
from pathlib import Path

from wineclimate.paths import project_root

_LOADED = False


def load_dotenv_if_present(env_path: Path | None = None) -> None:
    global _LOADED
    if _LOADED:
        return
    path = (env_path or project_root() / ".env").resolve()
    if not path.is_file():
        _LOADED = True
        return
    try:
        from dotenv import load_dotenv

        load_dotenv(path)
    except ImportError:
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, val = line.partition("=")
            key, val = key.strip(), val.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = val
    _LOADED = True
