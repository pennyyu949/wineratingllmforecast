"""Experiment manifest for reproducibility (P0)."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from config import RAG_INDEX_DIR, SSP_SCENARIO_IDS, resolve_llm_model_key
from wineclimate.data.world.paths import SSP_IDS, future_climate_path, historical_climate_path
from wineclimate.paths import project_root
from wineclimate.winemag.dashboard_artifacts import default_artifacts_dir, index_artifacts, scan_artifact_files


def _git_info() -> dict[str, Any]:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            cwd=project_root(),
        ).stdout.strip()
        dirty = (
            subprocess.run(
                ["git", "status", "--porcelain"],
                capture_output=True,
                text=True,
                check=True,
                cwd=project_root(),
            ).stdout.strip()
            != ""
        )
        branch = subprocess.run(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            cwd=project_root(),
        ).stdout.strip()
        return {"commit": commit, "branch": branch, "dirty": dirty}
    except (subprocess.CalledProcessError, FileNotFoundError):
        return {"commit": None, "branch": None, "dirty": None}


def _file_fingerprint(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    st = path.stat()
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return {
        "path": str(path.relative_to(project_root()) if str(path).startswith(str(project_root())) else path),
        "size_bytes": st.st_size,
        "mtime_iso": datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).isoformat(),
        "sha256": h.hexdigest(),
    }


def _rag_index_fingerprint(index_dir: Path) -> dict[str, Any]:
    if not index_dir.is_dir():
        return {"present": False, "path": str(index_dir)}
    files = sorted(index_dir.rglob("*"))
    file_paths = [p for p in files if p.is_file()]
    meta = {"present": True, "path": str(index_dir), "n_files": len(file_paths), "files": []}
    for p in file_paths[:50]:
        meta["files"].append(
            {
                "name": p.name,
                "size_bytes": p.stat().st_size,
                "mtime_iso": datetime.fromtimestamp(p.stat().st_mtime, tz=timezone.utc).isoformat(),
            }
        )
    # Combined hash of file names + sizes (fast; full hash expensive for large index)
    blob = "|".join(f"{p.name}:{p.stat().st_size}" for p in file_paths).encode()
    meta["fingerprint_sha256"] = hashlib.sha256(blob).hexdigest() if file_paths else None
    return meta


def build_experiment_manifest(
    *,
    artifacts_dir: Path | None = None,
    batch_log: Path | None = None,
) -> dict[str, Any]:
    root = project_root()
    art_dir = artifacts_dir or default_artifacts_dir()
    idx = index_artifacts(art_dir)
    data_files = []
    for ssp in SSP_IDS:
        for path in (historical_climate_path(ssp), future_climate_path(ssp)):
            fp = _file_fingerprint(path)
            if fp:
                data_files.append(fp)

    audit_path = root / "outputs" / "data_quality_audit.json"
    logs_dir = root / "outputs" / "logs"
    latest_batch_log = None
    if logs_dir.is_dir():
        batch_logs = sorted(logs_dir.glob("batch*.log"), key=lambda p: p.stat().st_mtime, reverse=True)
        if batch_logs:
            latest_batch_log = str(batch_logs[0])

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "git": _git_info(),
        "llm": {
            "model_key": resolve_llm_model_key(None),
            "openai_base_url": os.environ.get("OPENAI_BASE_URL"),
            "rag_embed_kind": os.environ.get("RAG_EMBED_KIND", "tfidf"),
        },
        "ssps": list(SSP_SCENARIO_IDS),
        "rag_index": _rag_index_fingerprint(Path(RAG_INDEX_DIR)),
        "data_files": data_files,
        "data_quality_audit": _file_fingerprint(audit_path),
        "artifacts": {
            "directory": str(art_dir),
            "n_catalog_slices": len(idx),
            "n_artifacts": int(idx["has_artifact"].sum()),
            "artifact_files": [p.name for p in scan_artifact_files(art_dir)],
        },
        "batch_log": str(batch_log) if batch_log else latest_batch_log,
        "env_flags": {
            "EXPERIMENT_REQUIRE_RECOMMENDED": os.environ.get("EXPERIMENT_REQUIRE_RECOMMENDED"),
            "REQUIRE_RETRIEVAL_EVIDENCE": os.environ.get("REQUIRE_RETRIEVAL_EVIDENCE"),
        },
    }
