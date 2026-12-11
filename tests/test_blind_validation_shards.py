"""Shard partitions stay disjoint, and finished slices are not rerun."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

_SPEC = importlib.util.spec_from_file_location(
    "run_blind_validation",
    Path(__file__).resolve().parents[1] / "scripts" / "run_blind_validation.py",
)
assert _SPEC and _SPEC.loader
blind = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(blind)


def test_shards_cover_every_row_once():
    n_rows = 49
    covered: list[int] = []
    for index in range(3):
        covered.extend(blind.shard_row_positions(n_rows, 3, index))
    assert sorted(covered) == list(range(n_rows))
    assert len(covered) == len(set(covered))


def test_worker_commands_share_out_dir_and_keep_ablation():
    argv = [
        "run_blind_validation.py",
        "--rag-ablation",
        "no_retrieval",
        "--skip-report",
        "--workers",
        "3",
        "--out-dir",
        "old-dir",
    ]
    out = Path("/tmp/ablation_no_retrieval_example")
    script = Path("/tmp/run_blind_validation.py")
    commands = [
        blind.worker_command(argv, workers=3, shard_index=i, out_dir=out, script=script)
        for i in range(3)
    ]
    indexes = []
    for cmd in commands:
        assert "--workers" not in cmd
        assert cmd[cmd.index("--rag-ablation") + 1] == "no_retrieval"
        assert cmd[cmd.index("--out-dir") + 1] == str(out)
        assert "--skip-report" in cmd
        indexes.append(int(cmd[cmd.index("--shard-index") + 1]))
        assert cmd[cmd.index("--shard-count") + 1] == "3"
    assert indexes == [0, 1, 2]


def test_partial_artifact_is_not_complete(tmp_path: Path):
    path = tmp_path / "slice.json"
    path.write_text(
        json.dumps(
            {
                "structurer": {"yearly_series": [{"year": 2015}]},
                "meteorologist_runs": [{"ssp": "ssp126"}],
            }
        ),
        encoding="utf-8",
    )
    ssps = ["ssp126", "ssp245", "ssp585"]
    assert blind._artifact_complete(path, ssps=ssps, n_runs=1) is False
    path.write_text(
        json.dumps(
            {
                "structurer": {"yearly_series": [{"year": 2015}]},
                "meteorologist_runs": [{"ssp": ssp} for ssp in ssps],
            }
        ),
        encoding="utf-8",
    )
    assert blind._artifact_complete(path, ssps=ssps, n_runs=1) is True
