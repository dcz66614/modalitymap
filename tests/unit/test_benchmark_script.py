"""R1 P3-06: benchmark JSON records git_head (workload/gate unchanged)."""

from __future__ import annotations

import importlib.util
import re
import subprocess
import sys
from pathlib import Path
from types import ModuleType

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "benchmark_pairing", REPO_ROOT / "scripts" / "benchmark_pairing.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["benchmark_pairing"] = module
    spec.loader.exec_module(module)
    return module


def test_benchmark_records_git_head() -> None:
    benchmark = _load()
    result = benchmark.run_benchmark(cells=12, modalities=2, repeat=1, seed=1)
    git_head = result["environment"]["git_head"]
    head = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
        capture_output=True, text=True, check=False,
    ).stdout.strip()
    if head:
        assert git_head == head
        assert re.fullmatch(r"[0-9a-f]{40}", git_head)
    else:
        assert git_head is None
