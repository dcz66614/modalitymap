#!/usr/bin/env python3
"""Formal Q04 performance gate for the ModalityMap core (P060, T010).

Builds in-memory synthetic tables with exactly ``--cells`` union
identities across ``--modalities`` modalities (at most
``cells * modalities`` raw rows; shared ``sample_id``/``batch_id``/
``donor_id`` metadata and a ``batch_id`` stratum are included so the
metadata auditor and coverage computation are exercised), then times
only the core pipeline -- identity -> pairing -> metadata -> coverage
-- over ``--repeat`` repetitions. Table generation and all I/O are
excluded from the timings; one untimed verification/warm-up run first
proves the union size and row accounting of the generated tables.

The result (median / P95 / max, parameters, table shape and the
environment: CPU count, RAM, OS, Python, ``uv.lock`` SHA-256 and
git HEAD, null outside a git checkout) is
printed as JSON and, with ``--out``, also written to that path. The
exit code is 0 when P95 <= 3.0 s (project book Q04: 10,000 union
identities, 3 modalities, 20 repeats) and 1 otherwise; the numbers
are printed either way.

Usage:
    uv run python scripts/benchmark_pairing.py \
        --cells 10000 --modalities 3 --repeat 20 --seed 20261129 \
        --out evidence/benchmark_10k.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd  # type: ignore[import-untyped]

from modalitymap import __version__
from modalitymap.config import MAIN_SEED
from modalitymap.core.coverage import compute_batch_coverage
from modalitymap.core.identity import build_identity_keys
from modalitymap.core.metadata import audit_metadata
from modalitymap.core.pairing import analyze_pairing
from modalitymap.core.types import (
    OBS_NAMES_FIELD,
    Expectation,
    IdentityConfig,
    IdentitySource,
    ModalityInput,
    Normalization,
    PairingResult,
    RunConfig,
)

BENCHMARK_SCHEMA = "modalitymap.benchmark/v1"
P95_BUDGET_S = 3.0
_MODALITY_NAMES = ("rna", "atac", "protein")
_SHARED_FIELDS = ("sample_id", "batch_id", "donor_id")


def build_inputs(cells: int, modalities: int, seed: int) -> list[ModalityInput]:
    """Synthetic tables whose valid-identity union is exactly ``cells``.

    Membership mix (seeded, deterministic): ~60% complete, ~25%
    partial (one modality omitted, 3-modality case), the rest
    modality-only. Every identity is planted in at least one modality
    and no identity is duplicated or missing, so the union is exactly
    ``cells`` and raw rows stay within ``cells * modalities``.
    """
    names = _MODALITY_NAMES[:modalities]
    rng = random.Random(seed)
    obs_names: dict[str, list[object]] = {name: [] for name in names}
    columns: dict[str, dict[str, list[object]]] = {
        name: {field: [] for field in _SHARED_FIELDS} for name in names
    }
    for i in range(cells):
        roll = rng.random()
        if roll < 0.60:
            pattern = names
        elif roll < 0.85 and modalities > 2:
            omitted = rng.choice(names)
            pattern = tuple(name for name in names if name != omitted)
        else:
            pattern = (rng.choice(names),)
        for name in pattern:
            obs_names[name].append(f"C{i:06d}")
            columns[name]["sample_id"].append(f"s{i % 4}")
            columns[name]["batch_id"].append(f"b{i % 8}")
            columns[name]["donor_id"].append(f"d{i % 16}")
    return [
        ModalityInput(
            name=name,
            source_path=f"synthetic://benchmark/{name}",
            obs_names=obs_names[name],
            obs=pd.DataFrame(columns[name]),
            n_vars=0,
        )
        for name in names
    ]


def benchmark_config(names: tuple[str, ...]) -> RunConfig:
    return RunConfig(
        modalities=names,
        identity=IdentityConfig(
            source=IdentitySource.OBS_NAMES,
            fields_by_modality={name: [OBS_NAMES_FIELD] for name in names},
            normalization=Normalization.EXACT,
            expectation=Expectation.MOSAIC,
        ),
        shared_field_map={
            field: {name: field for name in names} for field in _SHARED_FIELDS
        },
        strata_field_map={"batch_id": {name: "batch_id" for name in names}},
        include_row_ids=False,
        run_id="MM-BENCHMARK",
    )


def run_core(inputs: list[ModalityInput], config: RunConfig) -> PairingResult:
    """One identity+pairing+metadata+coverage core run (the timed unit)."""
    index = build_identity_keys(inputs, config.identity)
    pairing = analyze_pairing(index)
    audit_metadata(inputs, index, config.shared_field_map)
    compute_batch_coverage(inputs, index, pairing, config.strata_field_map)
    return pairing


def _total_ram_bytes() -> int | None:
    try:
        return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (AttributeError, OSError, ValueError):
        return None


def _uv_lock_sha256() -> str | None:
    lock = Path(__file__).resolve().parents[1] / "uv.lock"
    if not lock.is_file():
        return None
    return hashlib.sha256(lock.read_bytes()).hexdigest()


def _git_head() -> str | None:
    """HEAD commit of the checkout this script lives in, else None."""
    root = Path(__file__).resolve().parents[1]
    try:
        out = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True, text=True, check=True, timeout=60,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    return out or None


def environment() -> dict[str, Any]:
    return {
        "cpu_count": os.cpu_count(),
        "ram_total_bytes": _total_ram_bytes(),
        "os": platform.platform(),
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "python_version": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "modalitymap_version": __version__,
        "pandas_version": pd.__version__,
        "uv_lock_sha256": _uv_lock_sha256(),
        "git_head": _git_head(),
    }


def p95_nearest_rank(durations: list[float]) -> float:
    """Nearest-rank P95: the ceil(0.95 * n)-th smallest duration."""
    ordered = sorted(durations)
    return ordered[max(0, math.ceil(0.95 * len(ordered)) - 1)]


def run_benchmark(
    *, cells: int, modalities: int, repeat: int, seed: int
) -> dict[str, Any]:
    inputs = build_inputs(cells, modalities, seed)
    names = tuple(modality_input.name for modality_input in inputs)
    config = benchmark_config(names)

    # Untimed verification/warm-up: the tables must really carry
    # exactly `cells` union identities with conserved row accounting,
    # otherwise the timings would not measure the Q04 workload.
    verification = run_core(inputs, config)
    if verification.union_count != cells:
        raise RuntimeError(
            f"benchmark tables have union {verification.union_count}, "
            f"expected exactly {cells}"
        )
    if verification.row_accounting.unaccounted_rows != 0:
        raise RuntimeError("benchmark tables violate row accounting")

    durations: list[float] = []
    for _ in range(repeat):
        start = time.perf_counter()
        run_core(inputs, config)
        durations.append(time.perf_counter() - start)

    p95 = p95_nearest_rank(durations)
    return {
        "schema": BENCHMARK_SCHEMA,
        "project": "P060",
        "gate": "Q04",
        "parameters": {
            "cells_union_identities": cells,
            "modalities": modalities,
            "repeat": repeat,
            "seed": seed,
            "warmup_runs": 1,
            "timed_scope": "identity+pairing+metadata+coverage core only; "
            "table generation and I/O excluded",
        },
        "table_shape": {
            "union_identities": verification.union_count,
            "all_modalities_intersection": verification.intersection_count,
            "raw_observations": sum(verification.raw_counts.values()),
            "modality_raw_counts": dict(verification.raw_counts),
            "modality_valid_counts": dict(verification.modality_counts),
            "row_accounting": {
                "input_rows": verification.row_accounting.input_rows,
                "classified_rows": verification.row_accounting.classified_rows,
                "unaccounted_rows": verification.row_accounting.unaccounted_rows,
            },
        },
        "timing_s": {
            "durations": durations,
            "min": min(durations),
            "median": statistics.median(durations),
            "mean": statistics.fmean(durations),
            "p95": p95,
            "p95_method": "nearest-rank: ceil(0.95 * repeat)-th smallest",
            "max": max(durations),
        },
        "budget": {
            "p95_limit_s": P95_BUDGET_S,
            "p95_s": p95,
            "pass": p95 <= P95_BUDGET_S,
        },
        "environment": environment(),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Time the ModalityMap core pipeline on synthetic tables "
            "(formal Q04 gate: P95 <= 3.0 s at 10,000 union "
            "identities / 3 modalities / 20 repeats)."
        )
    )
    parser.add_argument(
        "--cells",
        type=int,
        default=10000,
        help="union identities to generate (default: 10000)",
    )
    parser.add_argument(
        "--modalities",
        type=int,
        default=3,
        help="number of modalities, 2-3 (default: 3)",
    )
    parser.add_argument(
        "--repeat",
        type=int,
        default=20,
        help="timed repetitions of the core pipeline (default: 20)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=MAIN_SEED,
        help=f"seed for the synthetic tables (default: {MAIN_SEED})",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="also write the JSON result to this path",
    )
    args = parser.parse_args(argv)
    if args.cells < 1:
        parser.error("--cells must be positive")
    if args.modalities not in (2, 3):
        parser.error("--modalities must be 2 or 3")
    if args.repeat < 1:
        parser.error("--repeat must be positive")

    result = run_benchmark(
        cells=args.cells,
        modalities=args.modalities,
        repeat=args.repeat,
        seed=args.seed,
    )
    text = json.dumps(result, sort_keys=True, indent=2, ensure_ascii=False) + "\n"
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    sys.stdout.write(text)
    return 0 if result["budget"]["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
