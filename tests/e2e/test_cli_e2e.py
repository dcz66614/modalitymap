"""Subprocess end-to-end CLI gate (P060, T010; Q05/Q06/Q10).

Everything here runs the real entry point (``python -m modalitymap``)
or the T010 scripts in a subprocess, against synthetic fixtures
written in-test under ``tmp_path`` -- no binary fixtures are committed
and no network is used. Expected counts come from the preset truth
manifests, never from re-running the production pipeline in-process.

Covered:

* ``demo`` for every preset MM-A..MM-H: exit 0, report counts /
  pairwise / patterns equal preset truth, ``validate-report`` exit 0;
* ``inspect`` on an in-test-written ``.h5mu`` (MM-B) and on
  3 x ``.h5ad`` fixtures (MM-B and MM-F): exit 0, counts (and MM-F
  metadata conflicts) match truth, and every input file's SHA-256 is
  unchanged after inspect (Q06, backed read-only);
* ``scripts/benchmark_pairing.py`` small run: exit 0, JSON on stdout
  identical to the ``--out`` file, exact union, environment recorded;
* ``scripts/generate_scenarios.py``: same seed -> byte-identical
  manifest across two subprocess runs, family counts sum to --count.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import warnings
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from modalitymap.core.types import Expectation
from modalitymap.report import validate_report
from modalitymap.synthetic.generator import RawModalityTable, Scenario
from modalitymap.synthetic.presets import get_preset

REPO_ROOT = Path(__file__).resolve().parents[2]
PRESETS = ["MM-A", "MM-B", "MM-C", "MM-D", "MM-E", "MM-F", "MM-G", "MM-H"]
_TIMEOUT_S = 300


def _run(args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, *args],
        capture_output=True,
        text=True,
        timeout=_TIMEOUT_S,
        check=False,
    )


def _run_cli(args: list[str]) -> subprocess.CompletedProcess[str]:
    return _run(["-m", "modalitymap", *args])


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_report(out_dir: Path) -> dict[str, Any]:
    report = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
    validate_report(report)
    return report


def _assert_report_matches_truth(report: dict[str, Any], scenario: Scenario) -> None:
    truth = scenario.truth
    counts = report["counts"]
    assert counts["raw_observations"] == truth.raw_observations
    assert counts["union"] == truth.union
    assert counts["unique_valid_identities"] == truth.union
    assert counts["all_modalities_intersection"] == truth.intersection
    assert counts["complete"] == truth.complete
    assert counts["partial_paired"] == truth.partial_paired
    assert counts["modality_only"] == truth.modality_only
    assert counts["duplicate_ambiguous_keys"] == truth.duplicate_ambiguous_keys
    assert counts["missing_identity_rows"] == truth.missing_identity_rows
    expected_orphan = (
        truth.partial_paired + truth.modality_only
        if scenario.identity_config.expectation is Expectation.FULLY_PAIRED
        else 0
    )
    assert counts["orphan_expected"] == expected_orphan
    assert report["pairwise_overlap"] == truth.pairwise_overlap
    patterns = {
        "+".join(pattern["modalities"]): pattern["count"]
        for pattern in report["membership_patterns"]
    }
    assert patterns == truth.membership_patterns
    assert report["row_accounting"] == truth.row_accounting
    assert report["modalities"] == list(scenario.modalities)
    # Default export is aggregate-only.
    assert report["privacy"] == {
        "raw_ids_included": False,
        "raw_metadata_values_included": False,
        # ADR-002: flag tells the truth about strata labels present.
        "strata_labels_included": bool(report["batch_coverage"]),
    }


def _assert_validate_report_ok(report_json: Path) -> None:
    completed = _run_cli(["validate-report", str(report_json)])
    assert completed.returncode == 0, completed.stderr
    assert "OK" in completed.stdout
    assert "modalitymap.report/v1" in completed.stdout


# ---------------------------------------------------------------------------
# Fixture writers (preset tables -> .h5ad / .h5mu, as in test_io_backed)
# ---------------------------------------------------------------------------


def _anndata_from_table(table: RawModalityTable, n_vars: int = 4) -> ad.AnnData:
    obs = table.obs.copy()
    obs.index = pd.Index(table.obs_names)
    return ad.AnnData(
        X=np.zeros((len(table.obs_names), n_vars), dtype=np.float32),
        obs=obs,
    )


def _write_h5ad(table: RawModalityTable, path: Path) -> Path:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _anndata_from_table(table).write_h5ad(path)
    return path


def _write_h5mu(scenario: Scenario, path: Path) -> Path:
    import mudata

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mdata = mudata.MuData(
            {
                name: _anndata_from_table(scenario.tables[name])
                for name in scenario.modalities
            }
        )
        mdata.write(path)
    return path


def _inspect_args_for(scenario: Scenario) -> list[str]:
    """CLI options reproducing the preset's declared configuration.

    MM-B/MM-F both use bare ``obs_names`` identity (exact, mosaic)
    with sample/batch/donor shared fields and a batch_id stratum, so
    inspect must be told the shared/strata fields explicitly -- the
    CLI compares only declared fields.
    """
    args = [
        "--expectation",
        scenario.identity_config.expectation.value,
        "--normalization",
        scenario.identity_config.normalization.value,
        "--strata-key",
        "batch_id",
    ]
    for field in sorted(scenario.shared_field_map):
        args += ["--shared-field", field]
    return args


# ---------------------------------------------------------------------------
# demo MM-A..MM-H (Q10)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("preset", PRESETS)
def test_demo_preset_end_to_end(preset: str, tmp_path: Path) -> None:
    out = tmp_path / preset
    completed = _run_cli(
        ["demo", "--preset", preset, "--seed", "20261129", "--out", str(out)]
    )
    assert completed.returncode == 0, completed.stderr
    assert f"preset: {preset}" in completed.stdout
    scenario = get_preset(preset)
    report = _load_report(out)
    assert report["run_id"] == f"MM-DEMO-{preset}"
    _assert_report_matches_truth(report, scenario)
    # Metadata audit in the demo report equals preset truth too.
    for entry in report["metadata_audit"]:
        field = entry["field"]
        assert (
            entry["value_conflict_count"]
            == scenario.truth.metadata_value_conflicts[field]
        )
        assert (
            entry["missingness_difference_count"]
            == scenario.truth.metadata_missingness_differences[field]
        )
    assert not (out / "observations.csv").exists()
    _assert_validate_report_ok(out / "report.json")


# ---------------------------------------------------------------------------
# inspect .h5mu / 3 x .h5ad (Q05) with input-hash invariance (Q06)
# ---------------------------------------------------------------------------


def test_inspect_h5mu_mm_b_input_unchanged(tmp_path: Path) -> None:
    scenario = get_preset("MM-B")
    h5mu = _write_h5mu(scenario, tmp_path / "sample.h5mu")
    digest_before = _sha256(h5mu)
    out = tmp_path / "inspect-h5mu"
    completed = _run_cli(
        ["inspect", str(h5mu), *_inspect_args_for(scenario), "--out", str(out)]
    )
    assert completed.returncode == 0, completed.stderr
    assert _sha256(h5mu) == digest_before
    report = _load_report(out)
    _assert_report_matches_truth(report, scenario)
    _assert_validate_report_ok(out / "report.json")


@pytest.mark.parametrize("preset", ["MM-B", "MM-F"])
def test_inspect_three_h5ad_inputs_unchanged(preset: str, tmp_path: Path) -> None:
    scenario = get_preset(preset)
    paths = {
        name: _write_h5ad(scenario.tables[name], tmp_path / f"{name}.h5ad")
        for name in scenario.modalities
    }
    digests_before = {name: _sha256(path) for name, path in paths.items()}
    out = tmp_path / f"inspect-{preset}"
    args = ["inspect"]
    for name in scenario.modalities:
        args += ["--modality", f"{name}={paths[name]}"]
    args += [*_inspect_args_for(scenario), "--out", str(out)]
    completed = _run_cli(args)
    assert completed.returncode == 0, completed.stderr
    assert {name: _sha256(path) for name, path in paths.items()} == digests_before
    report = _load_report(out)
    _assert_report_matches_truth(report, scenario)
    for entry in report["metadata_audit"]:
        field = entry["field"]
        assert (
            entry["value_conflict_count"]
            == scenario.truth.metadata_value_conflicts[field]
        ), field
        assert (
            entry["missingness_difference_count"]
            == scenario.truth.metadata_missingness_differences[field]
        ), field
    if preset == "MM-F":
        # The planted dtype drift / donor conflict survive the
        # .h5ad round trip: batch_id conflicts on all 4 identities,
        # donor_id on 1, with 1 donor missingness difference.
        by_field = {entry["field"]: entry for entry in report["metadata_audit"]}
        assert by_field["batch_id"]["value_conflict_count"] == 4
        assert by_field["batch_id"]["family_drift"] is True
        assert by_field["donor_id"]["value_conflict_count"] == 1
        assert by_field["donor_id"]["missingness_difference_count"] == 1
    _assert_validate_report_ok(out / "report.json")


# ---------------------------------------------------------------------------
# T010 scripts as subprocesses
# ---------------------------------------------------------------------------


def test_benchmark_script_small_run(tmp_path: Path) -> None:
    out = tmp_path / "benchmark_small.json"
    completed = _run(
        [
            str(REPO_ROOT / "scripts" / "benchmark_pairing.py"),
            "--cells",
            "500",
            "--modalities",
            "3",
            "--repeat",
            "3",
            "--seed",
            "20261129",
            "--out",
            str(out),
        ]
    )
    assert completed.returncode == 0, completed.stderr
    payload = json.loads(completed.stdout)
    assert json.loads(out.read_text(encoding="utf-8")) == payload
    assert payload["schema"] == "modalitymap.benchmark/v1"
    assert payload["parameters"]["cells_union_identities"] == 500
    assert payload["parameters"]["modalities"] == 3
    assert payload["parameters"]["repeat"] == 3
    assert payload["table_shape"]["union_identities"] == 500
    assert payload["table_shape"]["raw_observations"] <= 1500
    assert payload["table_shape"]["row_accounting"]["unaccounted_rows"] == 0
    timing = payload["timing_s"]
    assert len(timing["durations"]) == 3
    assert timing["max"] >= timing["p95"] >= timing["median"] >= timing["min"] >= 0
    assert payload["budget"]["p95_limit_s"] == 3.0
    assert payload["budget"]["pass"] is True
    environment = payload["environment"]
    assert environment["cpu_count"]
    assert environment["ram_total_bytes"]
    assert environment["os"]
    assert environment["python_version"]
    assert environment["uv_lock_sha256"] == _sha256(REPO_ROOT / "uv.lock")


def test_generate_scenarios_script_is_deterministic(tmp_path: Path) -> None:
    manifests: list[bytes] = []
    for run in ("first", "second"):
        out_dir = tmp_path / run
        completed = _run(
            [
                str(REPO_ROOT / "scripts" / "generate_scenarios.py"),
                "--count",
                "100",
                "--seed",
                "20261129",
                "--out",
                str(out_dir),
            ]
        )
        assert completed.returncode == 0, completed.stderr
        manifests.append((out_dir / "scenario_manifest.json").read_bytes())
    assert manifests[0] == manifests[1]

    manifest = json.loads(manifests[0])
    assert manifest["schema"] == "modalitymap.scenario-manifest/v1"
    assert manifest["count"] == 100
    assert manifest["seed"] == 20261129
    assert sum(manifest["family_counts"].values()) == 100
    assert len(manifest["scenarios"]) == 100
    assert manifest["scenarios"][0]["scenario_id"] == "MM-S0001"
    for entry in manifest["scenarios"]:
        assert entry["family"] in manifest["family_counts"]
        assert len(entry["scenario_hash"]) == 64
        assert entry["truth"]["row_accounting"]["unaccounted_rows"] == 0
    digest = manifest["aggregate_digest"]
    assert isinstance(digest, str) and len(digest) == 64
