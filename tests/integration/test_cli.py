"""T008 CLI integration tests: inspect / demo / benchmark / validate-report.

All fixtures are synthetic (T002 presets written to ``tmp_path`` as
.h5mu/.h5ad in-test); no binary fixtures are committed. Expected
counts come from the preset truth manifests / book section 7.2, never
from re-running the production pipeline in the test.
"""

from __future__ import annotations

import json
import subprocess
import sys
import warnings
from pathlib import Path
from typing import Any

import anndata as ad
import mudata
import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner, Result

from modalitymap import __version__
from modalitymap.cli import app
from modalitymap.report import validate_report
from modalitymap.synthetic.generator import RawModalityTable, Scenario
from modalitymap.synthetic.presets import fixed_example_7_2, get_preset

runner = CliRunner()


def _stderr(result: Result) -> str:
    try:
        return result.stderr
    except ValueError:  # stderr mixed into output by older click
        return result.output


def _combined(result: Result) -> str:
    stderr = _stderr(result)
    return result.output if stderr == result.output else result.output + stderr


def _load_report(out_dir: Path) -> dict[str, Any]:
    report = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
    validate_report(report)
    return report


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
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mdata = mudata.MuData(
            {name: _anndata_from_table(scenario.tables[name]) for name in scenario.modalities}
        )
        mdata.write(path)
    return path


def _write_scenario_h5ads(scenario: Scenario, directory: Path) -> dict[str, Path]:
    return {
        name: _write_h5ad(scenario.tables[name], directory / f"{name}.h5ad")
        for name in scenario.modalities
    }


# ---------------------------------------------------------------------------
# --help / --version / entry points
# ---------------------------------------------------------------------------


def test_help_lists_all_commands() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0, _combined(result)
    for command in ("inspect", "demo", "benchmark", "validate-report"):
        assert command in result.output


def test_version() -> None:
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0, _combined(result)
    assert __version__ in result.output


def test_python_m_entry_point_help() -> None:
    completed = subprocess.run(
        [sys.executable, "-m", "modalitymap", "--help"],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    for command in ("inspect", "demo", "benchmark", "validate-report"):
        assert command in completed.stdout


# ---------------------------------------------------------------------------
# demo
# ---------------------------------------------------------------------------


def test_demo_mm_b_counts_match_preset_truth(tmp_path: Path) -> None:
    out = tmp_path / "MM-B"
    result = runner.invoke(
        app, ["demo", "--preset", "MM-B", "--seed", "20261129", "--out", str(out)]
    )
    assert result.exit_code == 0, _combined(result)
    truth = get_preset("MM-B").truth
    report = _load_report(out)
    assert report["run_id"] == "MM-DEMO-MM-B"
    assert report["counts"]["union"] == truth.union == 8
    assert report["counts"]["all_modalities_intersection"] == truth.intersection == 2
    assert report["counts"]["complete"] == truth.complete == 2
    assert report["counts"]["partial_paired"] == truth.partial_paired == 3
    assert report["counts"]["modality_only"] == truth.modality_only == 3
    assert report["counts"]["raw_observations"] == truth.raw_observations == 15
    assert "union: 8" in result.output
    assert "intersection: 2" in result.output
    assert not (out / "observations.csv").exists()


def test_demo_twice_byte_identical_report(tmp_path: Path) -> None:
    first, second = tmp_path / "first", tmp_path / "second"
    for out in (first, second):
        result = runner.invoke(app, ["demo", "--preset", "MM-B", "--out", str(out)])
        assert result.exit_code == 0, _combined(result)
    assert (first / "report.json").read_bytes() == (second / "report.json").read_bytes()


def test_demo_expectation_override_changes_orphan_count(tmp_path: Path) -> None:
    out = tmp_path / "MM-B-fully-paired"
    result = runner.invoke(
        app,
        [
            "demo",
            "--preset",
            "MM-B",
            "--expectation",
            "fully_paired",
            "--out",
            str(out),
        ],
    )
    assert result.exit_code == 0, _combined(result)
    report = _load_report(out)
    assert report["expectation"] == "fully_paired"
    # partial (3) + modality-only (3) are orphans under fully_paired.
    assert report["counts"]["orphan_expected"] == 6
    assert "orphan_expected: 6" in result.output


def test_demo_invalid_preset_is_usage_error(tmp_path: Path) -> None:
    result = runner.invoke(
        app, ["demo", "--preset", "MM-Z", "--out", str(tmp_path / "bad")]
    )
    assert result.exit_code != 0
    assert "MM-A" in _combined(result)
    assert "MM-H" in _combined(result)
    assert "Traceback" not in _combined(result)


# ---------------------------------------------------------------------------
# inspect
# ---------------------------------------------------------------------------


def test_inspect_h5mu_fixture(tmp_path: Path) -> None:
    scenario = get_preset("MM-B")
    h5mu = _write_h5mu(scenario, tmp_path / "sample.h5mu")
    out = tmp_path / "run-001"
    result = runner.invoke(
        app,
        ["inspect", str(h5mu), "--expectation", "mosaic", "--out", str(out)],
    )
    assert result.exit_code == 0, _combined(result)
    truth = scenario.truth
    assert f"union: {truth.union}" in result.output
    assert f"intersection: {truth.intersection}" in result.output
    assert "rna: raw=5 valid=5" in result.output
    assert str(out / "report.json") in result.output
    report = _load_report(out)
    assert report["run_id"] == "modalitymap-run"
    assert report["counts"]["union"] == truth.union
    assert report["counts"]["complete"] == truth.complete
    assert not (out / "observations.csv").exists()


def test_inspect_three_h5ad_with_scope_key_matches_section_7_2(tmp_path: Path) -> None:
    scenario = fixed_example_7_2()
    paths = _write_scenario_h5ads(scenario, tmp_path)
    out = tmp_path / "run-002"
    args = ["inspect"]
    for name in ("rna", "atac", "protein"):
        args += ["--modality", f"{name}={paths[name]}"]
    args += [
        "--expectation",
        "fully_paired",
        "--scope-key",
        "sample_id",
        "--strata-key",
        "batch_id",
        "--shared-field",
        "donor_id",
        "--shared-field",
        "batch_id",
        "--out",
        str(out),
    ]
    result = runner.invoke(app, args)
    assert result.exit_code == 0, _combined(result)
    # Book section 7.2: union 5, intersection 1, complete 1,
    # partial 3, modality-only 1, raw 10.
    for line in (
        "union: 5",
        "intersection: 1",
        "complete: 1",
        "partial_paired: 3",
        "modality_only: 1",
        "orphan_expected: 4",
    ):
        assert line in result.output
    report = _load_report(out)
    assert report["counts"]["raw_observations"] == 10
    assert report["identity"]["scope_fields"] == ["sample_id"]
    assert report["row_accounting"] == {
        "input_rows": 10,
        "classified_rows": 10,
        "unaccounted_rows": 0,
    }


def test_inspect_obs_columns_identity(tmp_path: Path) -> None:
    scenario = fixed_example_7_2()
    paths = _write_scenario_h5ads(scenario, tmp_path)
    out = tmp_path / "run-obs-columns"
    args = ["inspect"]
    for name in ("rna", "atac", "protein"):
        args += ["--modality", f"{name}={paths[name]}"]
    args += [
        "--id-source",
        "obs_columns",
        "--id-field",
        "sample_id",
        "--id-field",
        "obs_names",
        "--out",
        str(out),
    ]
    result = runner.invoke(app, args)
    assert result.exit_code == 0, _combined(result)
    assert "union: 5" in result.output
    assert "intersection: 1" in result.output
    report = _load_report(out)
    assert report["identity"]["source"] == "obs_columns"


def test_inspect_missing_file_reports_code_without_traceback(tmp_path: Path) -> None:
    result = runner.invoke(
        app,
        [
            "inspect",
            str(tmp_path / "missing.h5mu"),
            "--out",
            str(tmp_path / "run-missing"),
        ],
    )
    assert result.exit_code != 0
    assert "MM_INPUT" in _stderr(result)
    assert "Traceback" not in _combined(result)


def test_inspect_both_input_modes_is_usage_error(tmp_path: Path) -> None:
    h5mu = _write_h5mu(get_preset("MM-B"), tmp_path / "sample.h5mu")
    result = runner.invoke(
        app,
        [
            "inspect",
            str(h5mu),
            "--modality",
            f"rna={tmp_path / 'rna.h5ad'}",
            "--out",
            str(tmp_path / "run-both"),
        ],
    )
    assert result.exit_code != 0
    assert "not both" in _combined(result)
    assert "Traceback" not in _combined(result)


def test_inspect_neither_input_mode_is_usage_error(tmp_path: Path) -> None:
    result = runner.invoke(app, ["inspect", "--out", str(tmp_path / "run-neither")])
    assert result.exit_code != 0
    assert "--modality" in _combined(result)
    assert "Traceback" not in _combined(result)


def test_inspect_include_row_ids_writes_observations_and_warns(tmp_path: Path) -> None:
    h5mu = _write_h5mu(get_preset("MM-B"), tmp_path / "sample.h5mu")
    out = tmp_path / "run-row-ids"
    result = runner.invoke(
        app, ["inspect", str(h5mu), "--include-row-ids", "--out", str(out)]
    )
    assert result.exit_code == 0, _combined(result)
    assert (out / "observations.csv").is_file()
    assert "--include-row-ids" in _stderr(result)
    assert "sensitive" in _stderr(result)
    report = _load_report(out)
    assert report["privacy"]["raw_ids_included"] is True


def test_inspect_sample_strata_key_warns_labels_are_visible(tmp_path: Path) -> None:
    h5mu = _write_h5mu(get_preset("MM-B"), tmp_path / "sample.h5mu")
    out = tmp_path / "run-strata"
    result = runner.invoke(
        app, ["inspect", str(h5mu), "--strata-key", "sample_id", "--out", str(out)]
    )
    assert result.exit_code == 0, _combined(result)
    assert "strata" in _stderr(result)
    assert "default report" in _stderr(result)
    report = _load_report(out)
    assert {entry["strata_field"] for entry in report["batch_coverage"]} == {"sample_id"}


# ---------------------------------------------------------------------------
# validate-report
# ---------------------------------------------------------------------------


def test_validate_report_ok_corrupted_and_missing(tmp_path: Path) -> None:
    out = tmp_path / "MM-A"
    demo = runner.invoke(app, ["demo", "--preset", "MM-A", "--out", str(out)])
    assert demo.exit_code == 0, _combined(demo)

    ok = runner.invoke(app, ["validate-report", str(out / "report.json")])
    assert ok.exit_code == 0, _combined(ok)
    assert "OK" in ok.output
    assert "modalitymap.report/v1" in ok.output
    assert "MM-DEMO-MM-A" in ok.output

    corrupted = json.loads((out / "report.json").read_text(encoding="utf-8"))
    del corrupted["counts"]
    corrupted_path = tmp_path / "corrupted.json"
    corrupted_path.write_text(json.dumps(corrupted), encoding="utf-8")
    bad = runner.invoke(app, ["validate-report", str(corrupted_path)])
    assert bad.exit_code != 0
    assert "MM_SCHEMA" in _stderr(bad)
    assert "Traceback" not in _combined(bad)

    missing = runner.invoke(app, ["validate-report", str(tmp_path / "nope.json")])
    assert missing.exit_code != 0
    assert "Traceback" not in _combined(missing)


def test_validate_report_invalid_json(tmp_path: Path) -> None:
    path = tmp_path / "broken.json"
    path.write_text("{not json", encoding="utf-8")
    result = runner.invoke(app, ["validate-report", str(path)])
    assert result.exit_code != 0
    assert "MM_SCHEMA_INVALID_JSON" in _stderr(result)
    assert "Traceback" not in _combined(result)


def test_validate_report_rejects_duplicate_json_keys(tmp_path: Path) -> None:
    # FIX-P060-06 (T011 P2-01): a duplicated top-level "schema" key
    # whose first value is bogus must fail closed, not last-key-wins.
    out = tmp_path / "MM-A"
    demo = runner.invoke(app, ["demo", "--preset", "MM-A", "--out", str(out)])
    assert demo.exit_code == 0, _combined(demo)
    text = (out / "report.json").read_text(encoding="utf-8")
    duplicated = '{"schema": "bogus", ' + text.lstrip().removeprefix("{")
    path = tmp_path / "duplicated.json"
    path.write_text(duplicated, encoding="utf-8")
    result = runner.invoke(app, ["validate-report", str(path)])
    assert result.exit_code != 0
    assert "MM_REPORT_DUPLICATE_KEY" in _stderr(result)
    assert "Traceback" not in _combined(result)


def test_validate_report_rejects_semantically_tampered_report(
    tmp_path: Path,
) -> None:
    out = tmp_path / "MM-A"
    demo = runner.invoke(app, ["demo", "--preset", "MM-A", "--out", str(out)])
    assert demo.exit_code == 0, _combined(demo)
    tampered = json.loads((out / "report.json").read_text(encoding="utf-8"))
    tampered["counts"]["union"] = 99999
    path = tmp_path / "tampered.json"
    path.write_text(json.dumps(tampered), encoding="utf-8")
    result = runner.invoke(app, ["validate-report", str(path)])
    assert result.exit_code != 0
    assert "MM_REPORT_COUNTS_INCONSISTENT" in _stderr(result)
    assert "Traceback" not in _combined(result)


# ---------------------------------------------------------------------------
# benchmark
# ---------------------------------------------------------------------------


def test_benchmark_prints_json_with_p95() -> None:
    result = runner.invoke(
        app,
        [
            "benchmark",
            "--cells",
            "2000",
            "--modalities",
            "3",
            "--repeat",
            "3",
            "--seed",
            "20261129",
        ],
    )
    assert result.exit_code == 0, _combined(result)
    payload = json.loads(result.output)
    assert payload["cells"] == 2000
    assert payload["modalities"] == 3
    assert payload["repeat"] == 3
    assert payload["p95_s"] >= payload["median_s"] >= 0
    assert payload["max_s"] >= payload["p95_s"]
    assert payload["python_version"]
    assert payload["platform"]


@pytest.mark.parametrize("modalities", ["1", "4"])
def test_benchmark_invalid_modality_count_is_usage_error(modalities: str) -> None:
    result = runner.invoke(
        app,
        ["benchmark", "--cells", "100", "--modalities", modalities, "--repeat", "1"],
    )
    assert result.exit_code != 0
    assert "--modalities" in _combined(result)
    assert "Traceback" not in _combined(result)
