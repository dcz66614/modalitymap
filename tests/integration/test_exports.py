"""T007 export tests: bundle contents, determinism, HTML discipline."""

from __future__ import annotations

import csv
import dataclasses
import hashlib
import io
import json
from pathlib import Path
from typing import Any

import pytest

from modalitymap.core.coverage import compute_batch_coverage
from modalitymap.core.identity import build_identity_keys
from modalitymap.core.metadata import audit_metadata
from modalitymap.core.pairing import analyze_pairing
from modalitymap.core.types import IdentityIndex, ModalityMapError
from modalitymap.report import build_report, export_report, validate_report
from modalitymap.synthetic.generator import Scenario
from modalitymap.synthetic.presets import preset_mm_b

DEFAULT_FILES = {
    "report.json",
    "pairwise_matrix.csv",
    "membership_patterns.csv",
    "batch_coverage.csv",
    "metadata_conflicts.csv",
    "index.html",
}


def build(scenario: Scenario) -> tuple[dict[str, Any], IdentityIndex]:
    inputs = [scenario.tables[m].to_modality_input() for m in scenario.modalities]
    config = scenario.run_config()
    index = build_identity_keys(inputs, config.identity)
    pairing = analyze_pairing(index)
    metadata = audit_metadata(inputs, index, config.shared_field_map)
    coverage = compute_batch_coverage(inputs, index, pairing, config.strata_field_map)
    return build_report(pairing, metadata, coverage, index, config), index


def read_csv(path: Path) -> list[list[str]]:
    return list(csv.reader(io.StringIO(path.read_text(encoding="utf-8"))))


def test_default_export_creates_exactly_six_files(tmp_path: Path) -> None:
    report, _ = build(preset_mm_b())
    manifest = export_report(report, tmp_path / "out")
    assert {path.name for path in manifest.files} == DEFAULT_FILES
    assert {path.name for path in (tmp_path / "out").iterdir()} == DEFAULT_FILES
    assert not (tmp_path / "out" / "observations.csv").exists()
    assert set(manifest.sha256) == DEFAULT_FILES


def test_report_json_round_trips_and_validates(tmp_path: Path) -> None:
    report, _ = build(preset_mm_b())
    export_report(report, tmp_path)
    text = (tmp_path / "report.json").read_text(encoding="utf-8")
    assert text.endswith("\n")
    loaded = json.loads(text)
    assert loaded == report
    validate_report(loaded)
    # Deterministic bytes: sorted keys, 2-space indent.
    assert text == json.dumps(loaded, sort_keys=True, indent=2, ensure_ascii=False) + "\n"


def test_csv_headers_and_rows_match_report(tmp_path: Path) -> None:
    report, _ = build(preset_mm_b())
    export_report(report, tmp_path)

    matrix = read_csv(tmp_path / "pairwise_matrix.csv")
    assert matrix[0] == ["modality", "rna", "atac", "protein"]
    assert matrix[1:] == [
        ["rna", "5", "3", "3"],
        ["atac", "3", "5", "3"],
        ["protein", "3", "3", "5"],
    ]

    patterns = read_csv(tmp_path / "membership_patterns.csv")
    assert patterns[0] == ["modalities", "count", "classification", "orphan_expected"]
    assert len(patterns) - 1 == len(report["membership_patterns"])
    assert sum(int(row[1]) for row in patterns[1:]) == report["counts"]["union"]
    assert patterns[1] == ["rna+atac+protein", "2", "complete", "false"]

    batch = read_csv(tmp_path / "batch_coverage.csv")
    assert batch[0] == [
        "modality",
        "strata_field",
        "strata_value",
        "raw_rows",
        "valid_identities",
        "complete_identities",
        "paired_identities",
        "complete_coverage",
        "paired_coverage",
    ]
    assert len(batch) - 1 == len(report["batch_coverage"])

    conflicts = read_csv(tmp_path / "metadata_conflicts.csv")
    assert conflicts[0][0] == "field"
    assert [row[0] for row in conflicts[1:]] == [
        entry["field"] for entry in report["metadata_audit"]
    ]


def test_index_html_is_offline_escaped_and_carries_headlines(tmp_path: Path) -> None:
    report, _ = build(preset_mm_b())
    export_report(report, tmp_path)
    document = (tmp_path / "index.html").read_text(encoding="utf-8")
    assert "http://" not in document
    assert "https://" not in document
    assert "<script" not in document
    # Headline numbers and limitations are present.
    assert "Unique valid identities (union)" in document
    assert ">8<" in document
    assert "not a model-registration validation" in document
    assert "does not establish biological identity" in document
    # Book 4.3 wording discipline.
    assert "no conflict was" in document
    assert "not that the pairing is biologically" in document
    assert "No single health score is computed" in document


def test_index_html_escapes_interpolated_values(tmp_path: Path) -> None:
    report, _ = build(preset_mm_b())
    report = {**report, "run_id": "<script>alert(1)</script>"}
    export_report(report, tmp_path)
    document = (tmp_path / "index.html").read_text(encoding="utf-8")
    assert "<script" not in document
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in document


def test_include_row_ids_adds_observations_csv(tmp_path: Path) -> None:
    report, index = build(preset_mm_b())
    manifest = export_report(report, tmp_path, include_row_ids=True, identity_index=index)
    assert {path.name for path in manifest.files} == DEFAULT_FILES | {"observations.csv"}
    rows = read_csv(tmp_path / "observations.csv")
    assert rows[0] == ["modality", "row_index", "identity_key", "status", "reason"]
    assert len(rows) - 1 == report["counts"]["raw_observations"]
    assert all(row[3] == "valid" for row in rows[1:])
    assert "C001" in (tmp_path / "observations.csv").read_text(encoding="utf-8")


def test_manifest_hashes_match_file_bytes(tmp_path: Path) -> None:
    report, index = build(preset_mm_b())
    manifest = export_report(report, tmp_path, include_row_ids=True, identity_index=index)
    for path in manifest.files:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        assert manifest.sha256[path.name] == digest


def test_reexport_is_deterministic_and_default_removes_stale_observations(
    tmp_path: Path,
) -> None:
    report, index = build(preset_mm_b())
    first = export_report(report, tmp_path, include_row_ids=True, identity_index=index)
    second = export_report(report, tmp_path, include_row_ids=True, identity_index=index)
    assert first.sha256 == second.sha256
    assert (tmp_path / "observations.csv").exists()

    default = export_report(report, tmp_path)
    assert {path.name for path in default.files} == DEFAULT_FILES
    assert not (tmp_path / "observations.csv").exists()
    again = export_report(report, tmp_path)
    assert default.sha256 == again.sha256


def test_export_refuses_existing_file_path(tmp_path: Path) -> None:
    report, _ = build(preset_mm_b())
    blocker = tmp_path / "blocker"
    blocker.write_text("not a directory", encoding="utf-8")
    with pytest.raises(ModalityMapError) as excinfo:
        export_report(report, blocker)
    assert excinfo.value.code == "MM_EXPORT_OUTPUT_NOT_DIRECTORY"


def test_row_level_export_requires_identity_index(tmp_path: Path) -> None:
    report, _ = build(preset_mm_b())
    with pytest.raises(ModalityMapError) as excinfo:
        export_report(report, tmp_path, include_row_ids=True)
    assert excinfo.value.code == "MM_EXPORT_ROW_IDS_REQUIRE_INDEX"
    assert list(tmp_path.iterdir()) == []


def test_null_coverage_is_empty_csv_cell(tmp_path: Path) -> None:
    report, _ = build(preset_mm_b())
    entry = dict(report["batch_coverage"][0])
    entry["complete_coverage"] = None
    entry["paired_coverage"] = None
    report = {**report, "batch_coverage": [entry]}
    export_report(report, tmp_path)
    rows = read_csv(tmp_path / "batch_coverage.csv")
    assert rows[1][-2:] == ["", ""]


def test_export_creates_nested_output_dir(tmp_path: Path) -> None:
    report, _ = build(preset_mm_b())
    manifest = export_report(report, tmp_path / "a" / "b" / "out")
    assert manifest.output_dir.is_dir()
    assert len(manifest.files) == 6
    # dataclasses import is used by sibling helpers in other suites; keep
    # the manifest immutable.
    with pytest.raises(dataclasses.FrozenInstanceError):
        manifest.output_dir = tmp_path  # type: ignore[misc]
