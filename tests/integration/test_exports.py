"""T007 export tests: bundle contents, determinism, HTML discipline."""

from __future__ import annotations

import csv
import dataclasses
import hashlib
import io
import json
import os
from pathlib import Path
from typing import Any

import pandas as pd  # type: ignore[import-untyped]
import pytest

import modalitymap.report.export as export_module
from modalitymap.core.coverage import compute_batch_coverage
from modalitymap.core.identity import build_identity_keys
from modalitymap.core.metadata import audit_metadata
from modalitymap.core.pairing import analyze_pairing
from modalitymap.core.types import (
    Expectation,
    IdentityConfig,
    IdentityIndex,
    IdentitySource,
    ModalityInput,
    ModalityMapError,
    Normalization,
    RunConfig,
)
from modalitymap.report import build_report, export_report, validate_report
from modalitymap.report.export import _csv_bytes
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


def build(
    scenario: Scenario, *, include_row_ids: bool = False
) -> tuple[dict[str, Any], IdentityIndex]:
    inputs = [scenario.tables[m].to_modality_input() for m in scenario.modalities]
    config = scenario.run_config()
    if include_row_ids:
        config = dataclasses.replace(config, include_row_ids=True)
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
    report, index = build(preset_mm_b(), include_row_ids=True)
    manifest = export_report(report, tmp_path, include_row_ids=True, identity_index=index)
    assert {path.name for path in manifest.files} == DEFAULT_FILES | {"observations.csv"}
    rows = read_csv(tmp_path / "observations.csv")
    assert rows[0] == ["modality", "row_index", "identity_key", "status", "reason"]
    assert len(rows) - 1 == report["counts"]["raw_observations"]
    assert all(row[3] == "valid" for row in rows[1:])
    assert "C001" in (tmp_path / "observations.csv").read_text(encoding="utf-8")


def test_manifest_hashes_match_file_bytes(tmp_path: Path) -> None:
    report, index = build(preset_mm_b(), include_row_ids=True)
    manifest = export_report(report, tmp_path, include_row_ids=True, identity_index=index)
    for path in manifest.files:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        assert manifest.sha256[path.name] == digest


def test_reexport_is_deterministic_and_default_removes_stale_observations(
    tmp_path: Path,
) -> None:
    report, index = build(preset_mm_b(), include_row_ids=True)
    first = export_report(report, tmp_path, include_row_ids=True, identity_index=index)
    second = export_report(report, tmp_path, include_row_ids=True, identity_index=index)
    assert first.sha256 == second.sha256
    assert (tmp_path / "observations.csv").exists()

    # A later default export (default report, consistent flags)
    # removes the stale row-level file from the earlier opt-in export.
    default_report, _ = build(preset_mm_b())
    default = export_report(default_report, tmp_path)
    assert {path.name for path in default.files} == DEFAULT_FILES
    assert not (tmp_path / "observations.csv").exists()
    again = export_report(default_report, tmp_path)
    assert default.sha256 == again.sha256


def test_export_refuses_existing_file_path(tmp_path: Path) -> None:
    report, _ = build(preset_mm_b())
    blocker = tmp_path / "blocker"
    blocker.write_text("not a directory", encoding="utf-8")
    with pytest.raises(ModalityMapError) as excinfo:
        export_report(report, blocker)
    assert excinfo.value.code == "MM_EXPORT_OUTPUT_NOT_DIRECTORY"


def test_row_level_export_requires_identity_index(tmp_path: Path) -> None:
    report, _ = build(preset_mm_b(), include_row_ids=True)
    with pytest.raises(ModalityMapError) as excinfo:
        export_report(report, tmp_path, include_row_ids=True)
    assert excinfo.value.code == "MM_EXPORT_ROW_IDS_REQUIRE_INDEX"
    assert list(tmp_path.iterdir()) == []


def test_null_coverage_is_empty_csv_cell(tmp_path: Path) -> None:
    # ADR-002 semantic validation rejects hand-nulled coverages, so
    # build a report whose null is genuine: rna's only row has a
    # missing identity, so its strata bucket has zero valid
    # identities and null coverages.
    inputs = [
        ModalityInput(
            name="rna",
            source_path="synthetic://rna",
            obs_names=[""],
            obs=pd.DataFrame({"batch_id": ["b1"]}),
        ),
        ModalityInput(
            name="atac",
            source_path="synthetic://atac",
            obs_names=["c1"],
            obs=pd.DataFrame({"batch_id": ["b1"]}),
        ),
    ]
    config = RunConfig(
        modalities=("rna", "atac"),
        identity=IdentityConfig(
            source=IdentitySource.OBS_NAMES,
            fields_by_modality={"rna": ["obs_names"], "atac": ["obs_names"]},
            normalization=Normalization.EXACT,
            expectation=Expectation.MOSAIC,
        ),
        shared_field_map={},
        strata_field_map={"batch_id": {"rna": "batch_id", "atac": "batch_id"}},
    )
    index = build_identity_keys(inputs, config.identity)
    pairing = analyze_pairing(index)
    metadata = audit_metadata(inputs, index, config.shared_field_map)
    coverage = compute_batch_coverage(inputs, index, pairing, config.strata_field_map)
    report = build_report(pairing, metadata, coverage, index, config)
    assert report["batch_coverage"][0]["complete_coverage"] is None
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


# ---------------------------------------------------------------------------
# FIX-P060-05: CSV formula neutralization, privacy-flag consistency,
# symlink refusal, atomic bundle swap
# ---------------------------------------------------------------------------

_FORMULA_LEADING = set("=+-@\t\r")
_CSV_FILES = [
    "pairwise_matrix.csv",
    "membership_patterns.csv",
    "batch_coverage.csv",
    "metadata_conflicts.csv",
    "observations.csv",
]


def _hostile_report() -> tuple[dict[str, Any], IdentityIndex]:
    """Opt-in report whose modality/field names are formula-leading."""
    modalities = ("=2+5", "@atac", "-x")
    inputs = [
        ModalityInput(
            name=name,
            source_path=f"synthetic://{name}",
            obs_names=["shared", f"only-{index}"],
            obs=pd.DataFrame(
                {"=evilfield": ["v1", "v1"], "+batch": ["b1", "b1"]}
            ),
        )
        for index, name in enumerate(modalities)
    ]
    config = RunConfig(
        modalities=modalities,
        identity=IdentityConfig(
            source=IdentitySource.OBS_NAMES,
            fields_by_modality={m: ["obs_names"] for m in modalities},
            normalization=Normalization.EXACT,
            expectation=Expectation.MOSAIC,
        ),
        shared_field_map={"=evilfield": {m: "=evilfield" for m in modalities}},
        strata_field_map={"+batch": {m: "+batch" for m in modalities}},
        include_row_ids=True,
        run_id="MM-TEST-HOSTILE-NAMES",
    )
    index = build_identity_keys(inputs, config.identity)
    pairing = analyze_pairing(index)
    metadata = audit_metadata(inputs, index, config.shared_field_map)
    coverage = compute_batch_coverage(inputs, index, pairing, config.strata_field_map)
    return build_report(pairing, metadata, coverage, index, config), index


@pytest.mark.parametrize("leading", ["=", "+", "-", "@", "\t", "\r"])
def test_csv_bytes_neutralizes_every_formula_leading_character(
    leading: str,
) -> None:
    payload = _csv_bytes([f"{leading}header", "plain", "5"], [[f"{leading}cell", "x", "0.5"]])
    rows = list(csv.reader(io.StringIO(payload.decode("utf-8"))))
    assert rows[0] == [f"'{leading}header", "plain", "5"]
    assert rows[1] == [f"'{leading}cell", "x", "0.5"]


def test_csv_formula_names_neutralized_in_all_five_csvs(tmp_path: Path) -> None:
    report, index = _hostile_report()
    export_report(report, tmp_path, include_row_ids=True, identity_index=index)

    all_cells: list[str] = []
    for name in _CSV_FILES:
        for row in read_csv(tmp_path / name):
            for cell in row:
                all_cells.append(cell)
                assert not cell or cell[0] not in _FORMULA_LEADING, (name, cell)
    # The hostile names survive, neutralized with a leading quote.
    for expected in ("'=2+5", "'@atac", "'-x", "'=evilfield", "'+batch"):
        assert expected in all_cells
    # Numeric cells are unchanged.
    matrix = read_csv(tmp_path / "pairwise_matrix.csv")
    assert matrix[1][1:] == ["2", "1", "1"]

    # report.json keeps the raw names verbatim.
    loaded = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert loaded["modalities"] == ["=2+5", "@atac", "-x"]
    assert loaded["metadata_audit"][0]["field"] == "=evilfield"
    assert {entry["strata_field"] for entry in loaded["batch_coverage"]} == {"+batch"}


def test_export_privacy_flag_mismatch_default_report_opt_in_export(
    tmp_path: Path,
) -> None:
    report, index = build(preset_mm_b())  # privacy flags false
    out = tmp_path / "out"
    with pytest.raises(ModalityMapError) as excinfo:
        export_report(report, out, include_row_ids=True, identity_index=index)
    assert excinfo.value.code == "MM_EXPORT_PRIVACY_FLAG_MISMATCH"
    assert not out.exists()


def test_export_privacy_flag_mismatch_opt_in_report_default_export(
    tmp_path: Path,
) -> None:
    report, _ = build(preset_mm_b(), include_row_ids=True)  # flags true
    out = tmp_path / "out"
    with pytest.raises(ModalityMapError) as excinfo:
        export_report(report, out)
    assert excinfo.value.code == "MM_EXPORT_PRIVACY_FLAG_MISMATCH"
    assert not out.exists()


def test_export_refuses_symlinked_bundle_member(tmp_path: Path) -> None:
    report, _ = build(preset_mm_b())
    victim = tmp_path / "victim.txt"
    victim.write_text("victim bytes", encoding="utf-8")
    out = tmp_path / "out"
    out.mkdir()
    os.symlink(victim, out / "report.json")
    with pytest.raises(ModalityMapError) as excinfo:
        export_report(report, out)
    assert excinfo.value.code == "MM_EXPORT_SYMLINK_REFUSED"
    assert "report.json" in str(excinfo.value)
    assert victim.read_text(encoding="utf-8") == "victim bytes"
    # Nothing else was written.
    assert {path.name for path in out.iterdir()} == {"report.json"}


def test_export_refuses_symlinked_observations_even_on_default_export(
    tmp_path: Path,
) -> None:
    report, _ = build(preset_mm_b())
    victim = tmp_path / "victim.txt"
    victim.write_text("victim bytes", encoding="utf-8")
    out = tmp_path / "out"
    out.mkdir()
    os.symlink(victim, out / "observations.csv")
    with pytest.raises(ModalityMapError) as excinfo:
        export_report(report, out)
    assert excinfo.value.code == "MM_EXPORT_SYMLINK_REFUSED"
    assert "observations.csv" in str(excinfo.value)
    assert victim.read_text(encoding="utf-8") == "victim bytes"
    assert {path.name for path in out.iterdir()} == {"observations.csv"}


def test_export_output_dir_symlink_to_file_refused_symlink_to_dir_ok(
    tmp_path: Path,
) -> None:
    report, _ = build(preset_mm_b())
    blocker = tmp_path / "blocker"
    blocker.write_text("not a directory", encoding="utf-8")
    link_to_file = tmp_path / "link-to-file"
    os.symlink(blocker, link_to_file)
    with pytest.raises(ModalityMapError) as excinfo:
        export_report(report, link_to_file)
    assert excinfo.value.code == "MM_EXPORT_OUTPUT_NOT_DIRECTORY"

    broken = tmp_path / "broken-link"
    os.symlink(tmp_path / "does-not-exist", broken)
    with pytest.raises(ModalityMapError) as excinfo:
        export_report(report, broken)
    assert excinfo.value.code == "MM_EXPORT_OUTPUT_NOT_DIRECTORY"

    real_dir = tmp_path / "real"
    real_dir.mkdir()
    link_to_dir = tmp_path / "link-to-dir"
    os.symlink(real_dir, link_to_dir)
    manifest = export_report(report, link_to_dir)
    assert {path.name for path in manifest.files} == DEFAULT_FILES
    assert {path.name for path in real_dir.iterdir()} == DEFAULT_FILES


def test_export_refuses_directory_bundle_member(tmp_path: Path) -> None:
    report, _ = build(preset_mm_b())
    out = tmp_path / "out"
    (out / "report.json").mkdir(parents=True)
    with pytest.raises(ModalityMapError) as excinfo:
        export_report(report, out)
    assert excinfo.value.code == "MM_EXPORT_TARGET_NOT_FILE"
    assert {path.name for path in out.iterdir()} == {"report.json"}


def _snapshot(directory: Path) -> dict[str, bytes]:
    return {
        path.name: path.read_bytes()
        for path in directory.iterdir()
        if path.is_file()
    }


def test_failed_write_leaves_no_partial_bundle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    report, _ = build(preset_mm_b())
    out = tmp_path / "out"
    real_write_bytes = Path.write_bytes
    calls = {"count": 0}

    def flaky_write_bytes(self: Path, data: bytes) -> int:
        calls["count"] += 1
        if calls["count"] == 3:
            raise OSError("simulated mid-write failure")
        return real_write_bytes(self, data)

    monkeypatch.setattr(Path, "write_bytes", flaky_write_bytes)
    with pytest.raises(OSError, match="simulated mid-write failure"):
        export_report(report, out)
    # No partial bundle and no staging directory left behind.
    assert list(out.iterdir()) == []


def test_failed_reexport_keeps_previous_bundle_intact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    report, index = build(preset_mm_b(), include_row_ids=True)
    export_report(report, tmp_path, include_row_ids=True, identity_index=index)
    before = _snapshot(tmp_path)
    assert "observations.csv" in before

    # A default re-export that fails mid-write must neither replace
    # bundle files nor remove the stale observations.csv.
    default_report, _ = build(preset_mm_b())
    default_report = {**default_report, "run_id": "MM-TEST-REPLACEMENT"}
    real_write_bytes = Path.write_bytes
    calls = {"count": 0}

    def flaky_write_bytes(self: Path, data: bytes) -> int:
        calls["count"] += 1
        if calls["count"] == 2:
            raise OSError("simulated mid-write failure")
        return real_write_bytes(self, data)

    monkeypatch.setattr(Path, "write_bytes", flaky_write_bytes)
    with pytest.raises(OSError, match="simulated mid-write failure"):
        export_report(default_report, tmp_path)
    assert _snapshot(tmp_path) == before
    assert {path.name for path in tmp_path.iterdir()} == set(before)


def test_failed_swap_rolls_back_previous_bundle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    report, _ = build(preset_mm_b())
    export_report(report, tmp_path)
    before = _snapshot(tmp_path)

    replacement = {**report, "run_id": "MM-TEST-REPLACEMENT"}
    real_replace = os.replace
    calls = {"count": 0}

    def flaky_replace(src: Any, dst: Any) -> None:
        calls["count"] += 1
        if calls["count"] == 2:
            raise OSError("simulated mid-swap failure")
        real_replace(src, dst)

    monkeypatch.setattr(export_module.os, "replace", flaky_replace)
    with pytest.raises(OSError, match="simulated mid-swap failure"):
        export_report(replacement, tmp_path)
    assert _snapshot(tmp_path) == before
    assert {path.name for path in tmp_path.iterdir()} == set(before)


def test_index_html_renders_strata_flag_and_raw_by_modality(
    tmp_path: Path,
) -> None:
    # R1 P2-02: ADR-002 strata_labels_included and raw_by_modality
    # must appear in index.html, with hostile strata labels escaped.
    hostile = '<script>alert("x")</script>'
    inputs = [
        ModalityInput(
            name="rna",
            source_path="synthetic://rna",
            obs_names=["c1", "c2", "c3"],
            obs=pd.DataFrame({"batch_id": [hostile, hostile, "b2"]}),
        ),
        ModalityInput(
            name="atac",
            source_path="synthetic://atac",
            obs_names=["c1", "c2"],
            obs=pd.DataFrame({"batch_id": ["b1", "b1"]}),
        ),
    ]
    config = RunConfig(
        modalities=("rna", "atac"),
        identity=IdentityConfig(
            source=IdentitySource.OBS_NAMES,
            fields_by_modality={"rna": ["obs_names"], "atac": ["obs_names"]},
            normalization=Normalization.EXACT,
            expectation=Expectation.MOSAIC,
        ),
        shared_field_map={},
        strata_field_map={"batch_id": {"rna": "batch_id", "atac": "batch_id"}},
        include_row_ids=False,
        run_id="MM-TEST-P2-02",
    )
    index = build_identity_keys(inputs, config.identity)
    pairing = analyze_pairing(index)
    metadata = audit_metadata(inputs, index, config.shared_field_map)
    coverage = compute_batch_coverage(inputs, index, pairing, config.strata_field_map)
    report = build_report(pairing, metadata, coverage, index, config)
    assert report["privacy"]["strata_labels_included"] is True
    assert report["counts"]["raw_by_modality"] == {"rna": 3, "atac": 2}

    export_report(report, tmp_path)
    document = (tmp_path / "index.html").read_text(encoding="utf-8")
    assert "strata_labels_included=true" in document
    assert "Raw rows" in document
    # Per-modality raw counts: rna 3 raw / 3 valid, atac 2 raw / 2 valid.
    assert "<td>rna</td><td>3</td><td>3</td>" in document
    assert "<td>atac</td><td>2</td><td>2</td>" in document
    # Hostile strata label is escaped, never raw markup.
    assert hostile not in document
    assert "&lt;script&gt;" in document


@pytest.mark.parametrize(
    "cell",
    [" =1+1", "\n=1+1", "\r\n+1", "\t@SUM(A1)", "  -2", "\n\n=cmd"],
)
def test_csv_neutralizes_whitespace_prefixed_formula_cells(cell: str) -> None:
    # R1 P3-04: leading whitespace must not smuggle a formula past.
    payload = _csv_bytes(["h"], [[cell]])
    rows = list(csv.reader(io.StringIO(payload.decode("utf-8"))))
    assert rows[1] == ["'" + cell]


@pytest.mark.parametrize("cell", [" plain", "\nhello", "a=b", "", "   "])
def test_csv_leaves_benign_whitespace_cells_alone(cell: str) -> None:
    payload = _csv_bytes(["h"], [[cell]])
    rows = list(csv.reader(io.StringIO(payload.decode("utf-8"))))
    assert rows[1] == [cell]


def test_export_refuses_index_with_mismatched_row_counts(
    tmp_path: Path,
) -> None:
    # R1 P3-04: same modalities but a different run's index (extra
    # row) must be refused before anything is written.
    report, _ = build(preset_mm_b(), include_row_ids=True)
    other_report, other_index = build(preset_mm_b(), include_row_ids=True)
    assert other_report["counts"] == report["counts"]
    shrunk = dataclasses.replace(
        other_index,
        raw_counts={
            name: count - 1 for name, count in other_index.raw_counts.items()
        },
        row_records=other_index.row_records[:-1],
    )
    out = tmp_path / "out"
    with pytest.raises(ModalityMapError) as excinfo:
        export_report(report, out, include_row_ids=True, identity_index=shrunk)
    assert excinfo.value.code == "MM_EXPORT_INDEX_ROW_COUNT_MISMATCH"
    assert not out.exists()
