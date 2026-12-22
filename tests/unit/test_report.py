"""T007 report builder tests: schema, orphan/diagnostics, privacy, gate."""

from __future__ import annotations

import copy
import dataclasses
import json
import math
from datetime import date, datetime
from pathlib import Path
from typing import Any

import pandas as pd  # type: ignore[import-untyped]
import pytest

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
    Normalization,
    RunConfig,
    SchemaError,
)
from modalitymap.report import build_report, load_schema, validate_report
from modalitymap.report.schema import REPORT_SCHEMA
from modalitymap.synthetic.generator import Scenario, generate_scenarios
from modalitymap.synthetic.presets import (
    fixed_example_7_2,
    preset_mm_a,
    preset_mm_b,
    preset_mm_d,
    preset_mm_e,
    preset_mm_f,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SCHEMA_PATH = REPO_ROOT / "schemas" / "modalitymap.report.v1.schema.json"


def pipeline(
    scenario: Scenario,
    *,
    expectation: Expectation | None = None,
    include_row_ids: bool = False,
) -> tuple[dict[str, Any], IdentityIndex]:
    inputs = [scenario.tables[m].to_modality_input() for m in scenario.modalities]
    config = scenario.run_config()
    if expectation is not None:
        config = dataclasses.replace(
            config,
            identity=dataclasses.replace(config.identity, expectation=expectation),
        )
    if include_row_ids:
        config = dataclasses.replace(config, include_row_ids=True)
    index = build_identity_keys(inputs, config.identity)
    pairing = analyze_pairing(index)
    metadata = audit_metadata(inputs, index, config.shared_field_map)
    coverage = compute_batch_coverage(inputs, index, pairing, config.strata_field_map)
    return build_report(pairing, metadata, coverage, index, config), index


def custom_report(
    inputs: list[ModalityInput],
    *,
    shared_field_map: dict[str, dict[str, str]] | None = None,
    strata_field_map: dict[str, dict[str, str]] | None = None,
    include_row_ids: bool = False,
    fields_by_modality: dict[str, list[str]] | None = None,
) -> dict[str, Any]:
    modalities = tuple(modality_input.name for modality_input in inputs)
    config = RunConfig(
        modalities=modalities,
        identity=IdentityConfig(
            source=IdentitySource.OBS_NAMES,
            fields_by_modality=fields_by_modality
            or {m: ["obs_names"] for m in modalities},
            normalization=Normalization.EXACT,
            expectation=Expectation.MOSAIC,
        ),
        shared_field_map=shared_field_map or {},
        strata_field_map=strata_field_map or {},
        include_row_ids=include_row_ids,
        run_id="MM-TEST-CUSTOM",
    )
    index = build_identity_keys(inputs, config.identity)
    pairing = analyze_pairing(index)
    metadata = audit_metadata(inputs, index, config.shared_field_map)
    coverage = compute_batch_coverage(inputs, index, pairing, config.strata_field_map)
    return build_report(pairing, metadata, coverage, index, config)


def test_fixed_example_7_2_report_validates_with_book_counts() -> None:
    report, _ = pipeline(fixed_example_7_2())
    validate_report(report)
    assert report["schema"] == "modalitymap.report/v1"
    assert report["project"] == "P060"
    assert report["counts"] == {
        "raw_observations": 10,
        "unique_valid_identities": 5,
        "union": 5,
        "all_modalities_intersection": 1,
        "complete": 1,
        "partial_paired": 3,
        "modality_only": 1,
        "duplicate_ambiguous_keys": 0,
        "missing_identity_rows": 0,
        "orphan_expected": 0,
        # ADR-002 per-modality counts (book section 7.2 raw/valid).
        "raw_by_modality": {"rna": 4, "atac": 3, "protein": 3},
        "valid_by_modality": {"rna": 4, "atac": 3, "protein": 3},
    }
    assert report["pairwise_overlap"] == {
        "rna|atac": 2,
        "rna|protein": 3,
        "atac|protein": 1,
    }
    assert report["pairwise_coverage"]["protein->rna"] == 1.0
    assert report["complete_coverage"]["rna"] == 0.25
    assert report["retention_preview"] == {
        "intersection_retained": 1,
        "union_retained": 5,
        "intersection_retention": 0.2,
    }
    assert report["identity"]["scope_fields"] == ["sample_id"]
    assert report["row_accounting"] == {
        "input_rows": 10,
        "classified_rows": 10,
        "unaccounted_rows": 0,
    }
    assert report["identity_diagnostics"] == {
        "type_family_mismatches": [],
        "duplicate_ambiguous": {"keys": 0, "rows": 0},
        "missing_identity": {"rows": 0},
    }


def test_mm_a_and_mm_b_reports_validate() -> None:
    report_a, _ = pipeline(preset_mm_a())
    validate_report(report_a)
    assert report_a["counts"]["complete"] == 6
    assert report_a["counts"]["orphan_expected"] == 0

    report_b, _ = pipeline(preset_mm_b())
    validate_report(report_b)
    assert report_b["counts"]["union"] == 8
    assert report_b["counts"]["complete"] == 2
    assert report_b["counts"]["partial_paired"] == 3
    assert report_b["counts"]["modality_only"] == 3


def test_orphan_expected_depends_on_expectation_only() -> None:
    scenario = preset_mm_b()
    fully, _ = pipeline(scenario, expectation=Expectation.FULLY_PAIRED)
    mosaic, _ = pipeline(scenario, expectation=Expectation.MOSAIC)
    # partial (3) + modality-only (3) are orphans only when fully paired.
    assert fully["counts"]["orphan_expected"] == 6
    assert mosaic["counts"]["orphan_expected"] == 0
    assert [p["orphan_expected"] for p in fully["membership_patterns"]] == [
        False,
        True,
        True,
        True,
        True,
        True,
        True,
    ]
    assert not any(p["orphan_expected"] for p in mosaic["membership_patterns"])
    # Interpretation only: every other count is identical.
    for key, value in mosaic["counts"].items():
        if key != "orphan_expected":
            assert fully["counts"][key] == value
    assert fully["pairwise_overlap"] == mosaic["pairwise_overlap"]


def _secret_inputs() -> list[ModalityInput]:
    def make(name: str, donors: list[str]) -> ModalityInput:
        return ModalityInput(
            name=name,
            source_path=f"synthetic://{name}",
            obs_names=["CELL-SECRET-001", "CELL-SECRET-002"],
            obs=pd.DataFrame(
                {
                    "sample_id": ["SAMPLE-SECRET-1", "SAMPLE-SECRET-1"],
                    "batch_id": ["BATCH-A", "BATCH-A"],
                    "donor_id": donors,
                }
            ),
        )

    return [
        make("rna", ["DONOR-SECRET-A", "DONOR-SECRET-B"]),
        make("atac", ["DONOR-SECRET-X", "DONOR-SECRET-B"]),
    ]


_SECRET_MAPS: dict[str, dict[str, dict[str, str]]] = {
    "shared": {
        "sample_id": {"rna": "sample_id", "atac": "sample_id"},
        "donor_id": {"rna": "donor_id", "atac": "donor_id"},
    },
    "strata": {"batch_id": {"rna": "batch_id", "atac": "batch_id"}},
}


def test_default_report_contains_no_raw_ids_or_metadata_values() -> None:
    report = custom_report(
        _secret_inputs(),
        shared_field_map=_SECRET_MAPS["shared"],
        strata_field_map=_SECRET_MAPS["strata"],
    )
    text = json.dumps(report, sort_keys=True)
    for secret in ("CELL-SECRET", "DONOR-SECRET", "SAMPLE-SECRET"):
        assert secret not in text
    assert report["privacy"] == {
        "raw_ids_included": False,
        "raw_metadata_values_included": False,
        # ADR-002: batch strata labels are in the default report and
        # the flag must say so.
        "strata_labels_included": True,
    }
    donor = next(e for e in report["metadata_audit"] if e["field"] == "donor_id")
    assert donor["value_conflict_count"] == 1
    assert "conflict_examples" not in donor


def test_include_row_ids_includes_conflict_examples_and_sets_privacy() -> None:
    report = custom_report(
        _secret_inputs(),
        shared_field_map=_SECRET_MAPS["shared"],
        strata_field_map=_SECRET_MAPS["strata"],
        include_row_ids=True,
    )
    assert report["privacy"] == {
        "raw_ids_included": True,
        "raw_metadata_values_included": True,
        "strata_labels_included": True,
    }
    donor = next(e for e in report["metadata_audit"] if e["field"] == "donor_id")
    assert donor["conflict_examples"] == [
        {"values_by_modality": {"rna": "'DONOR-SECRET-A'", "atac": "'DONOR-SECRET-X'"}}
    ]
    # Even opted in, the aggregate report itself carries no cell IDs.
    assert "CELL-SECRET" not in json.dumps(report)


def test_metadata_drift_flag_and_conflict_counts() -> None:
    report, _ = pipeline(preset_mm_f())
    by_field = {entry["field"]: entry for entry in report["metadata_audit"]}
    assert by_field["batch_id"]["family_drift"] is True
    assert by_field["batch_id"]["value_conflict_count"] == 4
    assert by_field["donor_id"]["family_drift"] is False
    assert by_field["donor_id"]["value_conflict_count"] == 1
    assert by_field["donor_id"]["missingness_difference_count"] == 1
    assert any("drift" in note for note in report["limitations"])


def test_limitations_always_carry_mandatory_notices() -> None:
    for scenario in (preset_mm_a(), preset_mm_b(), preset_mm_f()):
        report, _ = pipeline(scenario)
        joined = "\n".join(report["limitations"])
        assert "not a model-registration validation" in joined
        assert "does not establish biological identity" in joined


def test_build_is_deterministic() -> None:
    first, _ = pipeline(preset_mm_b(), expectation=Expectation.FULLY_PAIRED)
    second, _ = pipeline(preset_mm_b(), expectation=Expectation.FULLY_PAIRED)
    assert first == second
    assert json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)


def test_embedded_schema_matches_schema_file() -> None:
    file_schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    assert REPORT_SCHEMA == file_schema
    assert load_schema() == file_schema
    assert load_schema() is not REPORT_SCHEMA


def test_validate_report_rejects_removed_required_field() -> None:
    report, _ = pipeline(preset_mm_b())
    del report["counts"]
    with pytest.raises(SchemaError) as excinfo:
        validate_report(report)
    assert excinfo.value.code == "MM_SCHEMA_VALIDATION"
    assert "counts" in str(excinfo.value)


def test_validate_report_rejects_nan_and_infinity() -> None:
    report, _ = pipeline(preset_mm_b())
    report["complete_coverage"]["rna"] = math.nan
    with pytest.raises(SchemaError) as excinfo:
        validate_report(report)
    assert excinfo.value.code == "MM_SCHEMA_NON_FINITE"
    assert "complete_coverage.rna" in str(excinfo.value)

    report, _ = pipeline(preset_mm_b())
    report["pairwise_coverage"]["rna->atac"] = math.inf
    with pytest.raises(SchemaError) as excinfo:
        validate_report(report)
    assert excinfo.value.code == "MM_SCHEMA_NON_FINITE"


def test_identity_diagnostics_type_family_mismatch() -> None:
    inputs = [
        ModalityInput(
            name="rna",
            source_path="synthetic://rna",
            obs_names=[1, 2],
            obs=pd.DataFrame({"batch_id": ["b1", "b1"]}),
        ),
        ModalityInput(
            name="atac",
            source_path="synthetic://atac",
            obs_names=["1", "2"],
            obs=pd.DataFrame({"batch_id": ["b1", "b1"]}),
        ),
    ]
    report = custom_report(inputs)
    # Strictly typed keys: integer 1 never pairs with string "1".
    assert report["counts"]["union"] == 4
    assert report["counts"]["all_modalities_intersection"] == 0
    mismatches = report["identity_diagnostics"]["type_family_mismatches"]
    assert mismatches == [
        {
            "field": "obs_names",
            "families_by_modality": {"rna": ["integer"], "atac": ["string"]},
        }
    ]
    assert any("type-family" in note for note in report["limitations"])
    assert any("not coerced" in line for line in report["diagnostics"])


def test_identity_diagnostics_duplicate_and_missing_aggregates() -> None:
    report_d, _ = pipeline(preset_mm_d())
    assert report_d["identity_diagnostics"]["duplicate_ambiguous"] == {
        "keys": 2,
        "rows": 4,
    }
    assert report_d["identity_diagnostics"]["missing_identity"] == {"rows": 0}

    report_e, _ = pipeline(preset_mm_e())
    assert report_e["identity_diagnostics"]["missing_identity"] == {"rows": 5}
    assert report_e["identity_diagnostics"]["duplicate_ambiguous"] == {
        "keys": 0,
        "rows": 0,
    }


def test_zero_denominator_coverages_are_null_not_nan() -> None:
    inputs = [
        ModalityInput(
            name=name,
            source_path=f"synthetic://{name}",
            obs_names=[""],
            obs=pd.DataFrame({"batch_id": ["b1"]}),
        )
        for name in ("rna", "atac")
    ]
    report = custom_report(
        inputs, strata_field_map={"batch_id": {"rna": "batch_id", "atac": "batch_id"}}
    )
    validate_report(report)
    assert report["counts"]["union"] == 0
    assert report["retention_preview"]["intersection_retention"] is None
    assert report["complete_coverage"] == {"rna": None, "atac": None}
    assert report["pairwise_coverage"] == {"rna->atac": None, "atac->rna": None}
    assert "NaN" not in json.dumps(report)


@pytest.fixture(scope="module")
def scenarios_1000() -> list[Scenario]:
    return generate_scenarios(1000, 20261129)


def test_1000_scenarios_reports_valid_and_match_truth(
    scenarios_1000: list[Scenario],
) -> None:
    """T007 gate: every scenario report schema-valid, counts == truth."""
    assert len(scenarios_1000) == 1000
    for scenario in scenarios_1000:
        report, _ = pipeline(scenario)
        validate_report(report)
        truth = scenario.truth
        counts = report["counts"]
        assert counts["raw_observations"] == truth.raw_observations, scenario.scenario_id
        assert counts["union"] == truth.union, scenario.scenario_id
        assert counts["unique_valid_identities"] == truth.union, scenario.scenario_id
        assert (
            counts["all_modalities_intersection"] == truth.intersection
        ), scenario.scenario_id
        assert counts["complete"] == truth.complete, scenario.scenario_id
        assert counts["partial_paired"] == truth.partial_paired, scenario.scenario_id
        assert counts["modality_only"] == truth.modality_only, scenario.scenario_id
        assert (
            counts["duplicate_ambiguous_keys"] == truth.duplicate_ambiguous_keys
        ), scenario.scenario_id
        assert (
            counts["missing_identity_rows"] == truth.missing_identity_rows
        ), scenario.scenario_id
        assert report["pairwise_overlap"] == truth.pairwise_overlap, scenario.scenario_id
        assert report["row_accounting"]["unaccounted_rows"] == 0, scenario.scenario_id
        assert (
            report["row_accounting"]["input_rows"] == truth.row_accounting["input_rows"]
        ), scenario.scenario_id
        # Orphan interpretation consistent with the scenario expectation.
        if scenario.identity_config.expectation is Expectation.FULLY_PAIRED:
            expected_orphan = truth.partial_paired + truth.modality_only
        else:
            expected_orphan = 0
        assert counts["orphan_expected"] == expected_orphan, scenario.scenario_id
        flagged = sum(
            pattern["count"]
            for pattern in report["membership_patterns"]
            if pattern["orphan_expected"]
        )
        assert flagged == expected_orphan, scenario.scenario_id
        diagnostics = report["identity_diagnostics"]
        assert (
            diagnostics["duplicate_ambiguous"]["keys"]
            == truth.duplicate_ambiguous_keys
        ), scenario.scenario_id
        assert (
            diagnostics["missing_identity"]["rows"] == truth.missing_identity_rows
        ), scenario.scenario_id



# ---------------------------------------------------------------------------
# FIX-P060-06 / ADR-002: semantic validation tamper regressions (T011
# P2-01, P2-10 flag, P3-01, P3-02). Each tampered invariant class must
# be rejected with its stable MM_REPORT_* code; the untampered report
# validates.
# ---------------------------------------------------------------------------


def _tamper_base() -> dict[str, Any]:
    report, _ = pipeline(preset_mm_b())
    return copy.deepcopy(report)


def _assert_rejected(report: dict[str, Any], code: str) -> None:
    with pytest.raises(SchemaError) as excinfo:
        validate_report(report)
    assert excinfo.value.code == code or code in str(excinfo.value)


def test_semantic_untampered_report_validates() -> None:
    validate_report(_tamper_base())


def test_semantic_rejects_inflated_union() -> None:
    report = _tamper_base()
    report["counts"]["union"] = 99999
    _assert_rejected(report, "MM_REPORT_COUNTS_INCONSISTENT")


def test_semantic_rejects_unaccounted_rows() -> None:
    report = _tamper_base()
    report["row_accounting"]["unaccounted_rows"] = 5
    report["row_accounting"]["classified_rows"] -= 5
    _assert_rejected(report, "MM_REPORT_ROW_ACCOUNTING_INCONSISTENT")


def test_semantic_rejects_privacy_contradiction_examples_under_false_flag() -> None:
    report = custom_report(
        _secret_inputs(),
        shared_field_map=_SECRET_MAPS["shared"],
        strata_field_map=_SECRET_MAPS["strata"],
    )
    assert report["privacy"]["raw_metadata_values_included"] is False
    donor = next(e for e in report["metadata_audit"] if e["field"] == "donor_id")
    donor["conflict_examples"] = [
        {"values_by_modality": {"rna": "'DONOR-SECRET-A'"}}
    ]
    _assert_rejected(report, "MM_REPORT_PRIVACY_INCONSISTENT")


def test_semantic_rejects_privacy_contradiction_true_flag_without_examples() -> None:
    report = custom_report(
        _secret_inputs(),
        shared_field_map=_SECRET_MAPS["shared"],
        strata_field_map=_SECRET_MAPS["strata"],
        include_row_ids=True,
    )
    for entry in report["metadata_audit"]:
        del entry["conflict_examples"]
    _assert_rejected(report, "MM_REPORT_PRIVACY_INCONSISTENT")


def test_semantic_rejects_strata_flag_both_ways() -> None:
    report = _tamper_base()
    assert report["batch_coverage"]
    assert report["privacy"]["strata_labels_included"] is True
    report["privacy"]["strata_labels_included"] = False
    _assert_rejected(report, "MM_REPORT_PRIVACY_INCONSISTENT")

    report = _tamper_base()
    report["batch_coverage"] = []
    _assert_rejected(report, "MM_REPORT_PRIVACY_INCONSISTENT")


def test_semantic_rejects_unknown_modality() -> None:
    report = _tamper_base()
    report["complete_coverage"]["bogus"] = 0.5
    _assert_rejected(report, "MM_REPORT_UNKNOWN_MODALITY")

    report = _tamper_base()
    report["batch_coverage"][0]["modality"] = "bogus"
    _assert_rejected(report, "MM_REPORT_UNKNOWN_MODALITY")

    report = _tamper_base()
    report["metadata_audit"][0]["missing_fractions"]["bogus"] = 0.0
    _assert_rejected(report, "MM_REPORT_UNKNOWN_MODALITY")


@pytest.mark.parametrize(
    "section", ["overlap_graph", "diagnostics"]
)
def test_schema_rejects_deleted_required_section(section: str) -> None:
    report = _tamper_base()
    del report[section]
    _assert_rejected(report, "MM_SCHEMA_VALIDATION")


def test_schema_rejects_deleted_fields_by_modality() -> None:
    report = _tamper_base()
    del report["identity"]["fields_by_modality"]
    _assert_rejected(report, "MM_SCHEMA_VALIDATION")


def test_semantic_rejects_missing_limitation_notice() -> None:
    report = _tamper_base()
    report["limitations"] = ["all good, model-ready"]
    _assert_rejected(report, "MM_REPORT_LIMITATION_MISSING")


def test_semantic_rejects_valid_above_raw_and_bad_retention() -> None:
    report = _tamper_base()
    report["counts"]["valid_by_modality"]["rna"] = (
        report["counts"]["raw_by_modality"]["rna"] + 1
    )
    _assert_rejected(report, "MM_REPORT_COUNTS_INCONSISTENT")

    report = _tamper_base()
    report["retention_preview"]["intersection_retention"] = 0.99
    _assert_rejected(report, "MM_REPORT_COUNTS_INCONSISTENT")


def test_missing_fraction_null_on_zero_raw_rows() -> None:
    # P3-01: an empty modality's missing fraction is undefined (null),
    # not a misleading 0.0; a modality with rows keeps its fraction.
    inputs = [
        ModalityInput(
            name="rna",
            source_path="synthetic://rna",
            obs_names=["c1", "c2"],
            obs=pd.DataFrame({"donor_id": ["d1", None]}),
        ),
        ModalityInput(
            name="atac",
            source_path="synthetic://atac",
            obs_names=[],
            obs=pd.DataFrame({"donor_id": pd.Series([], dtype=object)}),
        ),
    ]
    report = custom_report(
        inputs,
        shared_field_map={"donor_id": {"rna": "donor_id", "atac": "donor_id"}},
    )
    validate_report(report)
    donor = report["metadata_audit"][0]
    assert donor["missing_fractions"] == {"rna": 0.5, "atac": None}
    assert report["counts"]["raw_by_modality"] == {"rna": 2, "atac": 0}
    assert report["counts"]["valid_by_modality"] == {"rna": 2, "atac": 0}
    assert report["privacy"]["strata_labels_included"] is False

    # Tampering the null back to 0.0 is a semantic violation.
    donor["missing_fractions"]["atac"] = 0.0
    _assert_rejected(report, "MM_REPORT_COUNTS_INCONSISTENT")


# ---------------------------------------------------------------------------
# FIX-P060-07: identity-scope diagnostic (P2-15) and no-valid-identities
# diagnostic (P3-06)
# ---------------------------------------------------------------------------


def _duplicate_barcode_inputs() -> list[ModalityInput]:
    # BC1 reused across samples s1/s2 in both modalities: without a
    # scope field every BC1 row collapses duplicate-ambiguous.
    return [
        ModalityInput(
            name=name,
            source_path=f"synthetic://{name}",
            obs_names=["BC1", "BC1"],
            obs=pd.DataFrame({"sample_id": ["s1", "s2"]}),
        )
        for name in ("rna", "atac")
    ]


def test_scope_diagnostic_when_duplicates_and_no_scope_field() -> None:
    report = custom_report(_duplicate_barcode_inputs())
    assert report["counts"]["duplicate_ambiguous_keys"] == 2
    assert report["identity"]["scope_fields"] == []
    scope_lines = [
        line
        for line in report["diagnostics"]
        if "MM_DIAGNOSTIC_IDENTITY_SCOPE" in line
    ]
    assert len(scope_lines) == 1
    assert "scope" in scope_lines[0]
    assert "sample_id" in scope_lines[0]


def test_scope_diagnostic_absent_when_scope_configured() -> None:
    report = custom_report(
        _duplicate_barcode_inputs(),
        fields_by_modality={
            "rna": ["sample_id", "obs_names"],
            "atac": ["sample_id", "obs_names"],
        },
    )
    # Scoped keys resolve per sample: no duplicates, both pair.
    assert report["counts"]["duplicate_ambiguous_keys"] == 0
    assert report["counts"]["union"] == 2
    assert not any(
        "MM_DIAGNOSTIC_IDENTITY_SCOPE" in line
        for line in report["diagnostics"]
    )


def test_scope_diagnostic_absent_without_duplicates() -> None:
    inputs = [
        ModalityInput(
            name=name,
            source_path=f"synthetic://{name}",
            obs_names=["c1", "c2"],
            obs=pd.DataFrame({"sample_id": ["s1", "s1"]}),
        )
        for name in ("rna", "atac")
    ]
    report = custom_report(inputs)
    assert report["counts"]["duplicate_ambiguous_keys"] == 0
    assert not any(
        "MM_DIAGNOSTIC_IDENTITY_SCOPE" in line
        for line in report["diagnostics"]
    )


def test_no_valid_identities_diagnostic_names_modality() -> None:
    inputs = [
        ModalityInput(
            name="rna",
            source_path="synthetic://rna",
            obs_names=["c1", "c2"],
            obs=pd.DataFrame({"batch_id": ["b1", "b1"]}),
        ),
        ModalityInput(
            name="atac",
            source_path="synthetic://atac",
            obs_names=["", ""],
            obs=pd.DataFrame({"batch_id": ["b1", "b1"]}),
        ),
    ]
    report = custom_report(inputs)
    assert report["counts"]["valid_by_modality"] == {"rna": 2, "atac": 0}
    lines = [
        line
        for line in report["diagnostics"]
        if "MM_DIAGNOSTIC_NO_VALID_IDENTITIES" in line
    ]
    assert len(lines) == 1
    assert "'atac'" in lines[0]
    assert "no valid identities" in lines[0]


def test_no_valid_identities_diagnostic_absent_when_all_valid() -> None:
    report, _ = pipeline(preset_mm_a())
    assert not any(
        "MM_DIAGNOSTIC_NO_VALID_IDENTITIES" in line
        for line in report["diagnostics"]
    )


def test_subtype_mismatch_diagnostic_in_report() -> None:
    # R1 P3-05(b): date vs datetime shares the DATETIME family; the
    # report must still name the subtype disagreement (schema shape
    # unchanged: families stay within the frozen enum).
    inputs = [
        ModalityInput(
            name="rna",
            source_path="synthetic://rna",
            obs_names=[date(2024, 1, 1)],
            obs=pd.DataFrame(index=[0]),
        ),
        ModalityInput(
            name="atac",
            source_path="synthetic://atac",
            obs_names=[datetime(2024, 1, 1)],
            obs=pd.DataFrame(index=[0]),
        ),
    ]
    report = custom_report(inputs)
    validate_report(report)
    mismatches = report["identity_diagnostics"]["type_family_mismatches"]
    assert mismatches == [
        {
            "field": "obs_names",
            "families_by_modality": {"rna": ["datetime"], "atac": ["datetime"]},
        }
    ]
    assert any(
        "subtypes" in line and "date" in line and "datetime" in line
        for line in report["diagnostics"]
    )


def test_semantic_rejects_row_partition_gap() -> None:
    # R1 P3-02: rows must partition exactly; a report whose raw total
    # exceeds valid+duplicate+missing (rows vanishing) is rejected,
    # where the old "<=" conservation check let it through.
    inputs = [
        ModalityInput(
            name="rna",
            source_path="synthetic://rna",
            obs_names=["c1", "c2"],
            obs=pd.DataFrame(index=[0, 1]),
        ),
        ModalityInput(
            name="atac",
            source_path="synthetic://atac",
            obs_names=["c1", "c2"],
            obs=pd.DataFrame(index=[0, 1]),
        ),
    ]
    report = custom_report(inputs)
    validate_report(report)
    report["counts"]["raw_by_modality"]["rna"] += 1
    report["counts"]["raw_observations"] += 1
    report["row_accounting"]["input_rows"] += 1
    report["row_accounting"]["classified_rows"] += 1
    with pytest.raises(SchemaError) as excinfo:
        validate_report(report)
    assert "MM_REPORT_COUNTS_INCONSISTENT" in str(excinfo.value)
    assert "partition exactly" in str(excinfo.value)


def test_semantic_rejects_duplicate_batch_coverage_row() -> None:
    # R1 P3-02: duplicate (modality, strata_field, strata_value) rows.
    report = _tamper_base()
    assert report["batch_coverage"]
    report["batch_coverage"].append(copy.deepcopy(report["batch_coverage"][0]))
    with pytest.raises(SchemaError) as excinfo:
        validate_report(report)
    assert "duplicate batch_coverage row" in str(excinfo.value)
