"""Formal Q01/Q02/Q03 gate: 1,000 fixed-seed scenarios (P060, T010).

For every ``generate_scenarios(1000, 20261129)`` scenario the full
production pipeline (identity -> pairing -> metadata -> coverage ->
build_report) is checked three ways in a single pass:

* against the independent oracle in ``tests/oracle/reference_pairing.py``
  (identity index, pairing result and metadata audit must be exactly
  equal dataclasses);
* against the generator's by-construction truth manifest (counts,
  pairwise overlaps, membership patterns, metadata conflicts /
  missingness / type families, diagnostics, row accounting);
* for report schema validity (``modalitymap.report/v1``; build_report
  validates internally and the report is re-validated here with a
  precompiled validator) and ``row_accounting.unaccounted == 0``.

Detection quality (Q02) is reported as confusion matrices for
duplicate-row, missing-row, identity type-family mismatch, metadata
value-conflict and metadata family-drift detection. Duplicate/missing
labels are per raw row against the oracle's row records (the truth
manifest carries only aggregate counts, which are asserted separately
against the same totals); mismatch/conflict/drift labels are per
(scenario, field) against the truth manifest / oracle mismatch set.
Precision and recall must both be exactly 1.0 -- within the synthetic
definition scope only (project book section 8.1): exact/trim identity
truth and injected faults, not biological identity accuracy.

Mismatches are collected (first 50 kept) instead of aborting at the
first scenario, so a failure names every affected family; the gate
test then asserts the collection is empty. Nothing is asserted away:
a production defect fails this gate and becomes a FIX card.

The summary dict built here is the structure committed as
``evidence/scenarios_1000_summary.json``; the gate test prints it as
one ``EVIDENCE_SUMMARY_JSON {...}`` line so the evidence artifact can
be captured from an actual run (``pytest -s``) instead of being
hand-assembled.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import platform
import sys
from collections import Counter
from pathlib import Path
from types import ModuleType
from typing import Any

import jsonschema
import pytest

from modalitymap.config import MAIN_SEED
from modalitymap.core.coverage import compute_batch_coverage
from modalitymap.core.identity import build_identity_keys
from modalitymap.core.metadata import audit_metadata, has_family_drift
from modalitymap.core.pairing import analyze_pairing
from modalitymap.core.types import Expectation, RowStatus
from modalitymap.report.build import build_report
from modalitymap.report.schema import load_schema
from modalitymap.synthetic.generator import (
    FAMILY_COUNTS,
    Scenario,
    generate_scenarios,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
ORACLE_PATH = REPO_ROOT / "tests" / "oracle" / "reference_pairing.py"
GENERATE_SCRIPT = REPO_ROOT / "scripts" / "generate_scenarios.py"

# Plan section 8.1 family distribution, restated literally so a drift
# in the generator's FAMILY_COUNTS cannot silently move the gate.
EXPECTED_FAMILY_COUNTS = {
    "fully_paired": 150,
    "mosaic": 200,
    "modality_only": 100,
    "duplicate": 120,
    "missing_empty": 100,
    "barcode_reused": 100,
    "dtype_drift": 80,
    "value_conflict": 80,
    "trim_collision": 40,
    "mixed_adversarial": 30,
}

_MAX_KEPT_FAILURES = 50


def _load_module(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


oracle = _load_module("reference_pairing", ORACLE_PATH)
# Reuse the manifest builder so the evidence digest is, by
# construction, the same aggregate digest the CLI script writes.
generate_script = _load_module("generate_scenarios_script", GENERATE_SCRIPT)


class _Confusion:
    """TP/FP/FN/TN accumulator with exact precision/recall."""

    def __init__(self) -> None:
        self.tp = 0
        self.fp = 0
        self.fn = 0
        self.tn = 0

    def add(self, predicted: bool, actual: bool) -> None:
        if predicted and actual:
            self.tp += 1
        elif predicted:
            self.fp += 1
        elif actual:
            self.fn += 1
        else:
            self.tn += 1

    def summary(self, unit: str) -> dict[str, Any]:
        precision = self.tp / (self.tp + self.fp) if self.tp + self.fp else 1.0
        recall = self.tp / (self.tp + self.fn) if self.tp + self.fn else 1.0
        return {
            "unit": unit,
            "tp": self.tp,
            "fp": self.fp,
            "fn": self.fn,
            "tn": self.tn,
            "precision": precision,
            "recall": recall,
        }


def _environment() -> dict[str, Any]:
    lock = REPO_ROOT / "uv.lock"
    try:
        ram_total: int | None = os.sysconf("SC_PHYS_PAGES") * os.sysconf(
            "SC_PAGE_SIZE"
        )
    except (AttributeError, OSError, ValueError):
        ram_total = None
    return {
        "cpu_count": os.cpu_count(),
        "ram_total_bytes": ram_total,
        "os": platform.platform(),
        "machine": platform.machine(),
        "python_version": platform.python_version(),
        "uv_lock_sha256": (
            hashlib.sha256(lock.read_bytes()).hexdigest()
            if lock.is_file()
            else None
        ),
    }


def _check_scenario(
    scenario: Scenario,
    validator: jsonschema.Draft202012Validator,
    confusion: dict[str, _Confusion],
    totals: Counter[str],
) -> list[str]:
    """Run one scenario through production + oracle; return mismatches."""
    label = f"{scenario.scenario_id} ({scenario.family})"
    failures: list[str] = []

    def check(condition: bool, what: str) -> None:
        if not condition:
            failures.append(f"{label}: {what}")

    inputs = [scenario.tables[m].to_modality_input() for m in scenario.modalities]
    config = scenario.run_config()
    index = build_identity_keys(inputs, config.identity)
    pairing = analyze_pairing(index)
    metadata = audit_metadata(inputs, index, config.shared_field_map)
    coverage = compute_batch_coverage(
        inputs, index, pairing, config.strata_field_map
    )
    report = build_report(pairing, metadata, coverage, index, config)

    oracle_index = oracle.reference_identity_index(inputs, config.identity)
    oracle_pairing = oracle.reference_pairing(oracle_index)
    oracle_metadata = oracle.reference_metadata(
        inputs, oracle_index, config.shared_field_map
    )

    # Q01: exact oracle parity on identity / pairing / metadata.
    check(index == oracle_index, "identity index != oracle")
    check(pairing == oracle_pairing, "pairing result != oracle")
    check(metadata == oracle_metadata, "metadata audit != oracle")

    truth = scenario.truth
    # Generator truth: counts, pairwise, patterns, accounting (Q03).
    check(pairing.raw_counts == truth.modality_raw_counts, "raw counts != truth")
    check(
        pairing.modality_counts == truth.modality_valid_counts,
        "valid counts != truth",
    )
    check(pairing.union_count == truth.union, "union != truth")
    check(pairing.intersection_count == truth.intersection, "intersection != truth")
    check(pairing.complete_count == truth.complete, "complete != truth")
    check(
        pairing.partial_paired_count == truth.partial_paired,
        "partial_paired != truth",
    )
    check(
        pairing.modality_only_count == truth.modality_only,
        "modality_only != truth",
    )
    check(
        pairing.duplicate_ambiguous_keys == truth.duplicate_ambiguous_keys,
        "duplicate_ambiguous_keys != truth",
    )
    check(
        pairing.missing_identity_rows == truth.missing_identity_rows,
        "missing_identity_rows != truth",
    )
    check(pairing.pairwise_overlap == truth.pairwise_overlap, "pairwise != truth")
    patterns = {
        "+".join(pattern.modalities): pattern.count
        for pattern in pairing.membership_patterns
    }
    check(patterns == truth.membership_patterns, "membership patterns != truth")
    check(
        pairing.row_accounting.input_rows == truth.row_accounting["input_rows"],
        "row_accounting.input_rows != truth",
    )
    check(
        pairing.row_accounting.classified_rows
        == truth.row_accounting["classified_rows"],
        "row_accounting.classified_rows != truth",
    )
    check(pairing.row_accounting.unaccounted_rows == 0, "unaccounted_rows != 0")
    check(
        pairing.row_accounting.input_rows
        == pairing.row_accounting.classified_rows,
        "input_rows != classified_rows",
    )

    # Metadata truth (Q09): conflicts, missingness, families, missing.
    for audit in metadata.fields:
        field = audit.logical_field
        check(
            audit.value_conflict_count == truth.metadata_value_conflicts[field],
            f"metadata[{field}] value conflicts != truth",
        )
        check(
            audit.missingness_difference_count
            == truth.metadata_missingness_differences[field],
            f"metadata[{field}] missingness differences != truth",
        )
        families = {
            modality: tuple(family.value for family in fams)
            for modality, fams in audit.type_families_by_modality.items()
        }
        check(
            families == truth.metadata_type_families[field],
            f"metadata[{field}] type families != truth",
        )
        check(
            audit.missing_counts == truth.metadata_missing_counts[field],
            f"metadata[{field}] missing counts != truth",
        )

    # Coverage sanity: strata buckets conserve raw and valid rows.
    for modality in scenario.modalities:
        entries = [e for e in coverage.entries if e.modality == modality]
        check(
            sum(e.raw_rows for e in entries) == truth.modality_raw_counts[modality],
            f"coverage[{modality}] raw rows do not sum to truth",
        )
        check(
            sum(e.valid_identities for e in entries)
            == truth.modality_valid_counts[modality],
            f"coverage[{modality}] valid identities do not sum to truth",
        )
        check(
            all(
                e.complete_identities <= e.paired_identities <= e.valid_identities
                for e in entries
            ),
            f"coverage[{modality}] complete/paired ordering violated",
        )

    # Report: schema-valid, counts/pairwise/patterns/accounting and
    # diagnostics all equal truth; orphan interpretation by expectation.
    schema_errors = list(validator.iter_errors(report))
    check(not schema_errors, f"report schema-invalid: {schema_errors[:1]}")
    counts = report["counts"]
    check(counts["raw_observations"] == truth.raw_observations, "report raw")
    check(counts["union"] == truth.union, "report union")
    check(counts["unique_valid_identities"] == truth.union, "report unique valid")
    check(
        counts["all_modalities_intersection"] == truth.intersection,
        "report intersection",
    )
    check(counts["complete"] == truth.complete, "report complete")
    check(counts["partial_paired"] == truth.partial_paired, "report partial")
    check(counts["modality_only"] == truth.modality_only, "report modality-only")
    check(
        counts["duplicate_ambiguous_keys"] == truth.duplicate_ambiguous_keys,
        "report duplicate keys",
    )
    check(
        counts["missing_identity_rows"] == truth.missing_identity_rows,
        "report missing rows",
    )
    expected_orphan = (
        truth.partial_paired + truth.modality_only
        if scenario.identity_config.expectation is Expectation.FULLY_PAIRED
        else 0
    )
    check(counts["orphan_expected"] == expected_orphan, "report orphan_expected")
    check(report["pairwise_overlap"] == truth.pairwise_overlap, "report pairwise")
    report_patterns = {
        "+".join(pattern["modalities"]): pattern["count"]
        for pattern in report["membership_patterns"]
    }
    check(report_patterns == truth.membership_patterns, "report patterns")
    check(report["row_accounting"]["unaccounted_rows"] == 0, "report unaccounted")
    check(
        report["row_accounting"]["input_rows"] == truth.row_accounting["input_rows"],
        "report input_rows",
    )
    diagnostics = report["identity_diagnostics"]
    check(
        diagnostics["duplicate_ambiguous"]["keys"]
        == truth.duplicate_ambiguous_keys,
        "diagnostics duplicate keys",
    )
    duplicate_rows = sum(
        len(rows) for groups in index.duplicate_groups.values() for rows in groups.values()
    )
    check(
        diagnostics["duplicate_ambiguous"]["rows"] == duplicate_rows,
        "diagnostics duplicate rows",
    )
    check(
        diagnostics["missing_identity"]["rows"] == truth.missing_identity_rows,
        "diagnostics missing rows",
    )
    check(
        len(diagnostics["type_family_mismatches"])
        == len(index.type_family_mismatches),
        "diagnostics type-family mismatch count",
    )
    for entry in report["metadata_audit"]:
        field = entry["field"]
        check(
            entry["value_conflict_count"] == truth.metadata_value_conflicts[field],
            f"report metadata[{field}] conflicts",
        )
        check(
            entry["missingness_difference_count"]
            == truth.metadata_missingness_differences[field],
            f"report metadata[{field}] missingness differences",
        )
        report_families = {
            modality: tuple(fams)
            for modality, fams in entry["type_families_by_modality"].items()
        }
        check(
            report_families == truth.metadata_type_families[field],
            f"report metadata[{field}] type families",
        )
        truth_drift = (
            len(set(truth.metadata_type_families[field].values())) > 1
        )
        check(
            entry["family_drift"] is truth_drift,
            f"report metadata[{field}] family_drift",
        )

    # Q02 confusion accumulation.
    oracle_status = {
        (record.modality, record.row_index): record.status
        for record in oracle_index.row_records
    }
    for record in index.row_records:
        actual = oracle_status[(record.modality, record.row_index)]
        confusion["duplicate_rows"].add(
            record.status is RowStatus.DUPLICATE_AMBIGUOUS,
            actual is RowStatus.DUPLICATE_AMBIGUOUS,
        )
        confusion["missing_rows"].add(
            record.status is RowStatus.MISSING_IDENTITY,
            actual is RowStatus.MISSING_IDENTITY,
        )
    positions = range(
        max(
            len(fields)
            for fields in scenario.identity_config.fields_by_modality.values()
        )
    )
    predicted_mismatch = {m.field_position for m in index.type_family_mismatches}
    actual_mismatch = {
        m.field_position for m in oracle_index.type_family_mismatches
    }
    for position in positions:
        confusion["identity_type_family_mismatch"].add(
            position in predicted_mismatch, position in actual_mismatch
        )
    for audit in metadata.fields:
        field = audit.logical_field
        confusion["metadata_value_conflict"].add(
            audit.value_conflict_count > 0,
            truth.metadata_value_conflicts[field] > 0,
        )
        confusion["metadata_family_drift"].add(
            has_family_drift(audit),
            len(set(truth.metadata_type_families[field].values())) > 1,
        )

    totals["raw_observations"] += truth.raw_observations
    totals["unaccounted_rows"] += pairing.row_accounting.unaccounted_rows
    totals["union_identities"] += truth.union
    totals["duplicate_ambiguous_keys"] += truth.duplicate_ambiguous_keys
    totals["duplicate_rows"] += duplicate_rows
    totals["missing_identity_rows"] += truth.missing_identity_rows
    totals["metadata_value_conflicts"] += sum(
        truth.metadata_value_conflicts.values()
    )
    totals["metadata_missingness_differences"] += sum(
        truth.metadata_missingness_differences.values()
    )
    totals["identity_type_family_mismatches"] += len(index.type_family_mismatches)
    return failures


@pytest.fixture(scope="module")
def gate_result() -> dict[str, Any]:
    """Run the full 1,000-scenario gate once; share across tests."""
    scenarios = generate_scenarios(1000, MAIN_SEED)
    validator = jsonschema.Draft202012Validator(load_schema())
    confusion = {
        name: _Confusion()
        for name in (
            "duplicate_rows",
            "missing_rows",
            "identity_type_family_mismatch",
            "metadata_value_conflict",
            "metadata_family_drift",
        )
    }
    totals: Counter[str] = Counter()
    failures: list[str] = []
    scenarios_passed = 0
    for scenario in scenarios:
        try:
            scenario_failures = _check_scenario(
                scenario, validator, confusion, totals
            )
        except Exception as exc:  # recorded, then asserted empty below
            scenario_failures = [
                f"{scenario.scenario_id} ({scenario.family}): "
                f"{type(exc).__name__}: {exc}"
            ]
        if scenario_failures:
            failures.extend(scenario_failures[: _MAX_KEPT_FAILURES])
        else:
            scenarios_passed += 1

    manifest = generate_script.build_manifest(scenarios, seed=MAIN_SEED)
    units = {
        "duplicate_rows": "raw row (production row status vs oracle row status)",
        "missing_rows": "raw row (production row status vs oracle row status)",
        "identity_type_family_mismatch": (
            "identity field position within a scenario "
            "(production vs oracle mismatch set)"
        ),
        "metadata_value_conflict": (
            "(scenario, shared field) with >=1 value conflict "
            "(production vs generator truth)"
        ),
        "metadata_family_drift": (
            "(scenario, shared field) with type-family drift "
            "(production vs generator truth)"
        ),
    }
    summary = {
        "schema": "modalitymap.scenarios-1000-summary/v1",
        "project": "P060",
        "gates": ["Q01", "Q02", "Q03", "Q09"],
        "count": len(scenarios),
        "seed": MAIN_SEED,
        "family_counts": manifest["family_counts"],
        "aggregate_digest": manifest["aggregate_digest"],
        "parity": {
            "scenarios_checked": len(scenarios),
            "scenarios_passed": scenarios_passed,
            "mismatches": len(failures),
            "oracle_comparisons": (
                "identity index, pairing result and metadata audit "
                "dataclass equality per scenario"
            ),
            "truth_comparisons": (
                "counts, pairwise overlap, membership patterns, "
                "metadata conflicts/missingness/type families, "
                "diagnostics and row accounting per scenario"
            ),
            "report_schema": "modalitymap.report/v1 valid for every scenario",
            "row_accounting_unaccounted_rows": totals["unaccounted_rows"],
        },
        "confusion_matrix": {
            name: confusion[name].summary(units[name]) for name in units
        },
        "totals": dict(sorted(totals.items())),
        "interpretation_boundary": (
            "Precision/recall 1.0 is within the synthetic definition "
            "scope only (project book section 8.1): exact/trim "
            "identity truth and injected faults. It is not a claim "
            "about biological identity matching on real data."
        ),
        "environment": _environment(),
    }
    return {"summary": summary, "failures": failures[:_MAX_KEPT_FAILURES]}


def test_family_counts_match_plan_section_8_1() -> None:
    assert FAMILY_COUNTS == EXPECTED_FAMILY_COUNTS
    assert sum(EXPECTED_FAMILY_COUNTS.values()) == 1000


def test_1000_scenarios_full_pipeline_parity(gate_result: dict[str, Any]) -> None:
    summary = gate_result["summary"]
    assert gate_result["failures"] == []
    assert summary["count"] == 1000
    assert summary["seed"] == 20261129
    assert summary["family_counts"] == EXPECTED_FAMILY_COUNTS
    assert summary["parity"]["scenarios_checked"] == 1000
    assert summary["parity"]["scenarios_passed"] == 1000
    assert summary["parity"]["mismatches"] == 0
    assert summary["parity"]["row_accounting_unaccounted_rows"] == 0
    # Evidence capture line (see module docstring); harmless under
    # normal capture, extractable with `pytest -s`.
    print("EVIDENCE_SUMMARY_JSON " + json.dumps(summary, sort_keys=True))


def test_confusion_matrix_precision_recall_are_exact(
    gate_result: dict[str, Any],
) -> None:
    confusion = gate_result["summary"]["confusion_matrix"]
    assert set(confusion) == {
        "duplicate_rows",
        "missing_rows",
        "identity_type_family_mismatch",
        "metadata_value_conflict",
        "metadata_family_drift",
    }
    for name, entry in confusion.items():
        # Non-vacuous: every detector actually fired on planted truth.
        assert entry["tp"] > 0, name
        assert entry["fp"] == 0, name
        assert entry["fn"] == 0, name
        assert entry["precision"] == 1.0, name
        assert entry["recall"] == 1.0, name


def test_evidence_summary_structure(gate_result: dict[str, Any]) -> None:
    summary = gate_result["summary"]
    assert summary["schema"] == "modalitymap.scenarios-1000-summary/v1"
    assert summary["project"] == "P060"
    assert summary["gates"] == ["Q01", "Q02", "Q03", "Q09"]
    digest = summary["aggregate_digest"]
    assert isinstance(digest, str) and len(digest) == 64
    int(digest, 16)  # hex
    assert summary["totals"]["raw_observations"] > 0
    assert summary["totals"]["duplicate_ambiguous_keys"] > 0
    assert summary["totals"]["missing_identity_rows"] > 0
    environment = summary["environment"]
    assert environment["cpu_count"]
    assert environment["python_version"]
    assert environment["os"]
    lock_digest = environment["uv_lock_sha256"]
    assert isinstance(lock_digest, str) and len(lock_digest) == 64
    # The summary must round-trip as JSON (it is committed as evidence).
    assert json.loads(json.dumps(summary)) == summary
