"""Build the modalitymap.report/v1 aggregate report (P060, T007).

Assembles pairing, metadata-audit and batch-coverage results plus
identity diagnostics (ADR-001) into one deterministic, JSON-native
dict and validates it against the embedded schema before returning
(fail closed). No wall-clock, no randomness, stable ordering
throughout; coverages are ``None`` on a zero denominator, never NaN.

Privacy (book section 10): by default the report contains no raw cell
IDs and no raw metadata values -- metadata conflict examples are
omitted (their counts remain) and identity diagnostics are aggregates
only. Conflict example values appear only when
``run_config.include_row_ids`` is true, and the privacy flags say so.
Batch/strata labels are aggregate group labels and are shown as such
(the schema carries them by design); a limitation note states this
whenever batch coverage is present, and the privacy flag
``strata_labels_included`` says so in machine-readable form (ADR-002).
"""

from __future__ import annotations

from typing import Any

from modalitymap.config import NOT_MODEL_REGISTRATION_NOTICE, REPORT_SCHEMA_NAME
from modalitymap.core.metadata import has_family_drift
from modalitymap.core.pairing import (
    complete_coverage,
    is_orphan_expected,
    orphan_expected_count,
)
from modalitymap.core.types import (
    BatchCoverage,
    Expectation,
    IdentityIndex,
    MetadataAudit,
    ModalityMapError,
    PairingResult,
    RunConfig,
)
from modalitymap.report.schema import validate_report

__all__ = ["build_report"]

_INCONSISTENT_CODE = "MM_REPORT_INCONSISTENT_INPUT"

_BIOLOGICAL_IDENTITY_NOTICE = (
    "Identity matching validates the declared identity keys only; it "
    "does not establish biological identity or that matched rows come "
    "from the same cell."
)
_DECLARED_RULE_NOTICE = (
    "Counts describe the declared identity rule, scope fields and "
    "normalization; changing them can change the pairing result."
)


def _check_consistency(
    pairing: PairingResult,
    identity_index: IdentityIndex,
    run_config: RunConfig,
) -> None:
    modalities = pairing.modalities
    if identity_index.modalities != modalities:
        raise ModalityMapError(
            f"identity index modalities {identity_index.modalities} do not "
            f"match pairing modalities {modalities}",
            code=_INCONSISTENT_CODE,
        )
    if tuple(run_config.modalities) != modalities:
        raise ModalityMapError(
            f"run config modalities {tuple(run_config.modalities)} do not "
            f"match pairing modalities {modalities}",
            code=_INCONSISTENT_CODE,
        )
    if pairing.duplicate_ambiguous_keys != identity_index.duplicate_ambiguous_keys:
        raise ModalityMapError(
            "pairing duplicate-ambiguous key count does not match the "
            "identity index",
            code=_INCONSISTENT_CODE,
        )
    if pairing.missing_identity_rows != identity_index.missing_identity_rows:
        raise ModalityMapError(
            "pairing missing-identity row count does not match the "
            "identity index",
            code=_INCONSISTENT_CODE,
        )


def _scope_fields(run_config: RunConfig) -> list[str]:
    """Ordered union of scope fields across modalities (stable order)."""
    seen: list[str] = []
    for modality in run_config.modalities:
        for field_name in run_config.identity.scope_fields(modality):
            if field_name not in seen:
                seen.append(field_name)
    return seen


def _identity_diagnostics(identity_index: IdentityIndex) -> dict[str, Any]:
    mismatches: list[dict[str, Any]] = []
    for mismatch in identity_index.type_family_mismatches:
        names: list[str] = []
        for modality in identity_index.modalities:
            name = mismatch.field_names_by_modality.get(modality)
            if name is not None and name not in names:
                names.append(name)
        mismatches.append(
            {
                "field": " / ".join(names) if names else f"position {mismatch.field_position}",
                "families_by_modality": {
                    modality: [
                        family.value
                        for family in mismatch.families_by_modality.get(modality, ())
                    ]
                    for modality in identity_index.modalities
                    if mismatch.families_by_modality.get(modality)
                },
            }
        )
    duplicate_rows = sum(
        len(rows)
        for groups in identity_index.duplicate_groups.values()
        for rows in groups.values()
    )
    return {
        "type_family_mismatches": mismatches,
        "duplicate_ambiguous": {
            "keys": identity_index.duplicate_ambiguous_keys,
            "rows": duplicate_rows,
        },
        "missing_identity": {"rows": identity_index.missing_identity_rows},
    }


def _diagnostics(
    pairing: PairingResult,
    identity_index: IdentityIndex,
    run_config: RunConfig,
) -> list[str]:
    lines: list[str] = []
    for mismatch in identity_index.type_family_mismatches:
        names: list[str] = []
        for modality in identity_index.modalities:
            name = mismatch.field_names_by_modality.get(modality)
            if name is not None and name not in names:
                names.append(name)
        field_label = " / ".join(names) if names else f"position {mismatch.field_position}"
        per_modality = "; ".join(
            f"{modality}: {', '.join(f.value for f in families)}"
            for modality, families in mismatch.families_by_modality.items()
            if families
        )
        if mismatch.subtypes_by_modality:
            # R1 P3-05: date-vs-datetime / bytes-vs-str disagreement
            # inside one reporting family; name the subtypes, since
            # the family labels alone would look identical.
            subtypes = "; ".join(
                f"{modality}: {', '.join(names)}"
                for modality, names in mismatch.subtypes_by_modality.items()
            )
            lines.append(
                f"Identity field '{field_label}' shows different identity "
                f"subtypes across modalities ({subtypes}; type families: "
                f"{per_modality}); values were not coerced, so "
                "differently-typed components never pair."
            )
        else:
            lines.append(
                f"Identity field '{field_label}' shows different type families "
                f"across modalities ({per_modality}); values were not coerced, "
                "so differently-typed components never pair."
            )
    for first, second in pairing.disconnected_pairs:
        lines.append(
            f"Modalities '{first}' and '{second}' share no valid identity "
            "under the declared identity rule."
        )
    # T011 P3-06 (plan invariant 10): a modality contributing zero
    # valid identities must be named explicitly, not left as a bare
    # zero in the counts.
    for modality in pairing.modalities:
        if pairing.modality_counts[modality] == 0:
            lines.append(
                f"[MM_DIAGNOSTIC_NO_VALID_IDENTITIES] Modality "
                f"'{modality}' has no valid identities under the "
                "declared identity rule (every row was missing or "
                "duplicate-ambiguous, or the modality is empty); it "
                "cannot pair with any other modality."
            )
    # T011 P2-15 (book section 3.4): duplicate-ambiguous keys with no
    # identity scope field configured are the barcode-reuse signature
    # -- prompt the user to check identity scope. A scope is
    # configured when identity keys carry more than one field (e.g.
    # sample_id + obs_names); arity is validated equal across
    # modalities, so checking any modality suffices, but check all
    # for robustness against hand-built configs.
    has_scope = any(
        len(run_config.identity.fields_by_modality[modality]) > 1
        for modality in pairing.modalities
    )
    if identity_index.duplicate_ambiguous_keys and not has_scope:
        lines.append(
            "[MM_DIAGNOSTIC_IDENTITY_SCOPE] "
            f"{identity_index.duplicate_ambiguous_keys} "
            "duplicate-ambiguous identity keys were excluded and no "
            "identity scope field is configured; check the identity "
            "scope -- if barcodes are reused across samples, add a "
            "scope field (e.g. sample_id) to the identity so reused "
            "barcodes resolve per sample instead of collapsing."
        )
    return lines


def _metadata_audit_section(
    metadata: MetadataAudit,
    *,
    include_examples: bool,
    raw_counts: dict[str, int],
) -> list[dict[str, Any]]:
    section: list[dict[str, Any]] = []
    for field_audit in metadata.fields:
        entry: dict[str, Any] = {
            "field": field_audit.logical_field,
            "dtypes_by_modality": dict(field_audit.dtypes_by_modality),
            "type_families_by_modality": {
                modality: [family.value for family in families]
                for modality, families in field_audit.type_families_by_modality.items()
            },
            "family_drift": has_family_drift(field_audit),
            # ADR-002: null on a zero denominator (modality with no raw
            # rows), not the audit's placeholder 0.0.
            "missing_fractions": {
                modality: (
                    None if raw_counts.get(modality, 0) == 0 else fraction
                )
                for modality, fraction in field_audit.missing_fractions.items()
            },
            "value_conflict_count": field_audit.value_conflict_count,
            "missingness_difference_count": field_audit.missingness_difference_count,
        }
        if include_examples:
            entry["conflict_examples"] = [
                {"values_by_modality": dict(example.values_by_modality)}
                for example in field_audit.conflict_examples
            ]
        section.append(entry)
    return section


def _limitations(
    pairing: PairingResult,
    metadata: MetadataAudit,
    coverage: BatchCoverage,
    identity_index: IdentityIndex,
    expectation: Expectation,
    orphan_count: int,
) -> list[str]:
    notes = [
        NOT_MODEL_REGISTRATION_NOTICE,
        _BIOLOGICAL_IDENTITY_NOTICE,
        _DECLARED_RULE_NOTICE,
    ]
    if orphan_count:
        notes.append(
            f"{orphan_count} valid identities are not present in all "
            "modalities and are flagged orphan-expected under the "
            "fully_paired expectation; under a mosaic design the same "
            "patterns would be legitimate."
        )
    elif expectation is Expectation.MOSAIC and (
        pairing.partial_paired_count or pairing.modality_only_count
    ):
        notes.append(
            "Partial and modality-only identities are present and are "
            "treated as legitimate under the mosaic expectation; they "
            "would be orphan-expected under fully_paired."
        )
    if identity_index.type_family_mismatches:
        fields = ", ".join(
            sorted(
                {
                    name
                    for mismatch in identity_index.type_family_mismatches
                    for name in mismatch.field_names_by_modality.values()
                }
            )
        )
        notes.append(
            f"Identity type-family mismatches are present for field(s) "
            f"{fields}; differently-typed identity components never pair "
            "and were not coerced."
        )
    if identity_index.duplicate_ambiguous_keys:
        notes.append(
            f"{identity_index.duplicate_ambiguous_keys} duplicate-ambiguous "
            "identity keys were excluded from pairing (fail-closed); no "
            "automatic uniquification was applied."
        )
    if identity_index.missing_identity_rows:
        notes.append(
            f"{identity_index.missing_identity_rows} rows had a missing or "
            "empty identity component and never entered the pairing sets."
        )
    drift_fields = [
        field_audit.logical_field
        for field_audit in metadata.fields
        if has_family_drift(field_audit)
    ]
    if drift_fields:
        notes.append(
            "Metadata type-family drift is present for field(s) "
            + ", ".join(drift_fields)
            + "; dtype differences alone do not prove value disagreement."
        )
    conflict_fields = [
        field_audit.logical_field
        for field_audit in metadata.fields
        if field_audit.value_conflict_count
    ]
    if conflict_fields:
        notes.append(
            "Shared-field value conflicts are present for field(s) "
            + ", ".join(conflict_fields)
            + "; only declared shared fields were compared."
        )
    if not pairing.overlap_graph_connected:
        notes.append(
            "The modality overlap graph is disconnected: at least one "
            "modality pair shares no valid identity."
        )
    if coverage.entries:
        notes.append(
            "Batch/strata labels are shown as aggregate group labels; "
            "they are the declared strata values, not row-level data."
        )
    return notes


def build_report(
    pairing: PairingResult,
    metadata: MetadataAudit,
    coverage: BatchCoverage,
    identity_index: IdentityIndex,
    run_config: RunConfig,
    run_id: str | None = None,
) -> dict[str, Any]:
    """Build and schema-validate a modalitymap.report/v1 dict.

    ``run_id`` defaults to ``run_config.run_id``. Raises
    ``ModalityMapError`` (``MM_REPORT_INCONSISTENT_INPUT``) when the
    inputs disagree about modalities or anomaly counts, and
    ``SchemaError`` if the assembled report fails validation.
    """
    _check_consistency(pairing, identity_index, run_config)
    expectation = run_config.identity.expectation
    include_row_ids = bool(run_config.include_row_ids)
    orphan_count = orphan_expected_count(pairing, expectation)
    complete = complete_coverage(pairing)

    report: dict[str, Any] = {
        "schema": REPORT_SCHEMA_NAME,
        "project": "P060",
        "run_id": run_id if run_id is not None else run_config.run_id,
        "expectation": expectation.value,
        "modalities": list(pairing.modalities),
        "identity": {
            "source": run_config.identity.source.value,
            "scope_fields": _scope_fields(run_config),
            "normalization": run_config.identity.normalization.value,
            "fields_by_modality": {
                modality: list(run_config.identity.fields_by_modality[modality])
                for modality in pairing.modalities
            },
        },
        "counts": {
            "raw_observations": sum(pairing.raw_counts.values()),
            "unique_valid_identities": pairing.unique_valid_identities,
            "union": pairing.union_count,
            "all_modalities_intersection": pairing.intersection_count,
            "complete": pairing.complete_count,
            "partial_paired": pairing.partial_paired_count,
            "modality_only": pairing.modality_only_count,
            "duplicate_ambiguous_keys": pairing.duplicate_ambiguous_keys,
            "missing_identity_rows": pairing.missing_identity_rows,
            "orphan_expected": orphan_count,
            "raw_by_modality": {
                modality: pairing.raw_counts[modality]
                for modality in pairing.modalities
            },
            "valid_by_modality": {
                modality: pairing.modality_counts[modality]
                for modality in pairing.modalities
            },
        },
        "pairwise_overlap": dict(pairing.pairwise_overlap),
        "pairwise_coverage": dict(pairing.pairwise_coverage),
        "complete_coverage": {
            modality: complete[modality] for modality in pairing.modalities
        },
        "membership_patterns": [
            {
                "modalities": list(pattern.modalities),
                "count": pattern.count,
                "classification": pattern.classification.value,
                "orphan_expected": is_orphan_expected(pattern, expectation),
            }
            for pattern in pairing.membership_patterns
        ],
        "batch_coverage": [
            {
                "modality": entry.modality,
                "strata_field": entry.strata_field,
                "strata_value": entry.strata_value,
                "raw_rows": entry.raw_rows,
                "valid_identities": entry.valid_identities,
                "complete_identities": entry.complete_identities,
                "paired_identities": entry.paired_identities,
                "complete_coverage": entry.complete_coverage,
                "paired_coverage": entry.paired_coverage,
            }
            for entry in coverage.entries
        ],
        "metadata_audit": _metadata_audit_section(
            metadata,
            include_examples=include_row_ids,
            raw_counts=pairing.raw_counts,
        ),
        "retention_preview": {
            "intersection_retained": pairing.intersection_count,
            "union_retained": pairing.union_count,
            "intersection_retention": pairing.intersection_retention,
        },
        "overlap_graph": {
            "connected": pairing.overlap_graph_connected,
            "disconnected_pairs": [
                [first, second] for first, second in pairing.disconnected_pairs
            ],
        },
        "identity_diagnostics": _identity_diagnostics(identity_index),
        "diagnostics": _diagnostics(pairing, identity_index, run_config),
        "row_accounting": {
            "input_rows": pairing.row_accounting.input_rows,
            "classified_rows": pairing.row_accounting.classified_rows,
            "unaccounted_rows": pairing.row_accounting.unaccounted_rows,
        },
        "privacy": {
            "raw_ids_included": include_row_ids,
            "raw_metadata_values_included": include_row_ids,
            # ADR-002: true exactly when strata labels are in the report.
            "strata_labels_included": bool(coverage.entries),
        },
        "limitations": _limitations(
            pairing, metadata, coverage, identity_index, expectation, orphan_count
        ),
    }
    validate_report(report)
    return report
