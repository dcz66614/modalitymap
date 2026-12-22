"""Embedded modalitymap.report/v1 schema and validation (P060, T007).

The schema dict below is an embedded copy of
``schemas/modalitymap.report.v1.schema.json`` (as amended by ADR-001/002)
so installed packages validate reports without the repository
``schemas/`` directory. A drift test asserts the embedded dict equals
the schema file content; edit both together.
"""

from __future__ import annotations

import copy
import math
from typing import Any

import jsonschema

from modalitymap.core.types import SchemaError

__all__ = ["REPORT_SCHEMA", "load_schema", "validate_report"]

#: Embedded copy of schemas/modalitymap.report.v1.schema.json (ADR-001/002).
REPORT_SCHEMA: dict[str, Any] = {
    '$defs': {
        'coverageFraction': {
            'description': 'Null when the denominator (valid identities) is 0.',
            'maximum': 1,
            'minimum': 0,
            'type': ['number', 'null'],
        },
        'nonNegativeInteger': {
            'minimum': 0,
            'type': 'integer',
        },
    },
    '$id': 'modalitymap.report/v1',
    '$schema': 'https://json-schema.org/draft/2020-12/schema',
    'additionalProperties': False,
    'description': (
        'Aggregate multi-omics cell identity pairing preflight report. Counts '
        'are computed from strictly typed identity keys (project book section '
        '5); by default the report contains no raw cell IDs or raw metadata '
        'values.'
    ),
    'properties': {
        'batch_coverage': {
            'items': {
                'additionalProperties': False,
                'properties': {
                    'complete_coverage': {
                        '$ref': '#/$defs/coverageFraction',
                    },
                    'complete_identities': {
                        '$ref': '#/$defs/nonNegativeInteger',
                    },
                    'modality': {
                        'minLength': 1,
                        'type': 'string',
                    },
                    'paired_coverage': {
                        '$ref': '#/$defs/coverageFraction',
                    },
                    'paired_identities': {
                        '$ref': '#/$defs/nonNegativeInteger',
                    },
                    'raw_rows': {
                        '$ref': '#/$defs/nonNegativeInteger',
                    },
                    'strata_field': {
                        'minLength': 1,
                        'type': 'string',
                    },
                    'strata_value': {
                        'type': 'string',
                    },
                    'valid_identities': {
                        '$ref': '#/$defs/nonNegativeInteger',
                    },
                },
                'required': [
                    'modality',
                    'strata_field',
                    'strata_value',
                    'raw_rows',
                    'valid_identities',
                    'complete_identities',
                    'paired_identities',
                    'complete_coverage',
                    'paired_coverage',
                ],
                'type': 'object',
            },
            'type': 'array',
        },
        'complete_coverage': {
            'additionalProperties': {
                '$ref': '#/$defs/coverageFraction',
            },
            'description': (
                'Per-modality complete coverage |Si & I| / |Si|; null when the '
                'modality has no valid identities. ADR-001.'
            ),
            'type': 'object',
        },
        'counts': {
            'additionalProperties': False,
            'properties': {
                'all_modalities_intersection': {
                    '$ref': '#/$defs/nonNegativeInteger',
                },
                'complete': {
                    '$ref': '#/$defs/nonNegativeInteger',
                },
                'duplicate_ambiguous_keys': {
                    '$ref': '#/$defs/nonNegativeInteger',
                    'description': 'Duplicate (modality, key) groups excluded from pairing.',
                },
                'missing_identity_rows': {
                    '$ref': '#/$defs/nonNegativeInteger',
                },
                'modality_only': {
                    '$ref': '#/$defs/nonNegativeInteger',
                },
                'orphan_expected': {
                    '$ref': '#/$defs/nonNegativeInteger',
                    'description': (
                        'Identities flagged orphan-expected under the run expectation '
                        '(partial + modality-only under fully_paired; 0 under mosaic). '
                        'ADR-001.'
                    ),
                },
                'partial_paired': {
                    '$ref': '#/$defs/nonNegativeInteger',
                },
                'raw_by_modality': {
                    'additionalProperties': {
                        '$ref': '#/$defs/nonNegativeInteger',
                    },
                    'description': 'Raw input rows per modality. ADR-002.',
                    'type': 'object',
                },
                'raw_observations': {
                    '$ref': '#/$defs/nonNegativeInteger',
                },
                'union': {
                    '$ref': '#/$defs/nonNegativeInteger',
                },
                'unique_valid_identities': {
                    '$ref': '#/$defs/nonNegativeInteger',
                    'description': 'Distinct valid (unambiguous) identities; equals union.',
                },
                'valid_by_modality': {
                    'additionalProperties': {
                        '$ref': '#/$defs/nonNegativeInteger',
                    },
                    'description': 'Valid unique identities per modality. ADR-002.',
                    'type': 'object',
                },
            },
            'required': [
                'raw_observations',
                'unique_valid_identities',
                'union',
                'all_modalities_intersection',
                'complete',
                'partial_paired',
                'modality_only',
                'duplicate_ambiguous_keys',
                'missing_identity_rows',
                'orphan_expected',
                'raw_by_modality',
                'valid_by_modality',
            ],
            'type': 'object',
        },
        'diagnostics': {
            'description': (
                'Human-readable diagnostics, e.g. cross-modality identity type-family '
                'mismatches.'
            ),
            'items': {
                'type': 'string',
            },
            'type': 'array',
        },
        'expectation': {
            'enum': ['fully_paired', 'mosaic'],
        },
        'identity': {
            'additionalProperties': False,
            'properties': {
                'fields_by_modality': {
                    'additionalProperties': {
                        'items': {
                            'minLength': 1,
                            'type': 'string',
                        },
                        'minItems': 1,
                        'type': 'array',
                    },
                    'type': 'object',
                },
                'normalization': {
                    'enum': ['exact', 'trim'],
                },
                'scope_fields': {
                    'items': {
                        'minLength': 1,
                        'type': 'string',
                    },
                    'type': 'array',
                    'uniqueItems': True,
                },
                'source': {
                    'enum': ['obs_names', 'obs_columns'],
                },
            },
            'required': ['source', 'scope_fields', 'normalization', 'fields_by_modality'],
            'type': 'object',
        },
        'identity_diagnostics': {
            'additionalProperties': False,
            'description': (
                'Aggregate identity anomalies (ADR-001); counts and type families '
                'only, never raw identity values.'
            ),
            'properties': {
                'duplicate_ambiguous': {
                    'additionalProperties': False,
                    'properties': {
                        'keys': {
                            '$ref': '#/$defs/nonNegativeInteger',
                        },
                        'rows': {
                            '$ref': '#/$defs/nonNegativeInteger',
                        },
                    },
                    'required': ['keys', 'rows'],
                    'type': 'object',
                },
                'missing_identity': {
                    'additionalProperties': False,
                    'properties': {
                        'rows': {
                            '$ref': '#/$defs/nonNegativeInteger',
                        },
                    },
                    'required': ['rows'],
                    'type': 'object',
                },
                'type_family_mismatches': {
                    'items': {
                        'additionalProperties': False,
                        'properties': {
                            'families_by_modality': {
                                'additionalProperties': {
                                    'items': {
                                        'enum': [
                                            'boolean',
                                            'integer',
                                            'numeric',
                                            'string',
                                            'categorical',
                                            'datetime',
                                            'mixed',
                                            'null',
                                        ],
                                    },
                                    'minItems': 1,
                                    'type': 'array',
                                    'uniqueItems': True,
                                },
                                'type': 'object',
                            },
                            'field': {
                                'minLength': 1,
                                'type': 'string',
                            },
                        },
                        'required': ['field', 'families_by_modality'],
                        'type': 'object',
                    },
                    'type': 'array',
                },
            },
            'required': ['type_family_mismatches', 'duplicate_ambiguous', 'missing_identity'],
            'type': 'object',
        },
        'limitations': {
            'description': (
                'Must carry the notice that this preflight is not a '
                'model-registration validation.'
            ),
            'items': {
                'minLength': 1,
                'type': 'string',
            },
            'minItems': 1,
            'type': 'array',
        },
        'membership_patterns': {
            'items': {
                'additionalProperties': False,
                'properties': {
                    'classification': {
                        'enum': ['complete', 'partial_paired', 'modality_only'],
                    },
                    'count': {
                        '$ref': '#/$defs/nonNegativeInteger',
                    },
                    'modalities': {
                        'items': {
                            'minLength': 1,
                            'type': 'string',
                        },
                        'maxItems': 3,
                        'minItems': 1,
                        'type': 'array',
                        'uniqueItems': True,
                    },
                    'orphan_expected': {
                        'description': (
                            'True when this pattern is orphan-expected under the run expectation. '
                            'ADR-001.'
                        ),
                        'type': 'boolean',
                    },
                },
                'required': ['modalities', 'count', 'classification', 'orphan_expected'],
                'type': 'object',
            },
            'type': 'array',
        },
        'metadata_audit': {
            'items': {
                'additionalProperties': False,
                'properties': {
                    'conflict_examples': {
                        'description': (
                            'Capped examples; values are redacted unless raw metadata export was '
                            'explicitly enabled.'
                        ),
                        'items': {
                            'additionalProperties': False,
                            'properties': {
                                'values_by_modality': {
                                    'additionalProperties': {
                                        'type': 'string',
                                    },
                                    'type': 'object',
                                },
                            },
                            'required': ['values_by_modality'],
                            'type': 'object',
                        },
                        'type': 'array',
                    },
                    'dtypes_by_modality': {
                        'additionalProperties': {
                            'type': 'string',
                        },
                        'type': 'object',
                    },
                    'family_drift': {
                        'description': (
                            'True when observed type families differ across mapped modalities. '
                            'ADR-001.'
                        ),
                        'type': 'boolean',
                    },
                    'field': {
                        'minLength': 1,
                        'type': 'string',
                    },
                    'missing_fractions': {
                        'additionalProperties': {
                            'maximum': 1,
                            'minimum': 0,
                            'type': ['number', 'null'],
                        },
                        'description': (
                            'Per-modality missing fraction over raw rows; null when the '
                            'modality has no raw rows. ADR-002.'
                        ),
                        'type': 'object',
                    },
                    'missingness_difference_count': {
                        '$ref': '#/$defs/nonNegativeInteger',
                    },
                    'type_families_by_modality': {
                        'additionalProperties': {
                            'items': {
                                'enum': [
                                    'boolean',
                                    'integer',
                                    'numeric',
                                    'string',
                                    'categorical',
                                    'datetime',
                                    'mixed',
                                    'null',
                                ],
                            },
                            'minItems': 1,
                            'type': 'array',
                            'uniqueItems': True,
                        },
                        'type': 'object',
                    },
                    'value_conflict_count': {
                        '$ref': '#/$defs/nonNegativeInteger',
                    },
                },
                'required': [
                    'field',
                    'dtypes_by_modality',
                    'type_families_by_modality',
                    'missing_fractions',
                    'value_conflict_count',
                    'missingness_difference_count',
                    'family_drift',
                ],
                'type': 'object',
            },
            'type': 'array',
        },
        'modalities': {
            'items': {
                'minLength': 1,
                'type': 'string',
            },
            'maxItems': 3,
            'minItems': 2,
            'type': 'array',
            'uniqueItems': True,
        },
        'overlap_graph': {
            'additionalProperties': False,
            'properties': {
                'connected': {
                    'type': 'boolean',
                },
                'disconnected_pairs': {
                    'items': {
                        'items': {
                            'minLength': 1,
                            'type': 'string',
                        },
                        'maxItems': 2,
                        'minItems': 2,
                        'type': 'array',
                    },
                    'type': 'array',
                },
            },
            'required': ['connected', 'disconnected_pairs'],
            'type': 'object',
        },
        'pairwise_coverage': {
            'additionalProperties': {
                '$ref': '#/$defs/coverageFraction',
            },
            'description': (
                'Directional coverage keyed "a->b": |Sa & Sb| / |Sa|; null when |Sa| '
                'is 0. ADR-001.'
            ),
            'propertyNames': {
                'pattern': '^[^|]+->[^|]+$',
            },
            'type': 'object',
        },
        'pairwise_overlap': {
            'additionalProperties': {
                '$ref': '#/$defs/nonNegativeInteger',
            },
            'description': (
                'Shared valid identity counts keyed "a|b" with a before b in modality '
                'order.'
            ),
            'propertyNames': {
                'pattern': '^[^|]+\\|[^|]+$',
            },
            'type': 'object',
        },
        'privacy': {
            'additionalProperties': False,
            'properties': {
                'raw_ids_included': {
                    'description': (
                        'False by default; true only after explicit user opt-in to row-level '
                        'export.'
                    ),
                    'type': 'boolean',
                },
                'raw_metadata_values_included': {
                    'description': (
                        'False by default; true only after explicit user opt-in to row-level '
                        'export.'
                    ),
                    'type': 'boolean',
                },
                'strata_labels_included': {
                    'description': (
                        'True exactly when batch_coverage carries strata group labels '
                        '(the declared strata values). ADR-002.'
                    ),
                    'type': 'boolean',
                },
            },
            'required': [
                'raw_ids_included',
                'raw_metadata_values_included',
                'strata_labels_included',
            ],
            'type': 'object',
        },
        'project': {
            'const': 'P060',
        },
        'retention_preview': {
            'additionalProperties': False,
            'properties': {
                'intersection_retained': {
                    '$ref': '#/$defs/nonNegativeInteger',
                },
                'intersection_retention': {
                    'description': 'intersection / union; null when union is 0.',
                    'maximum': 1,
                    'minimum': 0,
                    'type': ['number', 'null'],
                },
                'union_retained': {
                    '$ref': '#/$defs/nonNegativeInteger',
                },
            },
            'required': ['intersection_retained', 'union_retained', 'intersection_retention'],
            'type': 'object',
        },
        'row_accounting': {
            'additionalProperties': False,
            'properties': {
                'classified_rows': {
                    '$ref': '#/$defs/nonNegativeInteger',
                },
                'input_rows': {
                    '$ref': '#/$defs/nonNegativeInteger',
                },
                'unaccounted_rows': {
                    '$ref': '#/$defs/nonNegativeInteger',
                },
            },
            'required': ['input_rows', 'classified_rows', 'unaccounted_rows'],
            'type': 'object',
        },
        'run_id': {
            'minLength': 1,
            'type': 'string',
        },
        'schema': {
            'const': 'modalitymap.report/v1',
        },
    },
    'required': [
        'schema',
        'project',
        'run_id',
        'expectation',
        'modalities',
        'identity',
        'counts',
        'pairwise_overlap',
        'membership_patterns',
        'batch_coverage',
        'metadata_audit',
        'retention_preview',
        'row_accounting',
        'privacy',
        'limitations',
        'pairwise_coverage',
        'complete_coverage',
        'identity_diagnostics',
        'overlap_graph',
        'diagnostics',
    ],
    'title': 'ModalityMap preflight report (P060)',
    'type': 'object',
}


def load_schema() -> dict[str, Any]:
    """Return a deep copy of the embedded report schema."""
    return copy.deepcopy(REPORT_SCHEMA)


def _reject_non_finite(value: object, path: str) -> None:
    """Fail closed on NaN/Infinity anywhere in the report.

    JSON Schema numeric bounds do not reliably reject NaN (every
    comparison with NaN is false), so finiteness is checked explicitly
    before schema validation; coverages use ``None`` on a zero
    denominator instead of a non-finite float.
    """
    if isinstance(value, float):
        if not math.isfinite(value):
            raise SchemaError(
                f"report field {path or '<root>'} is not finite: {value!r}",
                code="MM_SCHEMA_NON_FINITE",
            )
    elif isinstance(value, dict):
        for key, item in value.items():
            _reject_non_finite(item, f"{path}.{key}" if path else str(key))
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _reject_non_finite(item, f"{path}[{index}]")


def _format_path(error: jsonschema.ValidationError) -> str:
    parts: list[str] = []
    for element in error.absolute_path:
        if isinstance(element, int):
            if parts:
                parts[-1] = f"{parts[-1]}[{element}]"
            else:
                parts.append(f"[{element}]")
        else:
            parts.append(str(element))
    return ".".join(parts) if parts else "<root>"


def validate_report(report: object) -> None:
    """Validate ``report`` against modalitymap.report/v1, fail closed.

    Raises :class:`SchemaError` with a stable code naming the first
    failing path (``MM_SCHEMA_VALIDATION``), or
    ``MM_SCHEMA_NON_FINITE`` when a NaN/Infinity float is present.
    After the JSON Schema passes, a semantic layer (ADR-002) checks
    the cross-field invariants JSON Schema cannot express -- counts
    arithmetic, row accounting, modality-set consistency, privacy
    flags against the sections actually present, and the mandatory
    limitation notice -- collecting ``MM_REPORT_*`` errors; the
    raised error carries the first code and lists every violation.
    Returns ``None`` when the report is valid.
    """
    if not isinstance(report, dict):
        raise SchemaError(
            f"report must be a JSON object, got {type(report).__name__}",
            code="MM_SCHEMA_NOT_OBJECT",
        )
    _reject_non_finite(report, "")
    validator = jsonschema.Draft202012Validator(REPORT_SCHEMA)
    errors = sorted(
        validator.iter_errors(report),
        key=lambda error: (_format_path(error), error.message),
    )
    if errors:
        first = errors[0]
        raise SchemaError(
            f"report fails modalitymap.report/v1 at {_format_path(first)}: "
            f"{first.message} ({len(errors)} violation(s) total)",
            code="MM_SCHEMA_VALIDATION",
        )
    _validate_semantics(report)


# ---------------------------------------------------------------------------
# Semantic validation (ADR-002, FIX-P060-06)
#
# JSON Schema cannot express cross-field arithmetic, so a hand-edited
# report could pass schema validation while contradicting itself or
# its own privacy flags (T011 P2-01). The checks below run only on
# schema-valid reports, so every field read here has its schema type.
# Every invariant is one build_report guarantees for its own output.
# Violations are collected as (code, message) pairs with stable
# MM_REPORT_* codes; validate_report raises the first code with all
# violations listed, so one pass names every broken invariant.
# ---------------------------------------------------------------------------

_COUNTS_CODE = "MM_REPORT_COUNTS_INCONSISTENT"
_ROW_ACCOUNTING_CODE = "MM_REPORT_ROW_ACCOUNTING_INCONSISTENT"
_UNKNOWN_MODALITY_CODE = "MM_REPORT_UNKNOWN_MODALITY"
_MODALITY_SET_CODE = "MM_REPORT_MODALITY_SET_INCONSISTENT"
_PRIVACY_CODE = "MM_REPORT_PRIVACY_INCONSISTENT"
_LIMITATION_CODE = "MM_REPORT_LIMITATION_MISSING"

#: Substrings of the mandatory limitation notice (config.
#: NOT_MODEL_REGISTRATION_NOTICE); duplicated here so report.schema
#: stays importable without the config layer.
_MANDATORY_NOTICE_PARTS = ("preflight only", "not a model-registration validation")

_FRACTION_TOLERANCE = 1e-6


class _SemanticErrors:
    """Collector for MM_REPORT_* semantic violations."""

    def __init__(self) -> None:
        self.errors: list[tuple[str, str]] = []

    def add(self, code: str, message: str) -> None:
        self.errors.append((code, message))

    def check(self, condition: bool, code: str, message: str) -> None:
        if not condition:
            self.add(code, message)

    def raise_if_any(self) -> None:
        if self.errors:
            listing = "; ".join(
                f"[{code}] {message}" for code, message in self.errors
            )
            raise SchemaError(
                f"report is semantically inconsistent "
                f"({len(self.errors)} violation(s)): {listing}",
                code=self.errors[0][0],
            )


def _check_fraction(
    errors: _SemanticErrors,
    label: str,
    value: float | int | None,
    numerator: int,
    denominator: int,
) -> None:
    """A coverage/retention fraction: null iff denominator is 0."""
    if denominator == 0:
        errors.check(
            value is None,
            _COUNTS_CODE,
            f"{label} must be null when its denominator is 0, got {value!r}",
        )
    elif value is None:
        errors.add(
            _COUNTS_CODE,
            f"{label} must be {numerator}/{denominator}, got null",
        )
    else:
        errors.check(
            abs(float(value) - numerator / denominator) <= _FRACTION_TOLERANCE,
            _COUNTS_CODE,
            f"{label}={value!r} does not equal {numerator}/{denominator}",
        )


def _check_modality_keys(
    errors: _SemanticErrors,
    label: str,
    keys: set[str],
    modalities: set[str],
    *,
    exact: bool,
) -> None:
    unknown = keys - modalities
    if unknown:
        errors.add(
            _UNKNOWN_MODALITY_CODE,
            f"{label} names unknown modalities {sorted(unknown)}",
        )
    if exact and keys != modalities:
        errors.add(
            _MODALITY_SET_CODE,
            f"{label} keys {sorted(keys)} do not equal modalities "
            f"{sorted(modalities)}",
        )


def _validate_semantics(report: dict[str, Any]) -> None:
    errors = _SemanticErrors()
    modalities: list[str] = report["modalities"]
    modality_set = set(modalities)
    k = len(modalities)
    counts: dict[str, Any] = report["counts"]
    raw_by: dict[str, int] = counts["raw_by_modality"]
    valid_by: dict[str, int] = counts["valid_by_modality"]
    union: int = counts["union"]
    intersection: int = counts["all_modalities_intersection"]

    # --- modality-set consistency -------------------------------------
    _check_modality_keys(
        errors, "counts.raw_by_modality", set(raw_by), modality_set, exact=True
    )
    _check_modality_keys(
        errors, "counts.valid_by_modality", set(valid_by), modality_set, exact=True
    )
    _check_modality_keys(
        errors,
        "identity.fields_by_modality",
        set(report["identity"]["fields_by_modality"]),
        modality_set,
        exact=True,
    )
    _check_modality_keys(
        errors,
        "complete_coverage",
        set(report["complete_coverage"]),
        modality_set,
        exact=True,
    )

    # --- counts arithmetic ---------------------------------------------
    errors.check(
        counts["raw_observations"] == sum(raw_by.values()),
        _COUNTS_CODE,
        f"counts.raw_observations={counts['raw_observations']} != sum of "
        f"raw_by_modality={sum(raw_by.values())}",
    )
    errors.check(
        counts["unique_valid_identities"] == union,
        _COUNTS_CODE,
        f"counts.unique_valid_identities={counts['unique_valid_identities']} "
        f"!= counts.union={union}",
    )
    errors.check(
        union >= intersection,
        _COUNTS_CODE,
        f"counts.union={union} < all_modalities_intersection={intersection}",
    )
    errors.check(
        counts["complete"] == intersection,
        _COUNTS_CODE,
        f"counts.complete={counts['complete']} != "
        f"all_modalities_intersection={intersection}",
    )
    class_sum = (
        counts["complete"] + counts["partial_paired"] + counts["modality_only"]
    )
    errors.check(
        class_sum == union,
        _COUNTS_CODE,
        f"complete+partial_paired+modality_only={class_sum} != union={union}",
    )
    expected_orphan = (
        counts["partial_paired"] + counts["modality_only"]
        if report["expectation"] == "fully_paired"
        else 0
    )
    errors.check(
        counts["orphan_expected"] == expected_orphan,
        _COUNTS_CODE,
        f"counts.orphan_expected={counts['orphan_expected']} != "
        f"{expected_orphan} under expectation {report['expectation']!r}",
    )
    for modality in modalities:
        if modality in raw_by and modality in valid_by:
            errors.check(
                valid_by[modality] <= raw_by[modality],
                _COUNTS_CODE,
                f"valid_by_modality[{modality!r}]={valid_by[modality]} > "
                f"raw_by_modality[{modality!r}]={raw_by[modality]}",
            )
            errors.check(
                valid_by[modality] <= union,
                _COUNTS_CODE,
                f"valid_by_modality[{modality!r}]={valid_by[modality]} > "
                f"union={union}",
            )

    # Membership patterns are the ground truth the other counts derive
    # from: their counts sum to the union and they determine the
    # per-modality valid counts and every pairwise overlap.
    patterns: list[dict[str, Any]] = report["membership_patterns"]
    pattern_total = sum(pattern["count"] for pattern in patterns)
    errors.check(
        pattern_total == union,
        _COUNTS_CODE,
        f"membership pattern counts sum to {pattern_total} != union={union}",
    )
    seen_patterns: set[frozenset[str]] = set()
    class_from_patterns = {"complete": 0, "partial_paired": 0, "modality_only": 0}
    valid_from_patterns = dict.fromkeys(modalities, 0)
    paired_from_patterns = dict.fromkeys(modalities, 0)
    for pattern in patterns:
        members: list[str] = pattern["modalities"]
        _check_modality_keys(
            errors,
            "membership_patterns[].modalities",
            set(members),
            modality_set,
            exact=False,
        )
        key = frozenset(members)
        errors.check(
            key not in seen_patterns,
            _COUNTS_CODE,
            f"duplicate membership pattern {sorted(members)}",
        )
        seen_patterns.add(key)
        if len(members) == k:
            expected_class = "complete"
        elif len(members) == 1:
            expected_class = "modality_only"
        else:
            expected_class = "partial_paired"
        errors.check(
            pattern["classification"] == expected_class,
            _COUNTS_CODE,
            f"pattern {sorted(members)} classification "
            f"{pattern['classification']!r} != {expected_class!r}",
        )
        expected_flag = (
            report["expectation"] == "fully_paired"
            and expected_class != "complete"
        )
        errors.check(
            pattern["orphan_expected"] == expected_flag,
            _COUNTS_CODE,
            f"pattern {sorted(members)} orphan_expected="
            f"{pattern['orphan_expected']} != {expected_flag} under "
            f"expectation {report['expectation']!r}",
        )
        class_from_patterns[expected_class] += pattern["count"]
        for modality in members:
            if modality in valid_from_patterns:
                valid_from_patterns[modality] += pattern["count"]
                if len(members) >= 2:
                    paired_from_patterns[modality] += pattern["count"]
    for classification, total in class_from_patterns.items():
        errors.check(
            counts[classification] == total,
            _COUNTS_CODE,
            f"counts.{classification}={counts[classification]} != sum of "
            f"{classification} pattern counts={total}",
        )
    for modality in modalities:
        if modality in valid_by:
            errors.check(
                valid_by[modality] == valid_from_patterns[modality],
                _COUNTS_CODE,
                f"valid_by_modality[{modality!r}]={valid_by[modality]} != "
                f"pattern-derived valid count={valid_from_patterns[modality]}",
            )

    # Pairwise overlap/coverage: expected keys are constructed from the
    # modality list (never parsed back), so unknown names surface as
    # unexpected keys.
    overlap: dict[str, int] = report["pairwise_overlap"]
    expected_overlap_keys = {
        f"{first}|{second}"
        for index, first in enumerate(modalities)
        for second in modalities[index + 1 :]
    }
    if set(overlap) != expected_overlap_keys:
        errors.add(
            _MODALITY_SET_CODE,
            f"pairwise_overlap keys {sorted(overlap)} do not equal the "
            f"modality pairs {sorted(expected_overlap_keys)}",
        )
    for index, first in enumerate(modalities):
        for second in modalities[index + 1 :]:
            pair_key = f"{first}|{second}"
            if pair_key not in overlap:
                continue
            from_patterns = sum(
                pattern["count"]
                for pattern in patterns
                if first in pattern["modalities"]
                and second in pattern["modalities"]
            )
            errors.check(
                overlap[pair_key] == from_patterns,
                _COUNTS_CODE,
                f"pairwise_overlap[{pair_key!r}]={overlap[pair_key]} != "
                f"pattern-derived overlap={from_patterns}",
            )
            if first in valid_by and second in valid_by:
                errors.check(
                    overlap[pair_key] <= min(valid_by[first], valid_by[second]),
                    _COUNTS_CODE,
                    f"pairwise_overlap[{pair_key!r}]={overlap[pair_key]} > "
                    f"min(valid {first!r}, valid {second!r})="
                    f"{min(valid_by[first], valid_by[second])}",
                )
    coverage: dict[str, float | None] = report["pairwise_coverage"]
    expected_coverage_keys = {
        f"{first}->{second}"
        for first in modalities
        for second in modalities
        if first != second
    }
    if set(coverage) != expected_coverage_keys:
        errors.add(
            _MODALITY_SET_CODE,
            f"pairwise_coverage keys {sorted(coverage)} do not equal the "
            f"directed modality pairs {sorted(expected_coverage_keys)}",
        )
    rank = {name: position for position, name in enumerate(modalities)}
    for first in modalities:
        for second in modalities:
            if first == second:
                continue
            cov_key = f"{first}->{second}"
            pair_key = (
                f"{first}|{second}"
                if rank[first] < rank[second]
                else f"{second}|{first}"
            )
            if cov_key in coverage and pair_key in overlap and first in valid_by:
                _check_fraction(
                    errors,
                    f"pairwise_coverage[{cov_key!r}]",
                    coverage[cov_key],
                    overlap[pair_key],
                    valid_by[first],
                )
    for modality in modalities:
        if modality in report["complete_coverage"] and modality in valid_by:
            _check_fraction(
                errors,
                f"complete_coverage[{modality!r}]",
                report["complete_coverage"][modality],
                intersection,
                valid_by[modality],
            )

    retention: dict[str, Any] = report["retention_preview"]
    errors.check(
        retention["intersection_retained"] == intersection,
        _COUNTS_CODE,
        f"retention_preview.intersection_retained="
        f"{retention['intersection_retained']} != intersection={intersection}",
    )
    errors.check(
        retention["union_retained"] == union,
        _COUNTS_CODE,
        f"retention_preview.union_retained={retention['union_retained']} "
        f"!= union={union}",
    )
    _check_fraction(
        errors,
        "retention_preview.intersection_retention",
        retention["intersection_retention"],
        intersection,
        union,
    )

    # Overlap graph must agree with the pairwise overlaps.
    graph: dict[str, Any] = report["overlap_graph"]
    expected_disconnected = {
        frozenset((first, second))
        for index, first in enumerate(modalities)
        for second in modalities[index + 1 :]
        if overlap.get(f"{first}|{second}") == 0
    }
    actual_disconnected: set[frozenset[str]] = set()
    for pair in graph["disconnected_pairs"]:
        _check_modality_keys(
            errors,
            "overlap_graph.disconnected_pairs",
            set(pair),
            modality_set,
            exact=False,
        )
        errors.check(
            len(set(pair)) == 2,
            _COUNTS_CODE,
            f"overlap_graph disconnected pair {pair} is not two distinct "
            "modalities",
        )
        actual_disconnected.add(frozenset(pair))
    errors.check(
        actual_disconnected == expected_disconnected
        and len(graph["disconnected_pairs"]) == len(expected_disconnected),
        _COUNTS_CODE,
        "overlap_graph.disconnected_pairs does not match the zero "
        "pairwise overlaps",
    )
    adjacency: dict[str, set[str]] = {name: set() for name in modalities}
    for index, first in enumerate(modalities):
        for second in modalities[index + 1 :]:
            if overlap.get(f"{first}|{second}", 0) > 0:
                adjacency[first].add(second)
                adjacency[second].add(first)
    visited: set[str] = set()
    stack = [modalities[0]]
    while stack:
        node = stack.pop()
        if node in visited:
            continue
        visited.add(node)
        stack.extend(adjacency[node] - visited)
    errors.check(
        graph["connected"] == (len(visited) == k),
        _COUNTS_CODE,
        f"overlap_graph.connected={graph['connected']} contradicts the "
        "pairwise overlaps",
    )

    # Identity diagnostics must agree with the counts.
    diagnostics: dict[str, Any] = report["identity_diagnostics"]
    for mismatch in diagnostics["type_family_mismatches"]:
        _check_modality_keys(
            errors,
            "identity_diagnostics.type_family_mismatches[].families_by_modality",
            set(mismatch["families_by_modality"]),
            modality_set,
            exact=False,
        )
    duplicate: dict[str, int] = diagnostics["duplicate_ambiguous"]
    errors.check(
        duplicate["keys"] == counts["duplicate_ambiguous_keys"],
        _COUNTS_CODE,
        f"identity_diagnostics.duplicate_ambiguous.keys={duplicate['keys']} "
        f"!= counts.duplicate_ambiguous_keys="
        f"{counts['duplicate_ambiguous_keys']}",
    )
    errors.check(
        (duplicate["keys"] == 0) == (duplicate["rows"] == 0)
        and duplicate["rows"] >= 2 * duplicate["keys"],
        _COUNTS_CODE,
        f"duplicate_ambiguous keys={duplicate['keys']} rows="
        f"{duplicate['rows']} is impossible (each duplicate group has "
        "at least two rows)",
    )
    errors.check(
        diagnostics["missing_identity"]["rows"] == counts["missing_identity_rows"],
        _COUNTS_CODE,
        f"identity_diagnostics.missing_identity.rows="
        f"{diagnostics['missing_identity']['rows']} != "
        f"counts.missing_identity_rows={counts['missing_identity_rows']}",
    )
    # Exact row partition (R1 P3-02): every raw row is exactly one of
    # a valid identity's single row, a duplicate-ambiguous row, or a
    # missing-identity row. A "<=" check would let rows vanish.
    partition = (
        sum(valid_by.values())
        + duplicate["rows"]
        + counts["missing_identity_rows"]
    )
    errors.check(
        partition == counts["raw_observations"],
        _COUNTS_CODE,
        f"valid rows ({sum(valid_by.values())}) + duplicate-ambiguous "
        f"rows ({duplicate['rows']}) + missing-identity rows "
        f"({counts['missing_identity_rows']}) = {partition} != "
        f"raw_observations={counts['raw_observations']}; rows must "
        "partition exactly",
    )

    # --- row accounting --------------------------------------------------
    accounting: dict[str, int] = report["row_accounting"]
    errors.check(
        accounting["input_rows"] == counts["raw_observations"],
        _ROW_ACCOUNTING_CODE,
        f"row_accounting.input_rows={accounting['input_rows']} != "
        f"counts.raw_observations={counts['raw_observations']}",
    )
    errors.check(
        accounting["classified_rows"] + accounting["unaccounted_rows"]
        == accounting["input_rows"],
        _ROW_ACCOUNTING_CODE,
        f"classified_rows={accounting['classified_rows']} + "
        f"unaccounted_rows={accounting['unaccounted_rows']} != "
        f"input_rows={accounting['input_rows']}",
    )
    errors.check(
        accounting["unaccounted_rows"] == 0,
        _ROW_ACCOUNTING_CODE,
        f"row_accounting.unaccounted_rows={accounting['unaccounted_rows']} "
        "!= 0; every input row must be classified exactly once",
    )

    # --- batch coverage ----------------------------------------------------
    batch: list[dict[str, Any]] = report["batch_coverage"]
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    seen_batch_rows: set[tuple[str, str, str]] = set()
    for entry in batch:
        # R1 P3-02: one row per (modality, strata_field, strata_value).
        batch_key = (
            entry["modality"],
            entry["strata_field"],
            entry["strata_value"],
        )
        errors.check(
            batch_key not in seen_batch_rows,
            _COUNTS_CODE,
            f"duplicate batch_coverage row for modality "
            f"{entry['modality']!r}, strata_field "
            f"{entry['strata_field']!r}, strata_value "
            f"{entry['strata_value']!r}",
        )
        seen_batch_rows.add(batch_key)
        _check_modality_keys(
            errors,
            "batch_coverage[].modality",
            {entry["modality"]},
            modality_set,
            exact=False,
        )
        grouped.setdefault((entry["modality"], entry["strata_field"]), []).append(
            entry
        )
        errors.check(
            entry["complete_identities"]
            <= entry["paired_identities"]
            <= entry["valid_identities"]
            <= entry["raw_rows"],
            _COUNTS_CODE,
            f"batch_coverage entry {entry['modality']!r}/"
            f"{entry['strata_field']!r}/{entry['strata_value']!r} violates "
            "complete <= paired <= valid <= raw_rows",
        )
        _check_fraction(
            errors,
            f"batch_coverage complete_coverage for {entry['modality']!r}/"
            f"{entry['strata_value']!r}",
            entry["complete_coverage"],
            entry["complete_identities"],
            entry["valid_identities"],
        )
        _check_fraction(
            errors,
            f"batch_coverage paired_coverage for {entry['modality']!r}/"
            f"{entry['strata_value']!r}",
            entry["paired_coverage"],
            entry["paired_identities"],
            entry["valid_identities"],
        )
    for (modality, strata_field), entries in grouped.items():
        if modality not in modality_set:
            continue
        label = f"batch_coverage[{modality!r}/{strata_field!r}]"
        if modality in raw_by:
            errors.check(
                sum(entry["raw_rows"] for entry in entries) == raw_by[modality],
                _COUNTS_CODE,
                f"{label} raw_rows sum != raw_by_modality[{modality!r}]="
                f"{raw_by[modality]}",
            )
        if modality in valid_by:
            errors.check(
                sum(entry["valid_identities"] for entry in entries)
                == valid_by[modality],
                _COUNTS_CODE,
                f"{label} valid_identities sum != "
                f"valid_by_modality[{modality!r}]={valid_by[modality]}",
            )
        errors.check(
            sum(entry["complete_identities"] for entry in entries) == intersection,
            _COUNTS_CODE,
            f"{label} complete_identities sum != intersection={intersection}",
        )
        errors.check(
            sum(entry["paired_identities"] for entry in entries)
            == paired_from_patterns[modality],
            _COUNTS_CODE,
            f"{label} paired_identities sum != pattern-derived paired "
            f"count={paired_from_patterns[modality]}",
        )

    # --- metadata audit ------------------------------------------------------
    privacy: dict[str, bool] = report["privacy"]
    for entry in report["metadata_audit"]:
        field = entry["field"]
        key_sets = {
            name: set(entry[name])
            for name in (
                "dtypes_by_modality",
                "type_families_by_modality",
                "missing_fractions",
            )
        }
        for name, keys in key_sets.items():
            _check_modality_keys(
                errors,
                f"metadata_audit[{field!r}].{name}",
                keys,
                modality_set,
                exact=False,
            )
        errors.check(
            len({frozenset(keys) for keys in key_sets.values()}) == 1,
            _MODALITY_SET_CODE,
            f"metadata_audit[{field!r}] per-modality sections name "
            "different modality sets",
        )
        for modality, fraction in entry["missing_fractions"].items():
            if modality in raw_by:
                errors.check(
                    (fraction is None) == (raw_by[modality] == 0),
                    _COUNTS_CODE,
                    f"metadata_audit[{field!r}].missing_fractions"
                    f"[{modality!r}]={fraction!r} must be null exactly when "
                    f"the modality has no raw rows (raw={raw_by[modality]})",
                )
        for example in entry.get("conflict_examples", []):
            _check_modality_keys(
                errors,
                f"metadata_audit[{field!r}].conflict_examples[]."
                "values_by_modality",
                set(example["values_by_modality"]),
                modality_set,
                exact=False,
            )

    # --- privacy consistency ---------------------------------------------------
    # The schema admits no row-id-bearing section in the report itself
    # (observations are a separate opt-in export), so the in-report
    # raw-value surface is conflict examples plus strata labels.
    examples_present = any(
        entry.get("conflict_examples") for entry in report["metadata_audit"]
    )
    errors.check(
        privacy["raw_metadata_values_included"] or not examples_present,
        _PRIVACY_CODE,
        "privacy.raw_metadata_values_included=false but metadata_audit "
        "carries conflict_examples with raw values",
    )
    errors.check(
        not privacy["raw_metadata_values_included"]
        or all(
            "conflict_examples" in entry for entry in report["metadata_audit"]
        ),
        _PRIVACY_CODE,
        "privacy.raw_metadata_values_included=true but metadata_audit "
        "entries lack conflict_examples sections",
    )
    errors.check(
        privacy["strata_labels_included"] == bool(batch),
        _PRIVACY_CODE,
        f"privacy.strata_labels_included={privacy['strata_labels_included']} "
        f"but batch_coverage is {'present' if batch else 'empty'}",
    )

    # --- mandatory limitation notice -------------------------------------------
    errors.check(
        any(
            all(part in note for part in _MANDATORY_NOTICE_PARTS)
            for note in report["limitations"]
        ),
        _LIMITATION_CODE,
        "limitations lack the mandatory preflight-only / "
        "not-a-model-registration-validation notice",
    )

    errors.raise_if_any()
