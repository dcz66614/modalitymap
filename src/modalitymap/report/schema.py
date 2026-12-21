"""Embedded modalitymap.report/v1 schema and validation (P060, T007).

The schema dict below is an embedded copy of
``schemas/modalitymap.report.v1.schema.json`` (as amended by ADR-001)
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

#: Embedded copy of schemas/modalitymap.report.v1.schema.json (ADR-001).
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
            'required': ['source', 'scope_fields', 'normalization'],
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
                            'type': 'number',
                        },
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
            },
            'required': ['raw_ids_included', 'raw_metadata_values_included'],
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
