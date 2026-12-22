"""Data contracts for ModalityMap (P060, T002).

This module freezes the shared vocabulary of the whole pipeline: enums,
immutable input/config/result dataclasses, and the error taxonomy. It
contains no pairing or auditing business logic beyond structural
validation helpers; T004-T007 implement the algorithms against these
shapes, and the independent test oracle mirrors them.

Typed-key contract (implemented by the T004 identity builder and mirrored
by the independent oracle in ``tests/oracle/reference_pairing.py``):

* Identity keys are STRICTLY typed. Every key component is encoded as a
  ``(type_tag, value)`` pair, so the integer ``1``, the float ``1.0``,
  the string ``"1"`` and the boolean ``True`` are four distinct key
  components and never pair with each other. NumPy integer/floating/
  boolean scalars encode as their Python counterparts.
* Missing identity components are: ``None``, any NaN-like value
  (float/NumPy NaN, ``Decimal`` NaN/sNaN, complex with a NaN
  component), NaT (datetime or timedelta), ``pandas.NA``, the empty
  string, and (under TRIM normalization) strings that trim to empty.
  A row with any missing component is ``MISSING_IDENTITY`` and never
  enters a pairing set. The same NaN-like/NaT set is null in metadata
  comparison (where the empty string stays a value) and missing in
  strata bucketing.
* Exotic-type token families (FIX-P060-08; identity tags, with the
  frozen ``TypeFamily`` reporting family in parentheses): ``bool``
  (boolean), ``int`` exact at any magnitude (integer), ``float``
  exact binary (numeric), ``decimal`` exact ``Fraction`` (numeric),
  ``complex`` exact components (numeric), ``str`` (string), ``bytes``
  distinct from ``str`` (string), ``date`` calendar date (datetime),
  ``datetime`` instant (datetime), ``timedelta`` exact duration
  (datetime), ``other:<type>`` for anything else hashable (string).
  Reporting families are coarse because the report schema enum is
  frozen; equality always uses the finer token. Datetimes tokenize
  by instant in exact nanoseconds: tz-aware values convert to UTC,
  naive values read on the same UTC epoch scale (naive midnight
  pairs with ``00:00Z``), and a ``date`` (or day-or-coarser
  ``np.datetime64``, read as its period-start date) is a distinct
  family from a datetime at midnight. Timedeltas
  (``timedelta``/``pd.Timedelta``/``np.timedelta64`` any unit)
  tokenize by exact nanosecond duration. Metadata comparison is
  exact-numeric across int/float/``Decimal`` (``1 == 1.0 ==
  Decimal(1)``; ``2**53 + 1`` conflicts with ``float(2**53)``;
  ``Decimal("0.1")`` conflicts with float ``0.1``) while bool, str,
  bytes, complex, datetime (date = midnight) and timedelta keep
  distinct tags.
* TRIM normalization strips leading/trailing whitespace from string
  components only; non-string components are unchanged. EXACT leaves
  every component untouched (so a whitespace-only string is a valid,
  if odd, key component under EXACT). No case folding, no fuzzy
  matching, no numeric coercion is ever applied.
* If one identity field position shows different type families across
  modalities (e.g. integer in RNA, string in ATAC), that is a
  reportable diagnostic recorded in
  ``IdentityIndex.type_family_mismatches`` -- never silently coerced
  into a match.
* Within one modality, a composite key carried by more than one row is
  ``DUPLICATE_AMBIGUOUS``: the key is excluded from that modality's
  valid set (fail-closed) while every raw row stays in row accounting.
"""

from __future__ import annotations

from collections.abc import Hashable, Sequence
from dataclasses import dataclass, field
from enum import StrEnum

import pandas as pd  # type: ignore[import-untyped]

__all__ = [
    "MAX_CONFLICT_EXAMPLES",
    "MAX_MODALITIES",
    "MIN_MODALITIES",
    "OBS_NAMES_FIELD",
    "BatchCoverage",
    "BatchCoverageEntry",
    "ConfigError",
    "ConflictExample",
    "Expectation",
    "FieldAudit",
    "IdentityConfig",
    "IdentityIndex",
    "IdentitySource",
    "InputError",
    "MembershipClass",
    "MembershipPattern",
    "MetadataAudit",
    "ModalityInput",
    "ModalityMapError",
    "Normalization",
    "PairingResult",
    "ReasonCode",
    "RowAccounting",
    "RowRecord",
    "RowStatus",
    "RunConfig",
    "SchemaError",
    "TypeFamily",
    "TypeFamilyMismatch",
    "TypedKey",
    "validate_identity_config",
    "validate_modalities",
    "validate_shared_field_map",
    "validate_strata_field_map",
]

#: Field name that always refers to a modality's ``obs_names`` values,
#: whether the identity source is OBS_NAMES or OBS_COLUMNS.
OBS_NAMES_FIELD = "obs_names"

MIN_MODALITIES = 2
MAX_MODALITIES = 3

#: Cap on per-field metadata conflict examples kept in a MetadataAudit.
MAX_CONFLICT_EXAMPLES = 5

#: A strictly typed identity key: one ``(type_tag, value)`` pair per
#: identity field, e.g. ``(("str", "s1"), ("str", "BC1"))``.
TypedKey = tuple[tuple[str, Hashable], ...]


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class ModalityMapError(Exception):
    """Base error carrying a stable machine-readable ``code``."""

    code = "MM_ERROR"

    def __init__(self, message: str, code: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        if code is not None:
            self.code = code


class ConfigError(ModalityMapError):
    """Invalid run/identity configuration (raised before any analysis)."""

    code = "MM_CONFIG"


class InputError(ModalityMapError):
    """Malformed or unsupported input data."""

    code = "MM_INPUT"


class SchemaError(ModalityMapError):
    """A report object failed the modalitymap.report/v1 schema."""

    code = "MM_SCHEMA"


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class IdentitySource(StrEnum):
    OBS_NAMES = "obs_names"
    OBS_COLUMNS = "obs_columns"


class Normalization(StrEnum):
    EXACT = "exact"
    TRIM = "trim"


class Expectation(StrEnum):
    FULLY_PAIRED = "fully_paired"
    MOSAIC = "mosaic"


class MembershipClass(StrEnum):
    COMPLETE = "complete"
    PARTIAL_PAIRED = "partial_paired"
    MODALITY_ONLY = "modality_only"


class RowStatus(StrEnum):
    VALID = "valid"
    DUPLICATE_AMBIGUOUS = "duplicate_ambiguous"
    MISSING_IDENTITY = "missing_identity"


class ReasonCode(StrEnum):
    OK = "ok"
    DUPLICATE_KEY = "duplicate_key"
    MISSING_COMPONENT = "missing_component"


class TypeFamily(StrEnum):
    """Observed value type families for metadata auditing (book section 5.8)."""

    BOOLEAN = "boolean"
    INTEGER = "integer"
    NUMERIC = "numeric"
    STRING = "string"
    CATEGORICAL = "categorical"
    DATETIME = "datetime"
    MIXED = "mixed"
    NULL = "null"


# ---------------------------------------------------------------------------
# Inputs and configuration
# ---------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class ModalityInput:
    """One modality's observation metadata extracted from a data file.

    ``eq=False`` because ``obs`` is a DataFrame (elementwise equality is
    not a boolean); identity semantics are the safe default here.
    """

    name: str
    source_path: str
    obs_names: Sequence[object]
    obs: pd.DataFrame
    n_vars: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise InputError(
                "modality name must be a non-empty string",
                code="MM_INPUT_MODALITY_NAME",
            )
        if len(self.obs_names) != len(self.obs):
            raise InputError(
                f"modality {self.name!r}: obs_names length {len(self.obs_names)} "
                f"!= obs rows {len(self.obs)}",
                code="MM_INPUT_OBS_LENGTH_MISMATCH",
            )

    @property
    def n_obs(self) -> int:
        return len(self.obs)


@dataclass(frozen=True)
class IdentityConfig:
    """How composite identity keys are built, per modality.

    ``fields_by_modality`` lists the ordered identity fields for each
    modality. The field name ``"obs_names"`` always refers to the
    modality's obs_names; any other field names an ``obs`` column.
    With source OBS_NAMES every modality's field list must contain
    ``"obs_names"`` (extra fields act as scope, e.g. ``sample_id``).
    With source OBS_COLUMNS every modality needs at least one field
    (``"obs_names"`` remains available as a field name).
    """

    source: IdentitySource
    fields_by_modality: dict[str, list[str]]
    normalization: Normalization
    expectation: Expectation

    def __post_init__(self) -> None:
        if isinstance(self.source, str):
            object.__setattr__(self, "source", IdentitySource(self.source))
        if isinstance(self.normalization, str):
            object.__setattr__(self, "normalization", Normalization(self.normalization))
        if isinstance(self.expectation, str):
            object.__setattr__(self, "expectation", Expectation(self.expectation))

    def scope_fields(self, modality: str) -> list[str]:
        """Identity fields other than obs_names (the scope fields)."""
        return [f for f in self.fields_by_modality[modality] if f != OBS_NAMES_FIELD]


@dataclass(frozen=True)
class RunConfig:
    """A complete preflight run configuration.

    ``shared_field_map`` maps a logical metadata field to the concrete
    ``obs`` column per modality (only declared fields are ever compared).
    ``strata_field_map`` has the same shape for batch/sample coverage
    strata. ``include_row_ids`` defaults to False: exported reports are
    aggregate-only unless the user explicitly opts in to row-level IDs.
    """

    modalities: tuple[str, ...]
    identity: IdentityConfig
    shared_field_map: dict[str, dict[str, str]]
    strata_field_map: dict[str, dict[str, str]] = field(default_factory=dict)
    include_row_ids: bool = False
    run_id: str = "MM-RUN-001"

    def __post_init__(self) -> None:
        if not isinstance(self.modalities, tuple):
            object.__setattr__(self, "modalities", tuple(self.modalities))


# ---------------------------------------------------------------------------
# Identity index (filled by T004)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RowRecord:
    """Classification of one raw input row; every row gets exactly one."""

    modality: str
    row_index: int
    key: TypedKey | None
    status: RowStatus
    reason: ReasonCode


@dataclass(frozen=True)
class TypeFamilyMismatch:
    """One identity field position whose type families differ by modality.

    ``subtypes_by_modality`` (R1 P3-05) records the finer token
    subtypes (``date``/``datetime``/``bytes``/``str``) when modalities
    disagree within one reporting family -- e.g. calendar dates in one
    modality and datetimes in another, which share the DATETIME
    family but never pair. Empty when the family-level mismatch
    already says everything.
    """

    field_position: int
    field_names_by_modality: dict[str, str]
    families_by_modality: dict[str, tuple[TypeFamily, ...]]
    subtypes_by_modality: dict[str, tuple[str, ...]] = field(default_factory=dict)


@dataclass(frozen=True)
class IdentityIndex:
    """Per-modality identity resolution: valid keys, duplicates, missing."""

    modalities: tuple[str, ...]
    raw_counts: dict[str, int]
    valid_keys: dict[str, frozenset[TypedKey]]
    duplicate_groups: dict[str, dict[TypedKey, tuple[int, ...]]]
    missing_rows: dict[str, tuple[int, ...]]
    row_records: tuple[RowRecord, ...]
    type_family_mismatches: tuple[TypeFamilyMismatch, ...] = ()

    @property
    def duplicate_ambiguous_keys(self) -> int:
        """Total duplicate (modality, key) groups across modalities."""
        return sum(len(groups) for groups in self.duplicate_groups.values())

    @property
    def missing_identity_rows(self) -> int:
        return sum(len(rows) for rows in self.missing_rows.values())


# ---------------------------------------------------------------------------
# Pairing result (filled by T005)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RowAccounting:
    input_rows: int
    classified_rows: int
    unaccounted_rows: int


@dataclass(frozen=True)
class MembershipPattern:
    modalities: tuple[str, ...]
    count: int
    classification: MembershipClass


@dataclass(frozen=True)
class PairingResult:
    modalities: tuple[str, ...]
    modality_counts: dict[str, int]  # valid unique identities per modality
    raw_counts: dict[str, int]
    union_count: int
    intersection_count: int
    pairwise_overlap: dict[str, int]  # keys "a|b" with a before b in modality order
    pairwise_coverage: dict[str, float | None]  # keys "a->b": |Sa & Sb| / |Sa|
    membership_patterns: tuple[MembershipPattern, ...]
    complete_count: int
    partial_paired_count: int
    modality_only_count: int
    duplicate_ambiguous_keys: int
    missing_identity_rows: int
    overlap_graph_connected: bool
    disconnected_pairs: tuple[tuple[str, str], ...]
    row_accounting: RowAccounting

    @property
    def unique_valid_identities(self) -> int:
        return self.union_count

    @property
    def intersection_retention(self) -> float | None:
        if self.union_count == 0:
            return None
        return self.intersection_count / self.union_count


# ---------------------------------------------------------------------------
# Metadata audit (filled by T006)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ConflictExample:
    """One identity whose shared-field values disagree across modalities.

    Internal audit detail: exported reports must redact ``identity_key``
    and values unless the user opted in to row-level detail.
    """

    identity_key: TypedKey
    values_by_modality: dict[str, str]  # repr() of each modality's value


@dataclass(frozen=True)
class FieldAudit:
    logical_field: str
    columns_by_modality: dict[str, str]
    dtypes_by_modality: dict[str, str]
    type_families_by_modality: dict[str, tuple[TypeFamily, ...]]
    missing_counts: dict[str, int]
    missing_fractions: dict[str, float]
    value_conflict_count: int
    missingness_difference_count: int
    conflict_examples: tuple[ConflictExample, ...] = ()


@dataclass(frozen=True)
class MetadataAudit:
    fields: tuple[FieldAudit, ...]

    def by_field(self, logical_field: str) -> FieldAudit | None:
        for audit in self.fields:
            if audit.logical_field == logical_field:
                return audit
        return None


# ---------------------------------------------------------------------------
# Batch / strata coverage (filled by T006)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BatchCoverageEntry:
    modality: str
    strata_field: str  # logical strata field name
    strata_value: str  # string form of the strata value
    raw_rows: int
    valid_identities: int
    complete_identities: int
    paired_identities: int  # valid identities present in >= 2 modalities
    complete_coverage: float | None  # None when valid_identities == 0
    paired_coverage: float | None


@dataclass(frozen=True)
class BatchCoverage:
    entries: tuple[BatchCoverageEntry, ...]


# ---------------------------------------------------------------------------
# Structural validation helpers (used by modalitymap.config)
# ---------------------------------------------------------------------------


def validate_modalities(modalities: Sequence[str]) -> None:
    """Raise ConfigError unless 2-3 unique, separator-free modality names.

    Names containing ``|`` or ``->`` are rejected up front (T011
    P2-05): report keys join modality names with those separators
    (``a|b`` pairwise overlap, ``a->b`` directional coverage), so a
    name carrying one would make the keys ambiguous or fail schema
    validation only after the whole pipeline ran. This check runs at
    run assembly for every name source -- explicit config, CLI
    ``--modality`` names, and file-derived names (``.h5mu`` modality
    keys) alike -- because every entry point validates the assembled
    modality tuple before analysis.
    """
    if not MIN_MODALITIES <= len(modalities) <= MAX_MODALITIES:
        raise ConfigError(
            f"expected {MIN_MODALITIES}-{MAX_MODALITIES} modalities, got {len(modalities)}",
            code="MM_CONFIG_MODALITY_COUNT",
        )
    for name in modalities:
        if not isinstance(name, str) or not name:
            raise ConfigError(
                "modality names must be non-empty strings",
                code="MM_CONFIG_MODALITY_NAME",
            )
        if "|" in name or "->" in name:
            raise ConfigError(
                f"modality name {name!r} must not contain '|' or '->': "
                "report keys join modality names with those separators "
                "(pairwise overlap 'a|b', directional coverage 'a->b'), "
                "so such a name would make the keys ambiguous; rename "
                "the modality",
                code="MM_CONFIG_MODALITY_NAME_SEPARATOR",
            )
    if len(set(modalities)) != len(modalities):
        raise ConfigError(
            "modality names must be unique",
            code="MM_CONFIG_DUPLICATE_MODALITY",
        )


def validate_identity_config(config: IdentityConfig, modalities: Sequence[str]) -> None:
    """Raise ConfigError unless the identity config fits ``modalities``."""
    modality_set = set(modalities)
    field_modalities = set(config.fields_by_modality)
    missing = modality_set - field_modalities
    if missing:
        raise ConfigError(
            f"identity fields missing for modalities: {sorted(missing)}",
            code="MM_CONFIG_IDENTITY_FIELDS_MISSING_MODALITY",
        )
    unknown = field_modalities - modality_set
    if unknown:
        raise ConfigError(
            f"identity fields given for unknown modalities: {sorted(unknown)}",
            code="MM_CONFIG_IDENTITY_FIELDS_UNKNOWN_MODALITY",
        )
    for modality in modalities:
        fields = config.fields_by_modality[modality]
        for name in fields:
            if not isinstance(name, str) or not name:
                raise ConfigError(
                    f"modality {modality!r}: identity field names must be non-empty strings",
                    code="MM_CONFIG_IDENTITY_FIELD_NAME",
                )
        if len(set(fields)) != len(fields):
            raise ConfigError(
                f"modality {modality!r}: duplicate identity fields {fields}",
                code="MM_CONFIG_IDENTITY_FIELD_NAME",
            )
        if config.source is IdentitySource.OBS_COLUMNS and not fields:
            raise ConfigError(
                f"modality {modality!r}: OBS_COLUMNS identity needs at least one field",
                code="MM_CONFIG_IDENTITY_FIELDS_EMPTY",
            )
        if config.source is IdentitySource.OBS_NAMES and OBS_NAMES_FIELD not in fields:
            raise ConfigError(
                f"modality {modality!r}: OBS_NAMES identity must include "
                f"the {OBS_NAMES_FIELD!r} field",
                code="MM_CONFIG_IDENTITY_OBS_NAMES_REQUIRED",
            )
    # T011 P2-04: per-modality field mapping is a feature (book
    # section 3.4), but keys of different arity can never pair, so a
    # length mismatch is a configuration error, not a silent
    # "no overlap" result.
    arities = {
        modality: len(config.fields_by_modality[modality]) for modality in modalities
    }
    if len(set(arities.values())) > 1:
        detail = ", ".join(
            f"{modality!r} has {arity} field(s)"
            for modality, arity in arities.items()
        )
        raise ConfigError(
            "identity field arity must be identical across modalities "
            f"({detail}); keys built from different numbers of fields "
            "can never pair -- align the per-modality identity fields "
            "(including any scope fields)",
            code="MM_CONFIG_IDENTITY_ARITY_MISMATCH",
        )


def _validate_field_map(
    field_map: dict[str, dict[str, str]],
    modalities: Sequence[str],
    *,
    kind: str,
    min_modalities: int,
) -> None:
    modality_set = set(modalities)
    for logical_field, per_modality in field_map.items():
        if not isinstance(logical_field, str) or not logical_field:
            raise ConfigError(
                f"{kind} logical field names must be non-empty strings",
                code=f"MM_CONFIG_{kind.upper()}_FIELD_NAME",
            )
        unknown = set(per_modality) - modality_set
        if unknown:
            raise ConfigError(
                f"{kind} field {logical_field!r} maps unknown modalities: {sorted(unknown)}",
                code=f"MM_CONFIG_{kind.upper()}_FIELD_MODALITIES",
            )
        if len(per_modality) < min_modalities:
            raise ConfigError(
                f"{kind} field {logical_field!r} must map at least "
                f"{min_modalities} modalities, got {len(per_modality)}",
                code=f"MM_CONFIG_{kind.upper()}_FIELD_MODALITIES",
            )
        for modality, column in per_modality.items():
            if not isinstance(column, str) or not column:
                raise ConfigError(
                    f"{kind} field {logical_field!r} modality {modality!r}: "
                    "column names must be non-empty strings",
                    code=f"MM_CONFIG_{kind.upper()}_FIELD_COLUMN",
                )


def validate_shared_field_map(
    shared_field_map: dict[str, dict[str, str]], modalities: Sequence[str]
) -> None:
    """Shared fields must map >= 2 known modalities to named columns."""
    _validate_field_map(shared_field_map, modalities, kind="shared", min_modalities=2)


def validate_strata_field_map(
    strata_field_map: dict[str, dict[str, str]], modalities: Sequence[str]
) -> None:
    """Strata fields must map >= 1 known modality to a named column."""
    _validate_field_map(strata_field_map, modalities, kind="strata", min_modalities=1)
