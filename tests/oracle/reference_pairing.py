"""Independent reference oracle for ModalityMap pairing (P060, T002).

Written directly from PROJECT_BOOK section 5 with naive Counter/set/
tuple logic. It deliberately does NOT import the production identity,
pairing, coverage or metadata modules (``modalitymap.core.identity``,
``modalitymap.core.pairing``, ``modalitymap.core.coverage``,
``modalitymap.core.metadata``); only the frozen data contracts in
``modalitymap.core.types`` are shared, so production code (T004-T006)
can be checked against this oracle field by field.

Rules implemented (book sections 5.1-5.8):

* Identity keys are strictly typed ``(type_tag, value)`` tuples: int 1,
  float 1.0, string "1" and bool True are distinct components.
* Missing components (None / NaN / NaT / pandas NA / empty string /
  trim-to-empty under TRIM) make the row MISSING_IDENTITY.
* A key carried by >1 row in one modality is DUPLICATE_AMBIGUOUS and
  excluded from that modality's valid set; rows stay in accounting.
* Union/intersection/pairwise/membership follow set arithmetic over
  the valid sets; row accounting classifies every raw row.
* Metadata comparison (section 5.8): null vs null is no conflict;
  null vs non-null is a missingness difference; numeric comparison is
  exact across int/float/``Decimal`` (1 == 1.0 == Decimal(1), but
  2**53+1 != float(2**53) and Decimal("0.1") != float 0.1); string
  "1" != numeric 1; bool != int; bytes != str; complex compares by
  exact components; timedeltas by exact duration; datetime-family
  values (``datetime`` / ``date`` / pandas ``Timestamp`` /
  ``np.datetime64``) compare by instant, so different spellings of
  one instant agree (a ``date`` is midnight of that day;
  ``np.datetime64`` units are immaterial) while NaT stays a metadata
  null. Identity datetimes also tokenize by instant (tz-aware to
  UTC, naive on the UTC scale) but a calendar ``date`` is a distinct
  family from a datetime at midnight; any NaN-like value (including
  ``Decimal`` NaN) is missing/null everywhere (FIX-P060-08).
"""

from __future__ import annotations

import calendar
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import date, datetime, timedelta
from decimal import Decimal
from fractions import Fraction
from typing import Protocol

import numpy as np
import pandas as pd

from modalitymap.core.types import (
    MAX_CONFLICT_EXAMPLES,
    OBS_NAMES_FIELD,
    ConflictExample,
    FieldAudit,
    IdentityConfig,
    IdentityIndex,
    InputError,
    MembershipClass,
    MembershipPattern,
    MetadataAudit,
    Normalization,
    PairingResult,
    ReasonCode,
    RowAccounting,
    RowRecord,
    RowStatus,
    TypedKey,
    TypeFamily,
    TypeFamilyMismatch,
)

__all__ = [
    "reference_identity_index",
    "reference_metadata",
    "reference_pairing",
]

_FAMILY_RANK: dict[TypeFamily, int] = {
    family: rank
    for rank, family in enumerate(
        (
            TypeFamily.BOOLEAN,
            TypeFamily.INTEGER,
            TypeFamily.NUMERIC,
            TypeFamily.STRING,
            TypeFamily.CATEGORICAL,
            TypeFamily.DATETIME,
            TypeFamily.MIXED,
            TypeFamily.NULL,
        )
    )
}


class _TableLike(Protocol):
    name: str
    obs_names: Sequence[object]
    obs: pd.DataFrame


# ---------------------------------------------------------------------------
# Value classification helpers (section 5.1 / 5.8)
# ---------------------------------------------------------------------------


def _is_null(value: object) -> bool:
    if value is None or value is pd.NA or value is pd.NaT:
        return True
    if isinstance(value, (float, np.floating)) and math.isnan(float(value)):
        return True
    if isinstance(value, Decimal) and value.is_nan():
        return True
    if isinstance(value, (complex, np.complexfloating)):
        return math.isnan(float(value.real)) or math.isnan(float(value.imag))
    # np.datetime64("NaT") / np.timedelta64("NaT") are scalars distinct
    # from pd.NaT; every NaT is missing/null, never a key.
    if isinstance(value, (np.datetime64, np.timedelta64)) and bool(np.isnat(value)):
        return True
    return False


def _normalize_string(value: str, normalization: Normalization) -> str:
    return value.strip() if normalization is Normalization.TRIM else value


# Seconds per NumPy time unit, as exact Fractions (mean year/month
# lengths are NumPy's timedelta definitions).
_SECONDS_PER_UNIT: dict[str, Fraction] = {
    "Y": Fraction(31_556_952),
    "M": Fraction(2_629_746),
    "W": Fraction(604_800),
    "D": Fraction(86_400),
    "h": Fraction(3_600),
    "m": Fraction(60),
    "s": Fraction(1),
    "ms": Fraction(1, 1_000),
    "us": Fraction(1, 1_000_000),
    "ns": Fraction(1, 1_000_000_000),
    "ps": Fraction(1, 1_000_000_000_000),
    "fs": Fraction(1, 1_000_000_000_000_000),
    "as": Fraction(1, 1_000_000_000_000_000_000),
}
_DAY_OR_COARSER = ("Y", "M", "W", "D")


def _np_count(value: np.datetime64 | np.timedelta64) -> int:
    return int(np.asarray(value).view(np.int64).item())


def _duration_ns(value: timedelta | np.timedelta64) -> Fraction | str:
    """Exact duration in nanoseconds."""
    if isinstance(value, np.timedelta64):
        unit, multiple = np.datetime_data(value.dtype)
        if unit not in _SECONDS_PER_UNIT:
            return str(value)
        seconds = _np_count(value) * multiple * _SECONDS_PER_UNIT[unit]
        return seconds * 1_000_000_000
    if isinstance(value, pd.Timedelta):
        # Oracle's own exact path (R1 P3-01 lockstep): field
        # arithmetic over days/seconds/microseconds/nanoseconds is
        # exact at every magnitude, including the sub-microsecond
        # part and non-ns-unit timedeltas beyond the int64-ns range
        # where .value raises OverflowError.
        return Fraction(
            ((value.days * 86_400 + value.seconds) * 1_000_000
             + value.microseconds) * 1_000 + value.nanoseconds
        )
    total_micros = (
        (value.days * 24 * 3600 + value.seconds) * 1_000_000 + value.microseconds
    )
    return Fraction(total_micros, 1_000) * 1_000_000


def _instant_ns(value: datetime | date | np.datetime64) -> Fraction | str:
    """Exact instant in nanoseconds since the epoch (UTC scale)."""
    if isinstance(value, np.datetime64):
        unit, multiple = np.datetime_data(value.dtype)
        if unit in _DAY_OR_COARSER:
            try:
                days = _np_count(value.astype("datetime64[D]"))
            except (ValueError, OverflowError):
                return str(value)
            return Fraction(days * 86_400 * 1_000_000_000)
        if unit not in _SECONDS_PER_UNIT:
            return str(value)
        seconds = _np_count(value) * multiple * _SECONDS_PER_UNIT[unit]
        return seconds * 1_000_000_000
    if isinstance(value, datetime):
        epoch_seconds = calendar.timegm(value.timetuple())
        micros = epoch_seconds * 1_000_000 + value.microsecond
        ns = micros * 1_000 + int(getattr(value, "nanosecond", 0))
        offset = value.utcoffset()
        if offset is not None:
            offset_seconds = offset.days * 86_400 + offset.seconds
            ns -= offset_seconds * 1_000_000_000 + offset.microseconds * 1_000
        return Fraction(ns)
    days = value.toordinal() - date(1970, 1, 1).toordinal()
    return Fraction(days * 86_400 * 1_000_000_000)


def _exact_part(value: float | Decimal) -> Fraction | str:
    """Exact payload for one float/Decimal (NaN already excluded)."""
    if isinstance(value, Decimal):
        if value.is_infinite():
            return "Infinity" if value > 0 else "-Infinity"
        return Fraction(value)
    number = float(value)
    if math.isinf(number):
        return "Infinity" if number > 0 else "-Infinity"
    return Fraction(number)


def _encode_component(
    value: object, normalization: Normalization
) -> tuple[str, object] | None:
    """Encode one identity component; None means the component is missing."""
    if _is_null(value):
        return None
    if isinstance(value, (bool, np.bool_)):
        return ("bool", bool(value))
    # Before int: np.timedelta64 is an np.integer subclass.
    if isinstance(value, (timedelta, np.timedelta64)):
        return ("timedelta", _duration_ns(value))
    if isinstance(value, (datetime, date, np.datetime64)):
        date_like = (
            np.datetime_data(value.dtype)[0] in _DAY_OR_COARSER
            if isinstance(value, np.datetime64)
            else isinstance(value, date) and not isinstance(value, datetime)
        )
        return ("date" if date_like else "datetime", _instant_ns(value))
    if isinstance(value, (int, np.integer)):
        return ("int", int(value))
    if isinstance(value, (float, np.floating)):
        return ("float", float(value))
    if isinstance(value, Decimal):
        return ("decimal", _exact_part(value))
    if isinstance(value, (complex, np.complexfloating)):
        return (
            "complex",
            (_exact_part(float(value.real)), _exact_part(float(value.imag))),
        )
    if isinstance(value, str):
        text = _normalize_string(value, normalization)
        if text == "":
            return None
        return ("str", text)
    if isinstance(value, (bytes, np.bytes_)):
        return ("bytes", bytes(value))
    try:
        hash(value)
    except TypeError:
        raise InputError(
            f"unhashable identity component of type {type(value).__name__}",
            code="MM_INPUT_UNHASHABLE_IDENTITY",
        ) from None
    return (f"other:{type(value).__name__}", value)


def _value_family(value: object) -> TypeFamily:
    if _is_null(value):
        return TypeFamily.NULL
    if isinstance(value, (bool, np.bool_)):
        return TypeFamily.BOOLEAN
    if isinstance(value, (timedelta, np.timedelta64, datetime, date, np.datetime64)):
        return TypeFamily.DATETIME
    if isinstance(value, (int, np.integer)):
        return TypeFamily.INTEGER
    if isinstance(value, (float, np.floating, Decimal, complex, np.complexfloating)):
        return TypeFamily.NUMERIC
    return TypeFamily.STRING


def _families_of(values: Sequence[object], *, categorical: bool) -> tuple[TypeFamily, ...]:
    non_null = [v for v in values if not _is_null(v)]
    if not non_null:
        return (TypeFamily.NULL,)
    if categorical:
        return (TypeFamily.CATEGORICAL,)
    families = {_value_family(v) for v in non_null}
    if len(families) > 1:
        families.add(TypeFamily.MIXED)
    return tuple(sorted(families, key=lambda fam: _FAMILY_RANK[fam]))


def _kind(value: object) -> str:
    """Comparison kind for metadata equality (finer than TypeFamily)."""
    if isinstance(value, (bool, np.bool_)):
        return "bool"
    if isinstance(value, (timedelta, np.timedelta64)):
        return "timedelta"
    if isinstance(value, (datetime, date, np.datetime64)):
        return "datetime"
    if isinstance(value, (int, np.integer, float, np.floating, Decimal)):
        return "num"
    if isinstance(value, (complex, np.complexfloating)):
        return "complex"
    if isinstance(value, str):
        return "str"
    if isinstance(value, (bytes, np.bytes_)):
        return "bytes"
    return f"other:{type(value).__name__}"


def _exact_numeric(value: object) -> Fraction | str:
    if isinstance(value, (int, np.integer)):
        return Fraction(int(value))
    assert isinstance(value, (float, np.floating, Decimal))
    return _exact_part(value if isinstance(value, Decimal) else float(value))


def _metadata_values_equal(left: object, right: object) -> bool:
    """Section 5.8 equality for two non-null metadata values."""
    kind = _kind(left)
    if kind != _kind(right):
        return False
    if kind == "num":
        return _exact_numeric(left) == _exact_numeric(right)
    if kind == "complex":
        assert isinstance(left, (complex, np.complexfloating))
        assert isinstance(right, (complex, np.complexfloating))
        return _exact_part(float(left.real)) == _exact_part(float(right.real)) and (
            _exact_part(float(left.imag)) == _exact_part(float(right.imag))
        )
    if kind == "datetime":
        assert isinstance(left, (datetime, date, np.datetime64))
        assert isinstance(right, (datetime, date, np.datetime64))
        return _instant_ns(left) == _instant_ns(right)
    if kind == "timedelta":
        assert isinstance(left, (timedelta, np.timedelta64))
        assert isinstance(right, (timedelta, np.timedelta64))
        return _duration_ns(left) == _duration_ns(right)
    if kind == "bool":
        return bool(left) == bool(right)  # type: ignore[arg-type]
    if kind == "bytes":
        return bytes(left) == bytes(right)  # type: ignore[arg-type]
    return bool(left == right)


def _field_value(table: _TableLike, field_name: str, row_index: int) -> object:
    if field_name == OBS_NAMES_FIELD:
        return table.obs_names[row_index]
    if field_name not in table.obs.columns:
        raise InputError(
            f"modality {table.name!r}: identity field {field_name!r} not in obs columns",
            code="MM_INPUT_IDENTITY_FIELD_MISSING",
        )
    return table.obs[field_name].iloc[row_index]


# ---------------------------------------------------------------------------
# Identity index (sections 5.1-5.2)
# ---------------------------------------------------------------------------


def reference_identity_index(
    tables: Sequence[_TableLike], identity_config: IdentityConfig
) -> IdentityIndex:
    """Build valid key sets, duplicate groups, missing rows, row records."""
    modalities = tuple(table.name for table in tables)
    raw_counts: dict[str, int] = {}
    valid_keys: dict[str, frozenset[TypedKey]] = {}
    duplicate_groups: dict[str, dict[TypedKey, tuple[int, ...]]] = {}
    missing_rows: dict[str, tuple[int, ...]] = {}
    row_records: list[RowRecord] = []
    families_at_position: dict[int, dict[str, set[TypeFamily]]] = {}
    # R1 P3-05 lockstep: finer token subtypes per position/modality.
    subtypes_at_position: dict[int, dict[str, set[str]]] = {}

    for table in tables:
        modality = table.name
        fields = identity_config.fields_by_modality[modality]
        n_rows = len(table.obs)
        raw_counts[modality] = n_rows

        row_keys: list[TypedKey | None] = []
        for row_index in range(n_rows):
            components: list[tuple[str, object]] = []
            missing = False
            for position, field_name in enumerate(fields):
                raw_value = _field_value(table, field_name, row_index)
                encoded = _encode_component(raw_value, identity_config.normalization)
                if encoded is None:
                    # Record families at every position, even after a
                    # missing component (R1 P3-05).
                    missing = True
                    continue
                components.append(encoded)
                families_at_position.setdefault(position, {}).setdefault(modality, set()).add(
                    _value_family(raw_value)
                )
                if encoded[0] in ("date", "datetime", "bytes", "str"):
                    subtypes_at_position.setdefault(position, {}).setdefault(
                        modality, set()
                    ).add(str(encoded[0]))
            row_keys.append(None if missing else tuple(components))

        counts = Counter(key for key in row_keys if key is not None)
        valid = frozenset(key for key, count in counts.items() if count == 1)
        valid_keys[modality] = valid

        groups: dict[TypedKey, tuple[int, ...]] = {}
        missing_indices: list[int] = []
        for row_index, key in enumerate(row_keys):
            if key is None:
                missing_indices.append(row_index)
                row_records.append(
                    RowRecord(
                        modality=modality,
                        row_index=row_index,
                        key=None,
                        status=RowStatus.MISSING_IDENTITY,
                        reason=ReasonCode.MISSING_COMPONENT,
                    )
                )
            elif counts[key] > 1:
                groups.setdefault(key, ())
                row_records.append(
                    RowRecord(
                        modality=modality,
                        row_index=row_index,
                        key=key,
                        status=RowStatus.DUPLICATE_AMBIGUOUS,
                        reason=ReasonCode.DUPLICATE_KEY,
                    )
                )
            else:
                row_records.append(
                    RowRecord(
                        modality=modality,
                        row_index=row_index,
                        key=key,
                        status=RowStatus.VALID,
                        reason=ReasonCode.OK,
                    )
                )
        for key in groups:
            groups[key] = tuple(i for i, k in enumerate(row_keys) if k == key)
        duplicate_groups[modality] = groups
        missing_rows[modality] = tuple(missing_indices)

    mismatches: list[TypeFamilyMismatch] = []
    for position in sorted(families_at_position):
        per_modality = families_at_position[position]
        distinct = {frozenset(fams) for fams in per_modality.values()}
        family_mismatch = len(distinct) > 1 or any(
            len(fams) > 1 for fams in per_modality.values()
        )
        # Subtype disagreement within one family (date vs datetime,
        # bytes vs str) also never pairs (R1 P3-05).
        subtype_sets = {
            m: frozenset(subtypes_at_position.get(position, {}).get(m, set()))
            for m in modalities
        }
        seen_subtypes: set[str] = set()
        for subtype_set in subtype_sets.values():
            seen_subtypes |= subtype_set
        subtype_mismatch = len(set(subtype_sets.values())) > 1 and (
            {"date", "datetime"} <= seen_subtypes
            or {"bytes", "str"} <= seen_subtypes
        )
        if family_mismatch or subtype_mismatch:
            mismatches.append(
                TypeFamilyMismatch(
                    field_position=position,
                    field_names_by_modality={
                        m: identity_config.fields_by_modality[m][position]
                        for m in modalities
                        if position < len(identity_config.fields_by_modality[m])
                    },
                    families_by_modality={
                        m: tuple(
                            sorted(
                                per_modality.get(m, set()),
                                key=lambda fam: _FAMILY_RANK[fam],
                            )
                        )
                        for m in modalities
                    },
                    subtypes_by_modality=(
                        {
                            m: tuple(sorted(subtype_sets[m]))
                            for m in modalities
                            if subtype_sets[m]
                        }
                        if subtype_mismatch
                        else {}
                    ),
                )
            )

    return IdentityIndex(
        modalities=modalities,
        raw_counts=raw_counts,
        valid_keys=valid_keys,
        duplicate_groups=duplicate_groups,
        missing_rows=missing_rows,
        row_records=tuple(row_records),
        type_family_mismatches=tuple(mismatches),
    )


# ---------------------------------------------------------------------------
# Pairing (sections 5.3-5.6)
# ---------------------------------------------------------------------------


def _classify(pattern_size: int, modality_count: int) -> MembershipClass:
    if pattern_size == modality_count:
        return MembershipClass.COMPLETE
    if pattern_size >= 2:
        return MembershipClass.PARTIAL_PAIRED
    return MembershipClass.MODALITY_ONLY


def reference_pairing(identity_index: IdentityIndex) -> PairingResult:
    """Compute union/intersection/pairwise/membership/row accounting."""
    modalities = identity_index.modalities
    k = len(modalities)
    valid = identity_index.valid_keys

    union_keys: set[TypedKey] = set()
    for modality in modalities:
        union_keys |= set(valid[modality])
    intersection_keys: set[TypedKey] = set(valid[modalities[0]])
    for modality in modalities[1:]:
        intersection_keys &= set(valid[modality])

    pattern_counts: Counter[tuple[str, ...]] = Counter()
    for key in union_keys:
        pattern = tuple(m for m in modalities if key in valid[m])
        pattern_counts[pattern] += 1

    # Deterministic pattern order: by size desc, then modality order.
    rank = {name: i for i, name in enumerate(modalities)}
    ordered_patterns = sorted(
        pattern_counts.items(),
        key=lambda item: (-len(item[0]), tuple(rank[m] for m in item[0])),
    )
    membership_patterns = tuple(
        MembershipPattern(
            modalities=pattern,
            count=count,
            classification=_classify(len(pattern), k),
        )
        for pattern, count in ordered_patterns
    )

    pairwise_overlap: dict[str, int] = {}
    pairwise_coverage: dict[str, float | None] = {}
    disconnected: list[tuple[str, str]] = []
    adjacency: dict[str, set[str]] = {m: set() for m in modalities}
    for i, first in enumerate(modalities):
        for second in modalities[i + 1 :]:
            shared = len(set(valid[first]) & set(valid[second]))
            pairwise_overlap[f"{first}|{second}"] = shared
            if shared > 0:
                adjacency[first].add(second)
                adjacency[second].add(first)
            else:
                disconnected.append((first, second))
    for first in modalities:
        for second in modalities:
            if first == second:
                continue
            denominator = len(valid[first])
            pairwise_coverage[f"{first}->{second}"] = (
                len(set(valid[first]) & set(valid[second])) / denominator
                if denominator
                else None
            )

    # Overlap-graph connectivity via naive BFS.
    visited: set[str] = set()
    stack = [modalities[0]]
    while stack:
        node = stack.pop()
        if node in visited:
            continue
        visited.add(node)
        stack.extend(adjacency[node] - visited)
    connected = len(visited) == k

    input_rows = sum(identity_index.raw_counts.values())
    classified_rows = len(identity_index.row_records)

    return PairingResult(
        modalities=modalities,
        modality_counts={m: len(valid[m]) for m in modalities},
        raw_counts=dict(identity_index.raw_counts),
        union_count=len(union_keys),
        intersection_count=len(intersection_keys),
        pairwise_overlap=pairwise_overlap,
        pairwise_coverage=pairwise_coverage,
        membership_patterns=membership_patterns,
        complete_count=sum(
            p.count for p in membership_patterns if p.classification is MembershipClass.COMPLETE
        ),
        partial_paired_count=sum(
            p.count
            for p in membership_patterns
            if p.classification is MembershipClass.PARTIAL_PAIRED
        ),
        modality_only_count=sum(
            p.count
            for p in membership_patterns
            if p.classification is MembershipClass.MODALITY_ONLY
        ),
        duplicate_ambiguous_keys=identity_index.duplicate_ambiguous_keys,
        missing_identity_rows=identity_index.missing_identity_rows,
        overlap_graph_connected=connected,
        disconnected_pairs=tuple(disconnected),
        row_accounting=RowAccounting(
            input_rows=input_rows,
            classified_rows=classified_rows,
            unaccounted_rows=input_rows - classified_rows,
        ),
    )


# ---------------------------------------------------------------------------
# Metadata audit (section 5.8)
# ---------------------------------------------------------------------------


def reference_metadata(
    tables: Sequence[_TableLike],
    identity_index: IdentityIndex,
    shared_field_map: Mapping[str, Mapping[str, str]],
) -> MetadataAudit:
    """Audit declared shared fields: dtypes, families, missingness, conflicts.

    Column profiles (dtype, type families, missingness) cover all rows
    of the mapped column. Value conflicts compare the values of one
    unambiguous identity across the modalities where it is valid.
    """
    tables_by_name = {table.name: table for table in tables}

    # identity key -> {modality: row_index} for valid rows only.
    rows_by_key: dict[TypedKey, dict[str, int]] = {}
    for record in identity_index.row_records:
        if record.status is RowStatus.VALID and record.key is not None:
            rows_by_key.setdefault(record.key, {})[record.modality] = record.row_index

    audits: list[FieldAudit] = []
    for logical_field, per_modality in shared_field_map.items():
        dtypes: dict[str, str] = {}
        families: dict[str, tuple[TypeFamily, ...]] = {}
        missing_counts: dict[str, int] = {}
        missing_fractions: dict[str, float] = {}
        columns: dict[str, str] = {}
        for modality, column in per_modality.items():
            table = tables_by_name[modality]
            if column not in table.obs.columns:
                raise InputError(
                    f"modality {modality!r}: shared field column {column!r} not in obs",
                    code="MM_INPUT_METADATA_COLUMN_MISSING",
                )
            columns[modality] = column
            series = table.obs[column]
            dtypes[modality] = str(series.dtype)
            values = series.tolist()
            categorical = isinstance(series.dtype, pd.CategoricalDtype)
            families[modality] = _families_of(values, categorical=categorical)
            missing = sum(1 for v in values if _is_null(v))
            missing_counts[modality] = missing
            missing_fractions[modality] = missing / len(values) if values else 0.0

        conflict_count = 0
        missingness_differences = 0
        examples: list[ConflictExample] = []
        for key in sorted(rows_by_key, key=repr):
            present = {
                modality: tables_by_name[modality]
                .obs[per_modality[modality]]
                .iloc[row_index]
                for modality, row_index in rows_by_key[key].items()
                if modality in per_modality
            }
            if len(present) < 2:
                continue
            non_null = {m: v for m, v in present.items() if not _is_null(v)}
            if non_null and len(non_null) < len(present):
                missingness_differences += 1
            values = list(non_null.values())
            if len(values) >= 2 and not all(
                _metadata_values_equal(values[0], other) for other in values[1:]
            ):
                conflict_count += 1
                if len(examples) < MAX_CONFLICT_EXAMPLES:
                    examples.append(
                        ConflictExample(
                            identity_key=key,
                            values_by_modality={m: repr(v) for m, v in present.items()},
                        )
                    )

        audits.append(
            FieldAudit(
                logical_field=logical_field,
                columns_by_modality=columns,
                dtypes_by_modality=dtypes,
                type_families_by_modality=families,
                missing_counts=missing_counts,
                missing_fractions=missing_fractions,
                value_conflict_count=conflict_count,
                missingness_difference_count=missingness_differences,
                conflict_examples=tuple(examples),
            )
        )

    return MetadataAudit(fields=tuple(audits))
