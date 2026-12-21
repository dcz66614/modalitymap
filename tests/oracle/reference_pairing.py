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
  null vs non-null is a missingness difference; numeric 1 == 1.0;
  string "1" != numeric 1; bool != int; datetime-family values
  (``datetime`` / ``date`` / pandas ``Timestamp`` / ``np.datetime64``)
  compare by instant, so different spellings of one instant agree
  (a ``date`` is midnight of that day; ``np.datetime64`` units are
  immaterial) while NaT stays a metadata null.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import date, datetime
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
    if isinstance(value, (float, np.floating)) and bool(np.isnan(value)):
        return True
    # np.datetime64("NaT") is a scalar distinct from pd.NaT; the frozen
    # contract counts every NaT as a missing component / metadata null
    # (book sections 5.1 and 5.8), so it must never encode as a key.
    if isinstance(value, np.datetime64) and bool(np.isnat(value)):
        return True
    return False


def _normalize_string(value: str, normalization: Normalization) -> str:
    return value.strip() if normalization is Normalization.TRIM else value


def _encode_component(
    value: object, normalization: Normalization
) -> tuple[str, object] | None:
    """Encode one identity component; None means the component is missing."""
    if _is_null(value):
        return None
    if isinstance(value, (bool, np.bool_)):
        return ("bool", bool(value))
    if isinstance(value, (int, np.integer)):
        return ("int", int(value))
    if isinstance(value, (float, np.floating)):
        return ("float", float(value))
    if isinstance(value, str):
        text = _normalize_string(value, normalization)
        if text == "":
            return None
        return ("str", text)
    if isinstance(value, (datetime, date, np.datetime64)):
        return ("datetime", str(value))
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
    if isinstance(value, (int, np.integer)):
        return TypeFamily.INTEGER
    if isinstance(value, (float, np.floating)):
        return TypeFamily.NUMERIC
    if isinstance(value, str):
        return TypeFamily.STRING
    if isinstance(value, (datetime, date, np.datetime64)):
        return TypeFamily.DATETIME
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


_EPOCH_ORDINAL = date(1970, 1, 1).toordinal()
_MICROS_PER_DAY = 86_400_000_000


def _datetime_micros(value: datetime) -> int:
    """Microseconds since the epoch for a datetime (UTC if tz-aware)."""
    days = value.date().toordinal() - _EPOCH_ORDINAL
    micros = (
        ((days * 24 + value.hour) * 60 + value.minute) * 60 + value.second
    ) * 1_000_000 + value.microsecond
    offset = value.utcoffset()
    if offset is not None:
        micros -= (
            offset.days * _MICROS_PER_DAY
            + offset.seconds * 1_000_000
            + offset.microseconds
        )
    return micros


def _instant_key(value: object) -> tuple[str, int] | tuple[str, str]:
    """Canonical instant key for a non-null datetime-family value.

    The primary key is nanoseconds since the epoch: pandas
    ``Timestamp.value`` is UTC-based for tz-aware values and reads
    naive values on the same epoch scale, so ``Timestamp``,
    ``datetime``, ``date`` (midnight of that day) and
    ``np.datetime64`` spellings of one instant -- in any
    ``np.datetime64`` unit -- share a key. Instants outside the
    nanosecond ``Timestamp`` range fall back to a microsecond key
    under a distinct tag, which cannot collide with an in-range
    instant; a value that converts neither way keys by its text.
    """
    if _is_null(value):
        return ("instant-raw", repr(value))
    try:
        return ("instant-ns", int(pd.Timestamp(value).value))  # type: ignore[arg-type]
    except (ValueError, OverflowError, TypeError):
        pass
    try:
        if isinstance(value, np.datetime64):
            micros = int(value.astype("datetime64[us]").astype(np.int64))
        elif isinstance(value, datetime):
            micros = _datetime_micros(value)
        elif isinstance(value, date):
            micros = (value.toordinal() - _EPOCH_ORDINAL) * _MICROS_PER_DAY
        else:
            raise TypeError(f"not a datetime-family value: {type(value).__name__}")
    except (ValueError, OverflowError, TypeError):
        return ("instant-raw", str(value))
    return ("instant-us", micros)


def _metadata_values_equal(left: object, right: object) -> bool:
    """Section 5.8 equality for two non-null metadata values."""
    left_family = _value_family(left)
    right_family = _value_family(right)
    if left_family is TypeFamily.DATETIME and right_family is TypeFamily.DATETIME:
        return _instant_key(left) == _instant_key(right)
    numeric = (TypeFamily.INTEGER, TypeFamily.NUMERIC)
    if left_family in numeric and right_family in numeric:
        return float(left) == float(right)  # type: ignore[arg-type]
    if left_family != right_family:
        return False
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
                    missing = True
                    break
                components.append(encoded)
                families_at_position.setdefault(position, {}).setdefault(modality, set()).add(
                    _value_family(raw_value)
                )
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
        if len(distinct) > 1 or any(len(fams) > 1 for fams in per_modality.values()):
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
