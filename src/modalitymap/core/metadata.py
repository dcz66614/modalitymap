"""Shared-metadata auditor (P060, T006).

Implements PROJECT_BOOK section 5.8 under the T002 contract decisions
frozen in ``modalitymap.core.types``:

* Only user-declared shared fields are compared. ``shared_field_map``
  maps a logical field to ``{modality: obs column}``; a modality absent
  from a field's map is simply not mapped for that field (it appears in
  none of the field's profile dicts) and is not an error. A declared
  column missing from a modality's ``obs`` -- or matching several
  duplicated column labels -- fails closed with a stable ``InputError``
  code naming modality, logical field and column; a declared mapping
  is never silently skipped. Undeclared same-name columns are never
  compared.
* Column profiles cover ALL rows of the mapped column (including
  duplicate-ambiguous and missing-identity rows): the dtype string
  ``str(obs[column].dtype)``, the observed type families among
  non-null values, and the missing count / fraction over all rows.
  Metadata nulls are ``None`` / NaN / ``pandas.NA`` / NaT (including
  ``np.datetime64("NaT")``); the empty string is a string value, not a
  null (unlike identity components). A categorical-dtype column with
  at least one non-null value reports ``("categorical",)``; an
  all-null (or empty) column reports ``("null",)``; more than one
  observed family adds ``"mixed"``. Families are reported in
  ``TypeFamily`` declaration order.
* Dtype drift is family-level: it holds when the type-family tuples
  differ across mapped modalities (see :func:`has_family_drift`; the
  frozen ``FieldAudit`` shape carries no separate drift field, so
  drift is derived from ``type_families_by_modality``). Dtype-string
  differences within one family (``int64`` vs ``int32``) stay visible
  in ``dtypes_by_modality`` but are not drift.
* Value comparison covers identities that are valid (unambiguous) in
  at least two mapped modalities; duplicate-ambiguous identities never
  contribute. Null vs null agrees; null vs non-null is a missingness
  difference, counted separately from value conflicts (one identity
  can count as both). Non-null values compare by a canonical token:
  numeric ``1`` equals ``1.0`` (compared as floats, matching the
  frozen oracle/truth semantics), string ``"1"`` never equals numeric
  ``1``, ``True`` never equals ``1``, categorical values compare by
  their scalar value under the same rules (a bool category still
  differs from int ``1``), and datetimes compare by instant --
  ``Timestamp``, ``datetime``, ``date`` and ``np.datetime64`` values
  for the same instant are equal. The instant token is the
  nanosecond epoch value (UTC for tz-aware values; naive values are
  read on the same epoch scale), not ``str()`` -- metadata comparison
  is value-based and separate from the T004 identity-key ``str()``
  canonicalization. Instants outside the ``Timestamp`` nanosecond
  range fall back to a microsecond token. An identity counts once as
  a value conflict when its non-null tokens are not all equal.
  Conflict examples are capped at ``MAX_CONFLICT_EXAMPLES`` per field,
  ordered by identity-key ``repr``, and carry ``repr()`` of each
  present modality's stored scalar (the report layer redacts them by
  default).

The auditor validates that ``inputs`` and ``identity_index`` describe
the same tables and that every valid key is carried by exactly one
``VALID`` row record; an inconsistent index raises ``ModalityMapError``
instead of producing a plausible-looking audit. Fields are reported in
``shared_field_map`` order; per-field profile dicts follow modality
order. Complexity is O(N * F + U * F * k) for F declared fields.
"""

from __future__ import annotations

import math
from collections.abc import Hashable, Mapping, Sequence
from datetime import date, datetime
from typing import cast

import numpy as np
import pandas as pd  # type: ignore[import-untyped]

from modalitymap.core.types import (
    MAX_CONFLICT_EXAMPLES,
    ConflictExample,
    FieldAudit,
    IdentityIndex,
    InputError,
    MetadataAudit,
    ModalityInput,
    ModalityMapError,
    RowStatus,
    TypedKey,
    TypeFamily,
    validate_modalities,
    validate_shared_field_map,
)

__all__ = ["audit_metadata", "has_family_drift"]

_INCONSISTENT_CODE = "MM_METADATA_INCONSISTENT_IDENTITY_INDEX"

# Canonical ordering for type-family tuples (declaration order).
_FAMILY_ORDER: tuple[TypeFamily, ...] = tuple(TypeFamily)


def _is_null(value: object) -> bool:
    """True for metadata nulls: None / NaN / pandas.NA / NaT.

    The empty string is a string value here, not a null (section 5.8);
    identity components treat it as missing, metadata does not.
    """
    if value is None or value is pd.NA or value is pd.NaT:
        return True
    if isinstance(value, (float, np.floating)):
        return math.isnan(float(value))
    if isinstance(value, np.datetime64):
        return bool(np.isnat(value))
    return False


def _value_family(value: object) -> TypeFamily:
    """Observed type family of one value (book section 5.8)."""
    if _is_null(value):
        return TypeFamily.NULL
    # bool must precede int: bool is an int subclass in Python.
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
    """Type families of a column's values, per the T002 conventions."""
    non_null = [value for value in values if not _is_null(value)]
    if not non_null:
        return (TypeFamily.NULL,)
    if categorical:
        return (TypeFamily.CATEGORICAL,)
    families = {_value_family(value) for value in non_null}
    if len(families) > 1:
        families.add(TypeFamily.MIXED)
    return tuple(sorted(families, key=_FAMILY_ORDER.index))


def _instant_token(value: object) -> tuple[str, Hashable]:
    """Canonical instant token for a datetime-family value.

    ``Timestamp.value`` is nanoseconds since the epoch (UTC-based for
    tz-aware values), so ``Timestamp`` / ``datetime`` / ``date`` /
    ``np.datetime64`` representations of one instant share a token.
    Instants outside the nanosecond Timestamp range (years beyond
    1677-2262) fall back to a microsecond token under a distinct tag,
    which can never collide with an in-range instant.
    """
    try:
        return ("datetime", int(pd.Timestamp(value).value))
    except (ValueError, OverflowError, TypeError):
        pass
    try:
        micros = int(np.datetime64(cast("date | np.datetime64", value), "us").astype(np.int64))
    except (ValueError, OverflowError, TypeError):
        return ("datetime-raw", str(value))
    return ("datetime-us", micros)


def _value_token(value: object) -> tuple[str, Hashable]:
    """Canonical comparison token for one non-null metadata value.

    Numeric integers and floats share the ``"num"`` token via float
    conversion (the frozen oracle/truth semantics; magnitudes beyond
    2**53 therefore compare at float precision). Booleans, strings and
    datetimes keep distinct tags, so ``True != 1`` and ``"1" != 1``.
    Categorical values arrive as their scalars and tokenize by scalar
    type. Unknown types tokenize by type name and value (``repr`` for
    unhashable values), mirroring plain ``==`` on same-type values.
    """
    if isinstance(value, (bool, np.bool_)):
        return ("bool", bool(value))
    if isinstance(value, (int, np.integer)):
        return ("num", float(value))
    if isinstance(value, (float, np.floating)):
        return ("num", float(value))
    if isinstance(value, str):
        return ("str", value)
    if isinstance(value, (datetime, date, np.datetime64)):
        return _instant_token(value)
    try:
        hash(value)
    except TypeError:
        return (f"other:{type(value).__name__}", repr(value))
    return (f"other:{type(value).__name__}", value)


def _column_series(
    modality_input: ModalityInput, logical_field: str, column: str
) -> pd.Series:
    """Return the declared obs column, failing closed on missing/ambiguous."""
    obs = modality_input.obs
    matches = list(obs.columns).count(column)
    if matches == 0:
        raise InputError(
            f"modality {modality_input.name!r}: shared field {logical_field!r} "
            f"column {column!r} not in obs columns",
            code="MM_INPUT_METADATA_COLUMN_MISSING",
        )
    if matches > 1:
        raise InputError(
            f"modality {modality_input.name!r}: shared field {logical_field!r} "
            f"column {column!r} matches multiple obs columns",
            code="MM_INPUT_METADATA_COLUMN_AMBIGUOUS",
        )
    return obs[column]


def _valid_rows_by_key(
    inputs: Sequence[ModalityInput], identity_index: IdentityIndex
) -> dict[TypedKey, dict[str, int]]:
    """Validate inputs/index coherence; map valid keys to their rows.

    Returns ``key -> {modality: row_index}`` over ``VALID`` row
    records. Raises ``ModalityMapError`` when the inputs and the index
    describe different tables, or when a valid key is not carried by
    exactly one VALID row in its modality.
    """
    modalities = tuple(modality_input.name for modality_input in inputs)
    validate_modalities(modalities)
    if modalities != identity_index.modalities:
        raise ModalityMapError(
            f"input modalities {modalities} != identity index modalities "
            f"{identity_index.modalities}",
            code=_INCONSISTENT_CODE,
        )
    for modality_input in inputs:
        if identity_index.raw_counts.get(modality_input.name) != modality_input.n_obs:
            raise ModalityMapError(
                f"modality {modality_input.name!r}: identity index raw count "
                f"{identity_index.raw_counts.get(modality_input.name)} != "
                f"input rows {modality_input.n_obs}",
                code=_INCONSISTENT_CODE,
            )

    rows_by_key: dict[TypedKey, dict[str, int]] = {}
    for record in identity_index.row_records:
        if record.status is not RowStatus.VALID:
            continue
        modality = record.modality
        if modality not in identity_index.valid_keys:
            raise ModalityMapError(
                f"VALID row record for unknown modality {modality!r}",
                code=_INCONSISTENT_CODE,
            )
        if record.key is None or record.key not in identity_index.valid_keys[modality]:
            raise ModalityMapError(
                f"modality {modality!r} row {record.row_index}: VALID row key "
                "is absent from the modality's valid set",
                code=_INCONSISTENT_CODE,
            )
        if not 0 <= record.row_index < identity_index.raw_counts[modality]:
            raise ModalityMapError(
                f"modality {modality!r}: VALID row index {record.row_index} "
                "outside the raw row range",
                code=_INCONSISTENT_CODE,
            )
        per_modality = rows_by_key.setdefault(record.key, {})
        if modality in per_modality:
            raise ModalityMapError(
                f"modality {modality!r}: valid key carried by more than one "
                "VALID row",
                code=_INCONSISTENT_CODE,
            )
        per_modality[modality] = record.row_index

    for modality in modalities:
        carried = {
            key for key, per_modality in rows_by_key.items() if modality in per_modality
        }
        if carried != set(identity_index.valid_keys[modality]):
            raise ModalityMapError(
                f"modality {modality!r}: VALID row keys do not match the "
                "valid key set",
                code=_INCONSISTENT_CODE,
            )
    return rows_by_key


def audit_metadata(
    inputs: Sequence[ModalityInput],
    identity_index: IdentityIndex,
    shared_field_map: Mapping[str, Mapping[str, str]],
) -> MetadataAudit:
    """Audit declared shared fields: profiles, drift basis, conflicts.

    Raises ``ConfigError`` for an invalid shared-field map,
    ``InputError`` (stable ``MM_INPUT_METADATA_COLUMN_*`` codes naming
    modality, field and column) for a declared column that is missing
    or ambiguous in a modality's obs, and ``ModalityMapError`` when
    ``inputs`` and ``identity_index`` are inconsistent.
    """
    rows_by_key = _valid_rows_by_key(inputs, identity_index)
    modalities = identity_index.modalities
    validate_shared_field_map(
        {field: dict(per_modality) for field, per_modality in shared_field_map.items()},
        modalities,
    )
    inputs_by_name = {modality_input.name: modality_input for modality_input in inputs}

    audits: list[FieldAudit] = []
    for logical_field, per_modality in shared_field_map.items():
        mapped = [modality for modality in modalities if modality in per_modality]
        columns: dict[str, str] = {}
        dtypes: dict[str, str] = {}
        families: dict[str, tuple[TypeFamily, ...]] = {}
        missing_counts: dict[str, int] = {}
        missing_fractions: dict[str, float] = {}
        series_by_modality: dict[str, pd.Series] = {}
        values_by_modality: dict[str, list[object]] = {}
        for modality in mapped:
            column = per_modality[modality]
            series = _column_series(inputs_by_name[modality], logical_field, column)
            series_by_modality[modality] = series
            columns[modality] = column
            dtypes[modality] = str(series.dtype)
            # Materialize once: the profile below and the per-identity
            # comparison both read from this list. Per-cell Series.iloc
            # in the comparison loop dominated core time (FIX-P060-03).
            values = series.tolist()
            values_by_modality[modality] = values
            families[modality] = _families_of(
                values, categorical=isinstance(series.dtype, pd.CategoricalDtype)
            )
            missing = sum(1 for value in values if _is_null(value))
            missing_counts[modality] = missing
            missing_fractions[modality] = missing / len(values) if values else 0.0

        conflict_keys: list[TypedKey] = []
        missingness_differences = 0
        for key, rows in rows_by_key.items():
            present_count = 0
            non_null: list[object] = []
            for modality in mapped:
                row_index = rows.get(modality)
                if row_index is None:
                    continue
                present_count += 1
                value = values_by_modality[modality][row_index]
                if not _is_null(value):
                    non_null.append(value)
            if present_count < 2:
                continue
            if non_null and len(non_null) < present_count:
                missingness_differences += 1
            if len(non_null) >= 2:
                tokens = {_value_token(value) for value in non_null}
                if len(tokens) > 1:
                    conflict_keys.append(key)

        conflict_keys.sort(key=repr)
        # Examples are capped, so read their stored scalars via iloc:
        # tolist() yields Python scalars (1, True) where iloc yields the
        # stored scalar (np.int64(1), np.True_), and conflict-example
        # reprs must keep naming the stored value exactly as before.
        examples = tuple(
            ConflictExample(
                identity_key=key,
                values_by_modality={
                    modality: repr(series_by_modality[modality].iloc[rows_by_key[key][modality]])
                    for modality in mapped
                    if modality in rows_by_key[key]
                },
            )
            for key in conflict_keys[:MAX_CONFLICT_EXAMPLES]
        )
        audits.append(
            FieldAudit(
                logical_field=logical_field,
                columns_by_modality=columns,
                dtypes_by_modality=dtypes,
                type_families_by_modality=families,
                missing_counts=missing_counts,
                missing_fractions=missing_fractions,
                value_conflict_count=len(conflict_keys),
                missingness_difference_count=missingness_differences,
                conflict_examples=examples,
            )
        )

    return MetadataAudit(fields=tuple(audits))


def has_family_drift(field_audit: FieldAudit) -> bool:
    """Whether type families differ across the field's mapped modalities.

    Drift is family-level (book section 5.8): ``int64`` vs ``int32``
    is not drift, ``integer`` vs ``numeric`` and ``categorical`` vs
    ``string`` are. The frozen ``FieldAudit`` shape carries no drift
    field, so the report layer derives it from
    ``type_families_by_modality`` through this helper.
    """
    return len(set(field_audit.type_families_by_modality.values())) > 1
