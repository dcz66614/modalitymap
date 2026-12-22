"""Typed identity key construction and normalization (P060, T004).

Implements PROJECT_BOOK sections 5.1-5.2 and 3.4 under the strictly
typed key contract frozen in ``modalitymap.core.types``:

* Each identity component encodes as a ``(type_tag, value)`` pair, so
  the integer ``1``, the float ``1.0``, the string ``"1"`` and the
  boolean ``True`` are four distinct components. NumPy scalar types
  (``np.int64``, ``np.bool_``, ``np.float64``, ``np.datetime64`` ...)
  canonicalize to the same tags and Python values as their Python
  counterparts, so an int64 column and a Python-int list yield
  identical keys.
* Missing components are ``None``, any NaN-like value (float/NumPy
  NaN, ``Decimal`` NaN/sNaN, a complex value with a NaN component),
  NaT (datetime or timedelta), ``pandas.NA``, the empty string, and
  (under TRIM) strings that trim to empty. Any missing component
  makes the whole row ``MISSING_IDENTITY`` with no key.
* Exotic typed values keep distinct exact tokens (FIX-P060-08):
  ``bytes`` never equals ``str``; ``Decimal`` and ``complex`` are
  exact numeric tokens distinct from int/float; timedeltas
  (``datetime.timedelta`` / ``pd.Timedelta`` / ``np.timedelta64`` in
  any unit) tokenize by exact duration in nanoseconds; datetimes
  tokenize by instant (tz-aware values convert to UTC, naive values
  read on the same UTC epoch scale, so ``01:00+01:00`` pairs with
  ``00:00Z`` and with naive midnight), while a calendar ``date``
  (or day-or-coarser ``np.datetime64``) is a distinct family from a
  datetime at midnight. Huge Python ints tokenize exactly.
* EXACT leaves strings untouched (a whitespace-only string is a valid
  key); TRIM strips leading/trailing whitespace from strings only.
  No case folding, no regex, no fuzzy matching, no numeric coercion.
* Within one modality a composite key carried by more than one row is
  ``DUPLICATE_AMBIGUOUS``: excluded from the modality's valid set
  (fail-closed, never uniquified, never resolved by picking a row),
  with the duplicate group recorded. Every raw row still receives a
  ``RowRecord``.
* If one identity field position shows differing observed type
  families across modalities, a ``TypeFamilyMismatch`` diagnostic is
  recorded; keys are never coerced to force a match.

Construction is O(N) per modality (one column extraction per field,
one Counter pass); there are no pairwise row comparisons. Categorical
obs values encode by their scalar value and that value's own type
tag; the categorical dtype itself is a metadata-audit concern (T006).
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Hashable, Sequence
from datetime import date, datetime, timedelta
from decimal import Decimal
from fractions import Fraction
from typing import cast

import numpy as np
import pandas as pd  # type: ignore[import-untyped]

from modalitymap.core.types import (
    OBS_NAMES_FIELD,
    IdentityConfig,
    IdentityIndex,
    InputError,
    ModalityInput,
    Normalization,
    ReasonCode,
    RowRecord,
    RowStatus,
    TypedKey,
    TypeFamily,
    TypeFamilyMismatch,
    validate_identity_config,
    validate_modalities,
)

__all__ = ["build_identity_keys"]

# Canonical ordering for type-family tuples (declaration order).
_FAMILY_ORDER: tuple[TypeFamily, ...] = tuple(TypeFamily)

# Token subtypes that share one reporting family but never pair
# (R1 P3-05): date vs datetime (DATETIME), bytes vs str (STRING).
_SUBTYPE_TAGS = frozenset({"date", "datetime", "bytes", "str"})
_SUBTYPE_CONFLICTS = (frozenset({"date", "datetime"}), frozenset({"bytes", "str"}))


# Exact nanosecond factors per NumPy time unit. Year/month timedelta
# lengths are NumPy's mean lengths (365.2425 d / a twelfth of that);
# sub-nanosecond units stay exact as Fractions.
_NS_PER_UNIT: dict[str, Fraction] = {
    "Y": Fraction(31_556_952_000_000_000),
    "M": Fraction(2_629_746_000_000_000),
    "W": Fraction(604_800_000_000_000),
    "D": Fraction(86_400_000_000_000),
    "h": Fraction(3_600_000_000_000),
    "m": Fraction(60_000_000_000),
    "s": Fraction(1_000_000_000),
    "ms": Fraction(1_000_000),
    "us": Fraction(1_000),
    "ns": Fraction(1),
    "ps": Fraction(1, 1_000),
    "fs": Fraction(1, 1_000_000),
    "as": Fraction(1, 1_000_000_000),
}
_EPOCH_ORDINAL = date(1970, 1, 1).toordinal()
_DATE_UNITS = frozenset({"Y", "M", "W", "D"})


def _is_missing_scalar(value: object) -> bool:
    """True for None / NaN-like / NaT / pandas.NA scalar values.

    NaN-like covers float and NumPy floating NaN, ``Decimal``
    NaN/sNaN, and complex values with a NaN component; NaT covers
    ``pd.NaT``, ``np.datetime64`` NaT and ``np.timedelta64`` NaT.
    """
    if value is None or value is pd.NA or value is pd.NaT:
        return True
    if isinstance(value, (float, np.floating)):
        return math.isnan(float(value))
    if isinstance(value, Decimal):
        return value.is_nan()
    if isinstance(value, (complex, np.complexfloating)):
        return math.isnan(float(value.real)) or math.isnan(float(value.imag))
    if isinstance(value, (np.datetime64, np.timedelta64)):
        return bool(np.isnat(value))
    return False


def _exact_number_payload(value: float | Decimal) -> Fraction | str:
    """Exact payload for a finite-or-infinite float/Decimal (NaN excluded)."""
    if isinstance(value, Decimal):
        if value.is_infinite():
            return "Infinity" if value > 0 else "-Infinity"
        return Fraction(value)
    number = float(value)
    if math.isinf(number):
        return "Infinity" if number > 0 else "-Infinity"
    try:
        return Fraction(value)
    except (TypeError, ValueError, OverflowError):
        # np.longdouble has no Fraction constructor; its float64
        # rounding is the documented fallback for that exotic type.
        return Fraction(number)


def _timedelta_ns(value: timedelta | np.timedelta64) -> Fraction | str:
    """Exact duration in nanoseconds (unit-normalized)."""
    if isinstance(value, np.timedelta64):
        unit, multiple = np.datetime_data(value.dtype)
        factor = _NS_PER_UNIT.get(unit)
        if factor is None:
            return str(value)
        count = int(np.asarray(value).view(np.int64).item())
        return count * multiple * factor
    if isinstance(value, pd.Timedelta):
        # Exact field arithmetic (FIX-P060-09, R1 P3-01): the
        # days/seconds/microseconds/nanoseconds fields are exact at
        # every magnitude, whereas .value raises OverflowError for
        # non-ns-unit timedeltas beyond the int64-ns range
        # (~+/-292 years). Python ints do not overflow, and the
        # nanoseconds field keeps sub-microsecond exactness.
        return Fraction(
            ((value.days * 86_400 + value.seconds) * 1_000_000
             + value.microseconds) * 1_000 + value.nanoseconds
        )
    micros = (value.days * 86_400 + value.seconds) * 1_000_000 + value.microseconds
    return Fraction(micros * 1_000)


def _instant_ns(value: datetime | date | np.datetime64) -> Fraction | str:
    """Exact instant in nanoseconds since the epoch.

    Tz-aware datetimes convert to UTC; naive datetimes read on the
    same epoch scale (naive midnight == ``00:00Z``). A plain ``date``
    is midnight of that day; day-or-coarser ``np.datetime64`` values
    are the start of their period. Sub-nanosecond NumPy units stay
    exact as Fractions.
    """
    if isinstance(value, np.datetime64):
        unit, multiple = np.datetime_data(value.dtype)
        if unit in _DATE_UNITS:
            try:
                days = int(
                    np.asarray(value.astype("datetime64[D]")).view(np.int64).item()
                )
            except (ValueError, OverflowError):
                return str(value)
            return Fraction(days * 86_400_000_000_000)
        factor = _NS_PER_UNIT.get(unit)
        if factor is None:
            return str(value)
        count = int(np.asarray(value).view(np.int64).item())
        return count * multiple * factor
    if isinstance(value, datetime):
        if isinstance(value, pd.Timestamp):
            try:
                return Fraction(int(value.value))
            except (ValueError, OverflowError):
                pass  # out of ns range: field arithmetic below
        days = value.date().toordinal() - _EPOCH_ORDINAL
        micros = (
            ((days * 24 + value.hour) * 60 + value.minute) * 60 + value.second
        ) * 1_000_000 + value.microsecond
        ns = micros * 1_000 + int(getattr(value, "nanosecond", 0))
        offset = value.utcoffset()
        if offset is not None:
            offset_micros = (
                (offset.days * 86_400 + offset.seconds) * 1_000_000
                + offset.microseconds
            )
            ns -= offset_micros * 1_000
        return Fraction(ns)
    return Fraction((value.toordinal() - _EPOCH_ORDINAL) * 86_400_000_000_000)


def _is_date_like(value: object) -> bool:
    """Calendar-date family: ``date`` or day-or-coarser datetime64."""
    if isinstance(value, np.datetime64):
        return np.datetime_data(value.dtype)[0] in _DATE_UNITS
    return isinstance(value, date) and not isinstance(value, datetime)


def _encode_component(
    value: object, normalization: Normalization
) -> tuple[str, Hashable] | None:
    """Encode one identity component; ``None`` means the component is missing."""
    if _is_missing_scalar(value):
        return None
    # bool must precede int: bool is an int subclass in Python.
    if isinstance(value, (bool, np.bool_)):
        return ("bool", bool(value))
    # timedelta/datetime64 must precede int: np.timedelta64 is an
    # np.integer subclass on the locked NumPy, and int() on it raises.
    if isinstance(value, (timedelta, np.timedelta64)):
        return ("timedelta", _timedelta_ns(value))
    if isinstance(value, (datetime, date, np.datetime64)):
        tag = "date" if _is_date_like(value) else "datetime"
        return (tag, _instant_ns(value))
    if isinstance(value, (int, np.integer)):
        return ("int", int(value))
    if isinstance(value, (float, np.floating)):
        return ("float", float(value))
    if isinstance(value, Decimal):
        return ("decimal", _exact_number_payload(value))
    if isinstance(value, (complex, np.complexfloating)):
        return (
            "complex",
            (
                _exact_number_payload(float(value.real)),
                _exact_number_payload(float(value.imag)),
            ),
        )
    if isinstance(value, str):
        text = value.strip() if normalization is Normalization.TRIM else value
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
    return (f"other:{type(value).__name__}", cast(Hashable, value))


def _family_of(value: object) -> TypeFamily:
    """Observed type family of a non-missing component value (book 5.8).

    Reporting families are the frozen ``TypeFamily`` enum (report
    schema); token families are finer -- ``bytes`` reports under
    STRING and timedelta/date under DATETIME, while their identity
    tokens stay distinct from str/datetime. Decimal and complex are
    numeric, never string.
    """
    if isinstance(value, (bool, np.bool_)):
        return TypeFamily.BOOLEAN
    if isinstance(value, (timedelta, np.timedelta64, datetime, date, np.datetime64)):
        return TypeFamily.DATETIME
    if isinstance(value, (int, np.integer)):
        return TypeFamily.INTEGER
    if isinstance(value, (float, np.floating, Decimal, complex, np.complexfloating)):
        return TypeFamily.NUMERIC
    return TypeFamily.STRING


def _field_values(modality_input: ModalityInput, field_name: str) -> list[object]:
    """Materialize one identity field's raw values in row order."""
    if field_name == OBS_NAMES_FIELD:
        return list(modality_input.obs_names)
    obs = modality_input.obs
    if field_name not in obs.columns:
        raise InputError(
            f"modality {modality_input.name!r}: identity field {field_name!r} "
            "not in obs columns",
            code="MM_INPUT_IDENTITY_FIELD_MISSING",
        )
    if list(obs.columns).count(field_name) > 1:
        raise InputError(
            f"modality {modality_input.name!r}: identity field {field_name!r} "
            "matches multiple obs columns",
            code="MM_INPUT_IDENTITY_FIELD_AMBIGUOUS",
        )
    # tolist() yields scalar values (categorical columns yield their
    # category values); the encoder canonicalizes NumPy scalars anyway.
    return list(obs[field_name].tolist())


def build_identity_keys(
    inputs: Sequence[ModalityInput], config: IdentityConfig
) -> IdentityIndex:
    """Build typed composite identity keys and isolate duplicates/missing.

    Raises ``ConfigError`` for an invalid modality set or identity
    config, and ``InputError`` (stable ``MM_INPUT_*`` codes naming the
    modality and field) when a configured identity field is absent
    from a modality's obs columns or a component is unhashable.
    """
    modalities = tuple(modality_input.name for modality_input in inputs)
    validate_modalities(modalities)
    validate_identity_config(config, modalities)

    raw_counts: dict[str, int] = {}
    valid_keys: dict[str, frozenset[TypedKey]] = {}
    duplicate_groups: dict[str, dict[TypedKey, tuple[int, ...]]] = {}
    missing_rows: dict[str, tuple[int, ...]] = {}
    row_records: list[RowRecord] = []
    # position -> modality -> observed families/subtypes (non-missing
    # components only; every position of every row is recorded, even
    # positions after a missing component -- R1 P3-05).
    families_at_position: dict[int, dict[str, set[TypeFamily]]] = {}
    subtypes_at_position: dict[int, dict[str, set[str]]] = {}

    for modality_input in inputs:
        modality = modality_input.name
        fields = config.fields_by_modality[modality]
        columns = [_field_values(modality_input, field_name) for field_name in fields]
        n_rows = modality_input.n_obs
        raw_counts[modality] = n_rows

        row_keys: list[TypedKey | None] = []
        for row_index in range(n_rows):
            components: list[tuple[str, Hashable]] = []
            missing = False
            for position, column in enumerate(columns):
                raw_value = column[row_index]
                encoded = _encode_component(raw_value, config.normalization)
                if encoded is None:
                    missing = True
                    continue
                components.append(encoded)
                families_at_position.setdefault(position, {}).setdefault(
                    modality, set()
                ).add(_family_of(raw_value))
                if encoded[0] in _SUBTYPE_TAGS:
                    subtypes_at_position.setdefault(position, {}).setdefault(
                        modality, set()
                    ).add(encoded[0])
            row_keys.append(None if missing else tuple(components))

        counts = Counter(key for key in row_keys if key is not None)
        valid_keys[modality] = frozenset(
            key for key, count in counts.items() if count == 1
        )

        # One ordered pass: duplicate groups end up keyed in
        # first-row-index order with ascending row indices.
        groups: dict[TypedKey, list[int]] = {}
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
                groups.setdefault(key, []).append(row_index)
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
        duplicate_groups[modality] = {
            key: tuple(indices) for key, indices in groups.items()
        }
        missing_rows[modality] = tuple(missing_indices)

    mismatches: list[TypeFamilyMismatch] = []
    for position in sorted(families_at_position):
        per_modality = families_at_position[position]
        # Only modalities that observed a non-missing component at this
        # position can disagree; a modality with no observations here
        # (e.g. zero rows) shows no family and cannot mismatch.
        family_sets = [frozenset(fams) for fams in per_modality.values()]
        # A mismatch when modalities disagree on the family set, or any
        # single modality is itself mixed-family at this position.
        family_mismatch = len(set(family_sets)) > 1 or any(
            len(fams) > 1 for fams in family_sets
        )
        # Subtype mismatch (R1 P3-05): modalities disagree on the
        # date/datetime or bytes/str subtype set at this position, so
        # some components can never pair despite sharing one family.
        subtype_per_modality = subtypes_at_position.get(position, {})
        subtype_sets = {
            m: frozenset(subtype_per_modality.get(m, set())) for m in modalities
        }
        observed_subtypes = frozenset().union(*subtype_sets.values())
        subtype_mismatch = len(set(subtype_sets.values())) > 1 and any(
            conflict <= observed_subtypes for conflict in _SUBTYPE_CONFLICTS
        )
        if family_mismatch or subtype_mismatch:
            mismatches.append(
                TypeFamilyMismatch(
                    field_position=position,
                    field_names_by_modality={
                        m: config.fields_by_modality[m][position]
                        for m in modalities
                        if position < len(config.fields_by_modality[m])
                    },
                    families_by_modality={
                        m: tuple(
                            sorted(
                                per_modality.get(m, set()),
                                key=_FAMILY_ORDER.index,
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
