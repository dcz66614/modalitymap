"""Batch / strata coverage (P060, T006).

Implements PROJECT_BOOK sections 5.7 and 3.4: batch labels are a
per-modality stratum, never an identity component and never joined
across modalities. Identical strata labels in different modalities
are independent entries, because batch semantics may differ between
modalities (MM-G).

Contract (frozen ``BatchCoverage`` / ``BatchCoverageEntry`` shapes in
``modalitymap.core.types``; ``strata_field_map`` follows the
``RunConfig`` shape ``{logical field: {modality: obs column}}``):

* For each configured (modality, logical strata field, strata value)
  bucket: ``raw_rows`` counts every raw row carrying the value --
  including duplicate-ambiguous and missing-identity rows -- while
  ``valid_identities`` counts the modality's valid identities whose
  single VALID row carries it, ``complete_identities`` those in the
  all-modality intersection, and ``paired_identities`` those present
  in at least two modalities. ``complete_coverage`` and
  ``paired_coverage`` divide by ``valid_identities`` and are ``None``
  (never ``0.0``) on a zero denominator; a bucket holding only
  duplicate/missing rows is still reported with null coverages.
* Strata values use the strictly typed encoding discipline of
  identity components: ``int 1``, ``"1"``, ``True`` and ``1.0`` are
  four distinct strata, ``bytes``/``Decimal``/``complex`` keep their
  own exact tokens, timedeltas bucket by exact duration, and
  datetimes bucket by instant (``Timestamp`` / ``datetime`` /
  ``date`` / ``np.datetime64`` representations of one instant share
  a bucket; naive values are read on the same epoch scale as
  tz-aware UTC values). Rows whose strata value is missing --
  ``None`` / any NaN-like value / ``pandas.NA`` / NaT (datetime or
  timedelta) or the empty string, mirroring identity missingness --
  fall into the explicit missing-stratum bucket
  (``strata_value == "<missing>"``) and are never dropped: per
  configured (modality, field), ``raw_rows`` summed over buckets
  equals the modality's raw row count. An unhashable strata value
  fails closed with ``MM_INPUT_UNHASHABLE_STRATA``, mirroring T004.
* ``strata_value`` is the canonical typed string form of the bucket:
  ``"bool:True"``, ``"int:1"``, ``"float:1.0"``, ``"str:b1"``,
  ``"bytes:b'b1'"``, ``"decimal:1/10"``, ``"complex:(1, 2)"``,
  ``"timedelta:86400000000000ns"``,
  ``"datetime:2024-01-01T00:00:00"`` (the instant rendered on the
  naive-UTC scale), ``"other:<type>:<repr>"``, or ``"<missing>"``.
  The type prefix keeps ``int 1`` and ``"1"`` distinct in exported
  reports and keeps the missing bucket distinct from every real
  string value.
* A modality absent from a field's map -- or mapped to ``None`` / an
  empty column name -- is not configured for that field and produces
  no entries; that is recorded by absence, not an error (an entirely
  empty map yields an empty ``BatchCoverage``). A declared strata
  column missing from a modality's obs, or matching several
  duplicated column labels, fails closed with a stable ``InputError``
  code naming modality, field and column. Unknown modalities and
  malformed field/column names raise ``ConfigError`` with the same
  stable codes as ``types.validate_strata_field_map``.
* Entries are ordered by modality order, then strata-field order
  (``strata_field_map`` order), then strata-value string order with
  the missing bucket last.

``inputs``, ``identity_index`` and ``pairing_result`` are
cross-validated before counting (same modalities and raw counts;
pairing counts recomputed from the index's valid sets must match), so
inconsistent inputs raise ``ModalityMapError`` instead of yielding a
plausible-looking coverage table. Computing coverage never alters
pairing: strata play no role in identity resolution. Complexity is
O(N + U * k).
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Hashable, Mapping, Sequence
from datetime import date, datetime, timedelta
from decimal import Decimal
from fractions import Fraction
from typing import cast

import numpy as np
import pandas as pd  # type: ignore[import-untyped]

from modalitymap.core.types import (
    BatchCoverage,
    BatchCoverageEntry,
    ConfigError,
    IdentityIndex,
    InputError,
    ModalityInput,
    ModalityMapError,
    PairingResult,
    RowStatus,
    TypedKey,
    validate_modalities,
)

__all__ = ["MISSING_STRATA_VALUE", "compute_batch_coverage"]

#: ``strata_value`` of the explicit missing-stratum bucket.
MISSING_STRATA_VALUE = "<missing>"

_INCONSISTENT_CODE = "MM_COVERAGE_INCONSISTENT_INPUTS"

# Bucket token for missing strata values (never collides with a
# typed value token, whose first element is a type tag).
_MISSING_TOKEN: tuple[str, Hashable] = ("missing", "")


# Exact nanosecond factors per NumPy time unit (see identity.py).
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


def _is_missing_strata(value: object) -> bool:
    """True for missing strata values (identity missingness discipline).

    ``None`` / NaN-like (float NaN, ``Decimal`` NaN, complex NaN
    components) / ``pandas.NA`` / NaT (datetime or timedelta) and the
    empty string are missing, exactly as for identity components; no
    trimming is applied (coverage has no normalization config), so a
    whitespace-only string is a real string stratum.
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
    return isinstance(value, str) and value == ""


def _instant_ns(value: datetime | date | np.datetime64) -> Fraction | str:
    """Exact instant in nanoseconds since the epoch (UTC scale)."""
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
                pass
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


def _exact_payload(value: float | Decimal) -> Fraction | str:
    """Exact payload for a Decimal/complex component (NaN excluded)."""
    if isinstance(value, Decimal):
        if value.is_infinite():
            return "Infinity" if value > 0 else "-Infinity"
        return Fraction(value)
    number = float(value)
    if math.isinf(number):
        return "Infinity" if number > 0 else "-Infinity"
    return Fraction(number)


def _strata_token(value: object, modality: str, logical_field: str) -> tuple[str, Hashable]:
    """Strictly typed bucket token for one strata value.

    Unlike metadata comparison, integer, float and Decimal strata
    stay distinct (``("int", 1)`` vs ``("float", 1.0)`` vs
    ``("decimal", Fraction(1))``), matching the identity-key
    discipline. ``-0.0`` canonicalizes to ``0.0`` so the bucket's
    string form does not depend on row order.
    """
    if _is_missing_strata(value):
        return _MISSING_TOKEN
    if isinstance(value, (bool, np.bool_)):
        return ("bool", bool(value))
    # timedelta/datetime64 must precede int (np.timedelta64 is an
    # np.integer subclass and int() on it raises).
    if isinstance(value, (timedelta, np.timedelta64)):
        return ("timedelta", _timedelta_ns(value))
    if isinstance(value, (datetime, date, np.datetime64)):
        return ("datetime", _instant_ns(value))
    if isinstance(value, (int, np.integer)):
        return ("int", int(value))
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return ("float", 0.0 if number == 0.0 else number)
    if isinstance(value, Decimal):
        return ("decimal", _exact_payload(value))
    if isinstance(value, (complex, np.complexfloating)):
        return (
            "complex",
            (_exact_payload(float(value.real)), _exact_payload(float(value.imag))),
        )
    if isinstance(value, str):
        return ("str", value)
    if isinstance(value, (bytes, np.bytes_)):
        return ("bytes", bytes(value))
    try:
        hash(value)
    except TypeError:
        raise InputError(
            f"modality {modality!r}: strata field {logical_field!r} value "
            f"of type {type(value).__name__} is unhashable",
            code="MM_INPUT_UNHASHABLE_STRATA",
        ) from None
    return (f"other:{type(value).__name__}", cast(Hashable, value))


def _strata_value_string(token: tuple[str, Hashable]) -> str:
    """Canonical typed string form of a bucket token (report-facing)."""
    tag, payload = token
    if token == _MISSING_TOKEN:
        return MISSING_STRATA_VALUE
    if tag == "bool":
        return f"bool:{payload}"
    if tag == "int":
        return f"int:{payload}"
    if tag == "float":
        return f"float:{payload!r}"
    if tag == "str":
        return f"str:{payload}"
    if tag == "bytes":
        return f"bytes:{payload!r}"
    if tag == "decimal":
        return f"decimal:{payload}"
    if tag == "complex":
        return f"complex:{payload!r}"
    if tag == "timedelta":
        return f"timedelta:{payload}ns"
    if tag == "datetime":
        if isinstance(payload, Fraction) and payload.denominator == 1:
            ns = int(payload)
            try:
                return f"datetime:{pd.Timestamp(ns).isoformat()}"
            except (ValueError, OverflowError):
                return f"datetime:{np.datetime64(ns // 1_000, 'us')}"
        return f"datetime:{payload}ns"
    return f"{tag}:{payload!r}"


def _column_series(
    modality_input: ModalityInput, logical_field: str, column: str
) -> pd.Series:
    """Return the declared strata column, failing closed on missing/ambiguous."""
    obs = modality_input.obs
    matches = list(obs.columns).count(column)
    if matches == 0:
        raise InputError(
            f"modality {modality_input.name!r}: strata field {logical_field!r} "
            f"column {column!r} not in obs columns",
            code="MM_INPUT_STRATA_COLUMN_MISSING",
        )
    if matches > 1:
        raise InputError(
            f"modality {modality_input.name!r}: strata field {logical_field!r} "
            f"column {column!r} matches multiple obs columns",
            code="MM_INPUT_STRATA_COLUMN_AMBIGUOUS",
        )
    return obs[column]


def _normalize_strata_map(
    strata_field_map: Mapping[str, Mapping[str, str | None]] | None,
    modalities: tuple[str, ...],
) -> list[tuple[str, dict[str, str]]]:
    """Validate the strata map; return configured (field, columns) pairs.

    A modality mapped to ``None`` or an empty column name is not
    configured for that field (no entries, no error); fields left with
    no configured modality contribute nothing. Unknown modalities and
    malformed names raise ``ConfigError`` with the stable
    ``MM_CONFIG_STRATA_*`` codes of ``types.validate_strata_field_map``.
    """
    if strata_field_map is None:
        return []
    modality_set = set(modalities)
    normalized: list[tuple[str, dict[str, str]]] = []
    for logical_field, per_modality in strata_field_map.items():
        if not isinstance(logical_field, str) or not logical_field:
            raise ConfigError(
                "strata logical field names must be non-empty strings",
                code="MM_CONFIG_STRATA_FIELD_NAME",
            )
        if not isinstance(per_modality, Mapping):
            raise ConfigError(
                f"strata field {logical_field!r} must map modalities to columns",
                code="MM_CONFIG_STRATA_FIELD_MODALITIES",
            )
        unknown = set(per_modality) - modality_set
        if unknown:
            raise ConfigError(
                f"strata field {logical_field!r} maps unknown modalities: "
                f"{sorted(unknown)}",
                code="MM_CONFIG_STRATA_FIELD_MODALITIES",
            )
        configured: dict[str, str] = {}
        for modality, column in per_modality.items():
            if column is None or column == "":
                continue  # not configured for this modality
            if not isinstance(column, str):
                raise ConfigError(
                    f"strata field {logical_field!r} modality {modality!r}: "
                    "column names must be non-empty strings",
                    code="MM_CONFIG_STRATA_FIELD_COLUMN",
                )
            configured[modality] = column
        if configured:
            normalized.append((logical_field, configured))
    return normalized


def _validate_inputs(
    inputs: Sequence[ModalityInput],
    identity_index: IdentityIndex,
    pairing_result: PairingResult,
) -> dict[TypedKey, frozenset[str]]:
    """Cross-validate inputs/index/pairing; return key memberships.

    Raises ``ModalityMapError`` unless all three describe the same
    modalities and raw rows, every valid key is carried by exactly
    one VALID row, and the pairing counts recomputed from the valid
    sets match ``pairing_result``.
    """
    modalities = tuple(modality_input.name for modality_input in inputs)
    validate_modalities(modalities)
    if modalities != identity_index.modalities:
        raise ModalityMapError(
            f"input modalities {modalities} != identity index modalities "
            f"{identity_index.modalities}",
            code=_INCONSISTENT_CODE,
        )
    if pairing_result.modalities != modalities:
        raise ModalityMapError(
            f"pairing modalities {pairing_result.modalities} != input "
            f"modalities {modalities}",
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

    # Every valid key must be carried by exactly one VALID row; the
    # coverage bucket of a valid identity is that row's strata value.
    carried: dict[str, set[TypedKey]] = {modality: set() for modality in modalities}
    for record in identity_index.row_records:
        if record.status is not RowStatus.VALID:
            continue
        modality = record.modality
        if modality not in carried:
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
        if record.key in carried[modality]:
            raise ModalityMapError(
                f"modality {modality!r}: valid key carried by more than one "
                "VALID row",
                code=_INCONSISTENT_CODE,
            )
        carried[modality].add(record.key)
    for modality in modalities:
        if carried[modality] != set(identity_index.valid_keys[modality]):
            raise ModalityMapError(
                f"modality {modality!r}: VALID row keys do not match the "
                "valid key set",
                code=_INCONSISTENT_CODE,
            )

    membership: dict[TypedKey, set[str]] = {}
    for modality in modalities:
        for key in identity_index.valid_keys[modality]:
            membership.setdefault(key, set()).add(modality)
    k = len(modalities)
    derived = {
        "modality_counts": {m: len(identity_index.valid_keys[m]) for m in modalities},
        "raw_counts": {m: identity_index.raw_counts[m] for m in modalities},
        "union_count": len(membership),
        "intersection_count": sum(1 for mods in membership.values() if len(mods) == k),
        "complete_count": sum(1 for mods in membership.values() if len(mods) == k),
        "partial_paired_count": sum(
            1 for mods in membership.values() if 2 <= len(mods) < k
        ),
        "modality_only_count": sum(1 for mods in membership.values() if len(mods) == 1),
    }
    for field_name, expected in derived.items():
        actual = getattr(pairing_result, field_name)
        if actual != expected:
            raise ModalityMapError(
                f"pairing result {field_name} {actual!r} != value recomputed "
                f"from the identity index {expected!r}",
                code=_INCONSISTENT_CODE,
            )
    return {key: frozenset(mods) for key, mods in membership.items()}


def compute_batch_coverage(
    inputs: Sequence[ModalityInput],
    identity_index: IdentityIndex,
    pairing_result: PairingResult,
    strata_field_map: Mapping[str, Mapping[str, str | None]] | None,
) -> BatchCoverage:
    """Compute per-modality strata coverage (book section 5.7).

    ``strata_field_map`` maps a logical strata field to
    ``{modality: obs column}`` (the ``RunConfig`` shape); a modality
    absent from a field's map, or mapped to ``None`` / ``""``, is not
    configured for that field and yields no entries. Raises
    ``ConfigError`` for a malformed map, ``InputError`` (stable
    ``MM_INPUT_STRATA_*`` codes) for missing/ambiguous/unhashable
    strata data, and ``ModalityMapError`` for inconsistent inputs.
    """
    membership = _validate_inputs(inputs, identity_index, pairing_result)
    modalities = identity_index.modalities
    k = len(modalities)
    normalized = _normalize_strata_map(strata_field_map, modalities)
    inputs_by_name = {modality_input.name: modality_input for modality_input in inputs}

    # Valid row index per (modality, key): the row whose strata value
    # assigns the identity to a bucket.
    valid_row: dict[str, dict[TypedKey, int]] = {modality: {} for modality in modalities}
    for record in identity_index.row_records:
        if record.status is RowStatus.VALID and record.key is not None:
            valid_row[record.modality][record.key] = record.row_index

    entries: list[BatchCoverageEntry] = []
    for modality in modalities:
        modality_input = inputs_by_name[modality]
        for logical_field, configured in normalized:
            column = configured.get(modality)
            if column is None:
                continue
            series = _column_series(modality_input, logical_field, column)
            row_tokens = [
                _strata_token(value, modality, logical_field)
                for value in series.tolist()
            ]
            raw_counts: Counter[tuple[str, Hashable]] = Counter(row_tokens)
            if sum(raw_counts.values()) != modality_input.n_obs:
                raise ModalityMapError(
                    f"modality {modality!r}: strata raw rows do not sum to "
                    "the modality raw row count",
                    code=_INCONSISTENT_CODE,
                )
            valid_counts: Counter[tuple[str, Hashable]] = Counter()
            complete_counts: Counter[tuple[str, Hashable]] = Counter()
            paired_counts: Counter[tuple[str, Hashable]] = Counter()
            for key, row_index in valid_row[modality].items():
                token = row_tokens[row_index]
                valid_counts[token] += 1
                size = len(membership[key])
                if size == k:
                    complete_counts[token] += 1
                if size >= 2:
                    paired_counts[token] += 1

            ordered_tokens = sorted(
                raw_counts,
                key=lambda token: (token == _MISSING_TOKEN, _strata_value_string(token)),
            )
            for token in ordered_tokens:
                valid_identities = valid_counts.get(token, 0)
                complete_identities = complete_counts.get(token, 0)
                paired_identities = paired_counts.get(token, 0)
                entries.append(
                    BatchCoverageEntry(
                        modality=modality,
                        strata_field=logical_field,
                        strata_value=_strata_value_string(token),
                        raw_rows=raw_counts[token],
                        valid_identities=valid_identities,
                        complete_identities=complete_identities,
                        paired_identities=paired_identities,
                        complete_coverage=(
                            complete_identities / valid_identities
                            if valid_identities
                            else None
                        ),
                        paired_coverage=(
                            paired_identities / valid_identities
                            if valid_identities
                            else None
                        ),
                    )
                )
    return BatchCoverage(entries=tuple(entries))
