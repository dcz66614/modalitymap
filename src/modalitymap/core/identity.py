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
* Missing components are ``None``, NaN, NaT, ``pandas.NA``, the empty
  string, and (under TRIM) strings that trim to empty. Any missing
  component makes the whole row ``MISSING_IDENTITY`` with no key.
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
from datetime import date, datetime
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


def _is_missing_scalar(value: object) -> bool:
    """True for None / NaN / NaT / pandas.NA scalar values."""
    if value is None or value is pd.NA or value is pd.NaT:
        return True
    if isinstance(value, (float, np.floating)):
        return math.isnan(float(value))
    if isinstance(value, np.datetime64):
        return bool(np.isnat(value))
    return False


def _encode_component(
    value: object, normalization: Normalization
) -> tuple[str, Hashable] | None:
    """Encode one identity component; ``None`` means the component is missing."""
    if _is_missing_scalar(value):
        return None
    # bool must precede int: bool is an int subclass in Python.
    if isinstance(value, (bool, np.bool_)):
        return ("bool", bool(value))
    if isinstance(value, (int, np.integer)):
        return ("int", int(value))
    if isinstance(value, (float, np.floating)):
        return ("float", float(value))
    if isinstance(value, str):
        text = value.strip() if normalization is Normalization.TRIM else value
        if text == "":
            return None
        return ("str", text)
    if isinstance(value, (datetime, date, np.datetime64)):
        # str() canonicalizes date / datetime / Timestamp / datetime64
        # onto one textual form per precision (e.g. date(2024, 1, 1)
        # and np.datetime64("2024-01-01") both give "2024-01-01").
        return ("datetime", str(value))
    try:
        hash(value)
    except TypeError:
        raise InputError(
            f"unhashable identity component of type {type(value).__name__}",
            code="MM_INPUT_UNHASHABLE_IDENTITY",
        ) from None
    return (f"other:{type(value).__name__}", cast(Hashable, value))


def _family_of(value: object) -> TypeFamily:
    """Observed type family of a non-missing component value (book 5.8)."""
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
    # position -> modality -> observed families (non-missing components
    # only, up to the first missing component of each row).
    families_at_position: dict[int, dict[str, set[TypeFamily]]] = {}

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
                    break
                components.append(encoded)
                families_at_position.setdefault(position, {}).setdefault(
                    modality, set()
                ).add(_family_of(raw_value))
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
        if len(set(family_sets)) > 1 or any(len(fams) > 1 for fams in family_sets):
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
