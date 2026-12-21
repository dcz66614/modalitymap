"""Pairing engine (P060, T005).

Implements PROJECT_BOOK sections 5.3-5.6 and 5.9 over the
``IdentityIndex`` produced by ``modalitymap.core.identity``:

* Union ``U`` and all-modality intersection ``I`` over the per-modality
  valid identity sets ``S_i``; ``intersection_retention = |I| / |U|``
  (exposed as a ``PairingResult`` property, ``None`` when ``U`` is
  empty).
* Pairwise overlap ``P_ij = |S_i & S_j|`` keyed ``"a|b"`` with ``a``
  before ``b`` in modality order. The matrix diagonal is the
  per-modality valid count, carried in ``modality_counts``.
  Directional coverage ``"a->b" = |S_a & S_b| / |S_a|`` is ``None``
  on a zero denominator -- never ``0.0`` for an empty modality.
* Membership patterns ``A(x)`` for every identity in ``U``, classified
  ``COMPLETE`` (``|A| = k``), ``PARTIAL_PAIRED`` (``2 <= |A| < k``) or
  ``MODALITY_ONLY`` (``|A| = 1``), in deterministic order (pattern
  size descending, then modality-order tuple).
* The modality overlap graph (edge when ``P_ij > 0``): connectivity
  and the modality pairs sharing no identity. These facts describe
  identity overlap only; they make no model-trainability claim.
* Row accounting: every raw row must be classified exactly once
  (``VALID`` / ``DUPLICATE_AMBIGUOUS`` / ``MISSING_IDENTITY`` all
  count as classified) and ``unaccounted_rows`` must be 0.

The input ``IdentityIndex`` is validated before any counting and the
engine fails closed: an inconsistent index (for example a ``VALID``
row whose key is absent from its modality's valid set, or a
duplicate-group key present in a valid set) raises
``ModalityMapError`` instead of emitting a plausible-looking result
for corrupt input. An empty-but-consistent index (all rows missing)
yields zero counts with ``None`` coverages, not an error.

Expectation (``fully_paired`` vs ``mosaic``) changes interpretation
only, never counts. The frozen T002 contracts carry no expectation on
``IdentityIndex`` and no orphan field on ``MembershipPattern`` /
``PairingResult``, so orphan interpretation is exposed as the pure
helpers :func:`is_orphan_expected` and :func:`orphan_expected_count`
for the report layer (T007) to apply; per-modality complete coverage
``|S_i & I| / |S_i|`` is likewise exposed via
:func:`complete_coverage` (``|S_i & I| = |I|`` because ``I`` is a
subset of every ``S_i``).

Complexity is ``O(N + U * k)`` (book section 5.9): one validation
pass over the ``N`` row records, one membership pass over the valid
sets (``sum |S_i| <= U * k``), and pattern aggregation over at most
``2**k - 1 <= 7`` distinct patterns. There are no pairwise cell
comparisons. All output ordering is deterministic.
"""

from __future__ import annotations

from collections import Counter

from modalitymap.core.types import (
    Expectation,
    IdentityIndex,
    MembershipClass,
    MembershipPattern,
    ModalityMapError,
    PairingResult,
    ReasonCode,
    RowAccounting,
    RowStatus,
    TypedKey,
    validate_modalities,
)

__all__ = [
    "analyze_pairing",
    "complete_coverage",
    "is_orphan_expected",
    "orphan_expected_count",
]

_INCONSISTENT_CODE = "MM_PAIRING_INCONSISTENT_IDENTITY_INDEX"

_STATUS_REASON: dict[RowStatus, ReasonCode] = {
    RowStatus.VALID: ReasonCode.OK,
    RowStatus.DUPLICATE_AMBIGUOUS: ReasonCode.DUPLICATE_KEY,
    RowStatus.MISSING_IDENTITY: ReasonCode.MISSING_COMPONENT,
}


def _inconsistent(message: str) -> ModalityMapError:
    return ModalityMapError(message, code=_INCONSISTENT_CODE)


def _validate_identity_index(index: IdentityIndex) -> None:
    """Fail closed unless ``index`` is internally consistent.

    Checks the cross-references between ``raw_counts``,
    ``row_records``, ``valid_keys``, ``duplicate_groups`` and
    ``missing_rows`` so that every raw row is classified exactly once
    and the valid/duplicate/missing partitions agree everywhere.
    """
    modalities = index.modalities
    validate_modalities(modalities)
    modality_set = set(modalities)

    for field_name, mapping in (
        ("raw_counts", index.raw_counts),
        ("valid_keys", index.valid_keys),
        ("duplicate_groups", index.duplicate_groups),
        ("missing_rows", index.missing_rows),
    ):
        if set(mapping) != modality_set:
            raise _inconsistent(
                f"IdentityIndex.{field_name} modalities {sorted(mapping)} "
                f"!= index modalities {sorted(modality_set)}"
            )
    for modality in modalities:
        raw = index.raw_counts[modality]
        if isinstance(raw, bool) or not isinstance(raw, int) or raw < 0:
            raise _inconsistent(
                f"modality {modality!r}: raw count {raw!r} is not a "
                "non-negative integer"
            )

    # Per-modality row coverage: records must cover 0..raw-1 exactly once.
    records_by_modality: dict[str, dict[int, RowStatus]] = {m: {} for m in modalities}
    valid_keys_seen: dict[str, Counter[TypedKey]] = {m: Counter() for m in modalities}
    duplicate_keys_seen: dict[str, dict[TypedKey, list[int]]] = {
        m: {} for m in modalities
    }
    missing_seen: dict[str, list[int]] = {m: [] for m in modalities}

    for record in index.row_records:
        modality = record.modality
        if modality not in modality_set:
            raise _inconsistent(
                f"row record for unknown modality {modality!r}"
            )
        raw = index.raw_counts[modality]
        if not 0 <= record.row_index < raw:
            raise _inconsistent(
                f"modality {modality!r}: row index {record.row_index} "
                f"outside raw range 0..{raw - 1}"
            )
        if record.row_index in records_by_modality[modality]:
            raise _inconsistent(
                f"modality {modality!r}: row {record.row_index} "
                "classified more than once"
            )
        records_by_modality[modality][record.row_index] = record.status

        if _STATUS_REASON.get(record.status) is not record.reason:
            raise _inconsistent(
                f"modality {modality!r} row {record.row_index}: status "
                f"{record.status} paired with reason {record.reason}"
            )
        if record.status is RowStatus.MISSING_IDENTITY:
            if record.key is not None:
                raise _inconsistent(
                    f"modality {modality!r} row {record.row_index}: "
                    "missing-identity row carries a key"
                )
            missing_seen[modality].append(record.row_index)
        elif record.status is RowStatus.VALID:
            if record.key is None:
                raise _inconsistent(
                    f"modality {modality!r} row {record.row_index}: "
                    "valid row carries no key"
                )
            valid_keys_seen[modality][record.key] += 1
        else:  # DUPLICATE_AMBIGUOUS
            if record.key is None:
                raise _inconsistent(
                    f"modality {modality!r} row {record.row_index}: "
                    "duplicate-ambiguous row carries no key"
                )
            duplicate_keys_seen[modality].setdefault(record.key, []).append(
                record.row_index
            )

    for modality in modalities:
        raw = index.raw_counts[modality]
        if len(records_by_modality[modality]) != raw:
            raise _inconsistent(
                f"modality {modality!r}: {len(records_by_modality[modality])} "
                f"classified rows != {raw} raw rows"
            )

        valid = index.valid_keys[modality]
        groups = index.duplicate_groups[modality]
        missing = index.missing_rows[modality]

        # Valid partition: each valid key carried by exactly one VALID
        # row, and no VALID row key outside the valid set.
        if set(valid_keys_seen[modality]) != set(valid):
            raise _inconsistent(
                f"modality {modality!r}: VALID row keys do not match "
                "the valid key set"
            )
        repeated = [key for key, n in valid_keys_seen[modality].items() if n != 1]
        if repeated:
            raise _inconsistent(
                f"modality {modality!r}: valid key carried by more than "
                "one VALID row (should be duplicate-ambiguous)"
            )

        # Duplicate partition: groups are exactly the duplicate rows,
        # each group has >1 row, and no group key is also valid.
        if set(duplicate_keys_seen[modality]) != set(groups):
            raise _inconsistent(
                f"modality {modality!r}: duplicate-ambiguous row keys "
                "do not match the duplicate groups"
            )
        for key, indices in groups.items():
            if key in valid:
                raise _inconsistent(
                    f"modality {modality!r}: duplicate-group key is "
                    "present in the valid set"
                )
            if len(indices) < 2:
                raise _inconsistent(
                    f"modality {modality!r}: duplicate group has "
                    f"{len(indices)} row(s), expected at least 2"
                )
            if tuple(sorted(indices)) != tuple(indices) or len(set(indices)) != len(
                indices
            ):
                raise _inconsistent(
                    f"modality {modality!r}: duplicate group row indices "
                    "are not unique ascending indices"
                )
            if tuple(sorted(duplicate_keys_seen[modality][key])) != tuple(indices):
                raise _inconsistent(
                    f"modality {modality!r}: duplicate group rows do not "
                    "match the duplicate-ambiguous row records"
                )

        # Missing partition: exactly the missing-identity rows.
        if tuple(sorted(missing_seen[modality])) != tuple(missing):
            raise _inconsistent(
                f"modality {modality!r}: missing rows do not match the "
                "missing-identity row records"
            )


def _classify(pattern_size: int, modality_count: int) -> MembershipClass:
    if pattern_size == modality_count:
        return MembershipClass.COMPLETE
    if pattern_size >= 2:
        return MembershipClass.PARTIAL_PAIRED
    return MembershipClass.MODALITY_ONLY


def analyze_pairing(identity_index: IdentityIndex) -> PairingResult:
    """Compute union/intersection/pairwise/membership/graph/accounting.

    Raises ``ModalityMapError`` (code
    ``MM_PAIRING_INCONSISTENT_IDENTITY_INDEX``, or ``ConfigError``
    for an invalid modality set) when the index is inconsistent;
    never returns a result for corrupt input.
    """
    _validate_identity_index(identity_index)

    modalities = identity_index.modalities
    k = len(modalities)
    valid = identity_index.valid_keys
    rank = {name: position for position, name in enumerate(modalities)}

    # Membership pass: key -> modalities containing it, in modality
    # order because modalities are visited in order. O(sum |S_i|).
    membership: dict[TypedKey, list[str]] = {}
    for modality in modalities:
        for key in valid[modality]:
            membership.setdefault(key, []).append(modality)

    pattern_counts: Counter[tuple[str, ...]] = Counter(
        tuple(pattern) for pattern in membership.values()
    )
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

    union_count = len(membership)
    complete_count = sum(
        p.count for p in membership_patterns if p.classification is MembershipClass.COMPLETE
    )
    partial_paired_count = sum(
        p.count
        for p in membership_patterns
        if p.classification is MembershipClass.PARTIAL_PAIRED
    )
    modality_only_count = sum(
        p.count
        for p in membership_patterns
        if p.classification is MembershipClass.MODALITY_ONLY
    )
    # Identities present in every modality are exactly the COMPLETE
    # pattern, so the intersection count is the complete count.
    intersection_count = complete_count

    # Pairwise overlaps from pattern counts: at most 2**k - 1 <= 7
    # distinct patterns, each contributing to its modality pairs.
    pairwise_overlap: dict[str, int] = {
        f"{first}|{second}": 0
        for i, first in enumerate(modalities)
        for second in modalities[i + 1 :]
    }
    for pattern, count in pattern_counts.items():
        for i, first in enumerate(pattern):
            for second in pattern[i + 1 :]:
                pairwise_overlap[f"{first}|{second}"] += count

    modality_counts = {m: len(valid[m]) for m in modalities}
    pairwise_coverage: dict[str, float | None] = {}
    for first in modalities:
        for second in modalities:
            if first == second:
                continue
            pair_key = (
                f"{first}|{second}"
                if rank[first] < rank[second]
                else f"{second}|{first}"
            )
            denominator = modality_counts[first]
            pairwise_coverage[f"{first}->{second}"] = (
                pairwise_overlap[pair_key] / denominator if denominator else None
            )

    disconnected_pairs = tuple(
        (first, second)
        for i, first in enumerate(modalities)
        for second in modalities[i + 1 :]
        if pairwise_overlap[f"{first}|{second}"] == 0
    )
    adjacency: dict[str, set[str]] = {m: set() for m in modalities}
    for i, first in enumerate(modalities):
        for second in modalities[i + 1 :]:
            if pairwise_overlap[f"{first}|{second}"] > 0:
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
    overlap_graph_connected = len(visited) == k

    input_rows = sum(identity_index.raw_counts[m] for m in modalities)
    classified_rows = len(identity_index.row_records)
    unaccounted_rows = input_rows - classified_rows
    if unaccounted_rows != 0:  # validation already guarantees this
        raise _inconsistent(
            f"row accounting: {unaccounted_rows} unaccounted rows"
        )

    return PairingResult(
        modalities=modalities,
        modality_counts=modality_counts,
        raw_counts={m: identity_index.raw_counts[m] for m in modalities},
        union_count=union_count,
        intersection_count=intersection_count,
        pairwise_overlap=pairwise_overlap,
        pairwise_coverage=pairwise_coverage,
        membership_patterns=membership_patterns,
        complete_count=complete_count,
        partial_paired_count=partial_paired_count,
        modality_only_count=modality_only_count,
        duplicate_ambiguous_keys=identity_index.duplicate_ambiguous_keys,
        missing_identity_rows=identity_index.missing_identity_rows,
        overlap_graph_connected=overlap_graph_connected,
        disconnected_pairs=disconnected_pairs,
        row_accounting=RowAccounting(
            input_rows=input_rows,
            classified_rows=classified_rows,
            unaccounted_rows=unaccounted_rows,
        ),
    )


def complete_coverage(result: PairingResult) -> dict[str, float | None]:
    """Per-modality complete coverage ``|S_i & I| / |S_i|`` (book 5.3).

    ``I`` is a subset of every ``S_i``, so ``|S_i & I| = |I|``.
    ``None`` when the modality has no valid identities.
    """
    return {
        modality: (
            result.intersection_count / count if count else None
        )
        for modality, count in result.modality_counts.items()
    }


def is_orphan_expected(pattern: MembershipPattern, expectation: Expectation) -> bool:
    """Whether a pattern is an expected-missing orphan (book 5.5).

    Under ``FULLY_PAIRED``, ``PARTIAL_PAIRED`` and ``MODALITY_ONLY``
    patterns are orphans; under ``MOSAIC`` they are legitimate
    patterns and never flagged. Interpretation only -- counts are
    identical under both expectations.
    """
    if expectation is Expectation.MOSAIC:
        return False
    return pattern.classification is not MembershipClass.COMPLETE


def orphan_expected_count(result: PairingResult, expectation: Expectation) -> int:
    """Number of orphan-expected identities under ``expectation``.

    ``partial_paired + modality_only`` under ``FULLY_PAIRED``; 0
    under ``MOSAIC``.
    """
    if expectation is Expectation.MOSAIC:
        return 0
    return result.partial_paired_count + result.modality_only_count
