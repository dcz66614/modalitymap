"""T005 property tests: production pairing vs the independent oracle.

Hypothesis generates small modality tables over a hostile value pool
(the same traps as T004: strict typing, missing variants, whitespace,
NumPy scalars, dates); production ``analyze_pairing`` over
``build_identity_keys`` must equal the oracle's ``reference_pairing``
on every ``PairingResult`` field, and the pairing invariants must
hold. The fixed 1,000-scenario gate (seed 20261129) cross-checks
production against both the oracle and the generator's
by-construction truth manifest.
"""

from __future__ import annotations

import importlib.util
import sys
from collections.abc import Sequence
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd  # type: ignore[import-untyped]
from hypothesis import given, settings
from hypothesis import strategies as st

from modalitymap.config import MAIN_SEED
from modalitymap.core.identity import build_identity_keys
from modalitymap.core.pairing import analyze_pairing, complete_coverage
from modalitymap.core.types import (
    Expectation,
    IdentityConfig,
    IdentityIndex,
    IdentitySource,
    MembershipClass,
    ModalityInput,
    Normalization,
    PairingResult,
)
from modalitymap.synthetic.generator import generate_scenarios

ORACLE_PATH = Path(__file__).resolve().parents[1] / "oracle" / "reference_pairing.py"


def _load_oracle() -> ModuleType:
    spec = importlib.util.spec_from_file_location("reference_pairing", ORACLE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["reference_pairing"] = module
    spec.loader.exec_module(module)
    return module


oracle = _load_oracle()

# Hostile component pool: every strictly-typed trap from the contract.
_COMPONENTS: list[object] = [
    "A",
    "B",
    " A",
    "A ",
    "",
    "   ",
    "1",
    "s1",
    "s2",
    1,
    2,
    0,
    1.0,
    2.5,
    True,
    False,
    None,
    float("nan"),
    pd.NA,
    pd.NaT,
    np.int64(1),
    np.int32(2),
    np.bool_(True),
    np.float64(1.0),
    date(2024, 1, 1),
    datetime(2024, 1, 1),
    datetime(2024, 1, 2, 3, 4, 5),
    np.datetime64("2024-01-01"),
    np.datetime64("2024-01-02T03:04:05"),
    np.datetime64("NaT"),
    # FIX-P060-08 exotic pool: timedelta spellings, Decimal, complex,
    # bytes, huge ints, infinities, offset datetime spellings.
    timedelta(days=1),
    np.timedelta64(24, "h"),
    np.timedelta64("NaT", "ns"),
    Decimal(1),
    Decimal("0.1"),
    Decimal("NaN"),
    1 + 2j,
    complex(float("nan"), 0),
    b"A",
    b"1",
    10**30,
    float("inf"),
    datetime(2024, 1, 1, tzinfo=UTC),
    datetime.fromisoformat("2024-01-01T01:00:00+01:00"),
]

_FIELD_SETS: list[tuple[IdentitySource, list[str]]] = [
    (IdentitySource.OBS_NAMES, ["obs_names"]),
    (IdentitySource.OBS_NAMES, ["sample_id", "obs_names"]),
    (IdentitySource.OBS_COLUMNS, ["cell_id"]),
    (IdentitySource.OBS_COLUMNS, ["sample_id", "cell_id"]),
]


@st.composite
def modality_tables(draw: st.DrawFn) -> tuple[list[ModalityInput], IdentityConfig]:
    source, fields = draw(st.sampled_from(_FIELD_SETS))
    normalization = draw(st.sampled_from(list(Normalization)))
    expectation = draw(st.sampled_from(list(Expectation)))
    modality_names = ["rna", "atac", "protein"][: draw(st.integers(2, 3))]
    inputs: list[ModalityInput] = []
    for modality in modality_names:
        n_rows = draw(st.integers(0, 9))
        rows = draw(
            st.lists(
                st.tuples(*[st.sampled_from(_COMPONENTS) for _ in fields]),
                min_size=n_rows,
                max_size=n_rows,
            )
        )
        categorical = draw(st.booleans())
        obs_names: list[object] = []
        columns: dict[str, list[object]] = {f: [] for f in fields if f != "obs_names"}
        for row_index, components in enumerate(rows):
            by_field = dict(zip(fields, components, strict=True))
            if "obs_names" in by_field:
                obs_names.append(by_field["obs_names"])
            else:
                obs_names.append(f"{modality}_obs{row_index}")
            for field_name in columns:
                columns[field_name].append(by_field[field_name])
        frame_data: dict[str, object] = {}
        for field_name, values in columns.items():
            if categorical:
                try:
                    frame_data[field_name] = pd.Categorical(values)
                except (TypeError, ValueError, OverflowError):
                    # Some hostile pools (several distinct null flavours)
                    # cannot form unique categories; fall back to a
                    # plain column rather than failing generation.
                    frame_data[field_name] = values
            else:
                frame_data[field_name] = values
        inputs.append(
            ModalityInput(
                name=modality,
                source_path=f"synthetic://{modality}",
                obs_names=obs_names,
                obs=pd.DataFrame(frame_data, index=range(n_rows)),
                n_vars=10,
            )
        )
    config = IdentityConfig(
        source=source,
        fields_by_modality={m: list(fields) for m in modality_names},
        normalization=normalization,
        expectation=expectation,
    )
    return inputs, config


def assert_pairing_invariants(
    index: IdentityIndex, result: PairingResult, inputs: Sequence[ModalityInput]
) -> None:
    modalities = result.modalities
    k = len(modalities)
    valid = index.valid_keys

    # Pattern accounting: every union identity in exactly one pattern.
    assert sum(p.count for p in result.membership_patterns) == result.union_count
    assert (
        result.complete_count + result.partial_paired_count + result.modality_only_count
        == result.union_count
    )
    assert result.intersection_count == result.complete_count
    for pattern in result.membership_patterns:
        assert pattern.count > 0
        # Pattern modalities are in modality order, without repeats.
        ranks = [modalities.index(m) for m in pattern.modalities]
        assert ranks == sorted(set(ranks))
        size = len(pattern.modalities)
        expected_class = (
            MembershipClass.COMPLETE
            if size == k
            else MembershipClass.PARTIAL_PAIRED
            if size >= 2
            else MembershipClass.MODALITY_ONLY
        )
        assert pattern.classification is expected_class
    # Deterministic pattern ordering (size desc, modality-order tuple).
    rank = {name: i for i, name in enumerate(modalities)}
    order_keys = [
        (-len(p.modalities), tuple(rank[m] for m in p.modalities))
        for p in result.membership_patterns
    ]
    assert order_keys == sorted(order_keys)

    # Diagonal == per-modality valid counts; pairwise symmetric counts.
    assert result.modality_counts == {m: len(valid[m]) for m in modalities}
    for i, first in enumerate(modalities):
        assert result.modality_counts[first] == len(valid[first])  # diagonal
        for second in modalities[i + 1 :]:
            shared = result.pairwise_overlap[f"{first}|{second}"]
            assert shared == len(set(valid[first]) & set(valid[second]))
            # Directional coverages derive from the same symmetric count.
            for source, target in ((first, second), (second, first)):
                denominator = len(valid[source])
                coverage = result.pairwise_coverage[f"{source}->{target}"]
                if denominator == 0:
                    assert coverage is None
                else:
                    assert coverage == shared / denominator
            # Disconnected pairs are exactly the zero-shared pairs.
            assert ((first, second) in result.disconnected_pairs) == (shared == 0)

    # Union / intersection by direct set arithmetic.
    union_keys: set[object] = set()
    for modality in modalities:
        union_keys |= set(valid[modality])
    assert result.union_count == len(union_keys)
    intersection_keys = set(valid[modalities[0]])
    for modality in modalities[1:]:
        intersection_keys &= set(valid[modality])
    assert result.intersection_count == len(intersection_keys)
    if result.union_count == 0:
        assert result.intersection_retention is None
    else:
        assert result.intersection_retention == (
            result.intersection_count / result.union_count
        )

    # Complete coverage helper agrees with |S_i & I| / |S_i|.
    coverage = complete_coverage(result)
    for modality in modalities:
        if len(valid[modality]) == 0:
            assert coverage[modality] is None
        else:
            assert coverage[modality] == len(
                set(valid[modality]) & intersection_keys
            ) / len(valid[modality])

    # Graph connectivity: connected iff every modality reaches every
    # other through positive-overlap edges.
    adjacency: dict[str, set[str]] = {m: set() for m in modalities}
    for i, first in enumerate(modalities):
        for second in modalities[i + 1 :]:
            if result.pairwise_overlap[f"{first}|{second}"] > 0:
                adjacency[first].add(second)
                adjacency[second].add(first)
    visited: set[str] = set()
    stack = [modalities[0]]
    while stack:
        node = stack.pop()
        if node not in visited:
            visited.add(node)
            stack.extend(adjacency[node] - visited)
    assert result.overlap_graph_connected == (len(visited) == k)

    # Row accounting: nothing dropped, nothing double-counted.
    total_rows = sum(modality_input.n_obs for modality_input in inputs)
    assert result.row_accounting.input_rows == total_rows
    assert result.row_accounting.classified_rows == total_rows
    assert result.row_accounting.unaccounted_rows == 0
    assert result.raw_counts == {m: index.raw_counts[m] for m in modalities}
    assert result.duplicate_ambiguous_keys == index.duplicate_ambiguous_keys
    assert result.missing_identity_rows == index.missing_identity_rows


# derandomize: fixed-seed reproducible examples on every machine (P2-16).
@settings(max_examples=250, deadline=None, derandomize=True)
@given(case=modality_tables())
def test_production_pairing_matches_oracle(
    case: tuple[list[ModalityInput], IdentityConfig],
) -> None:
    inputs, config = case
    index = build_identity_keys(inputs, config)
    production = analyze_pairing(index)
    expected = oracle.reference_pairing(index)

    assert production.modalities == expected.modalities
    assert production.modality_counts == expected.modality_counts
    assert production.raw_counts == expected.raw_counts
    assert production.union_count == expected.union_count
    assert production.intersection_count == expected.intersection_count
    assert production.pairwise_overlap == expected.pairwise_overlap
    assert production.pairwise_coverage == expected.pairwise_coverage
    assert production.membership_patterns == expected.membership_patterns
    assert production.complete_count == expected.complete_count
    assert production.partial_paired_count == expected.partial_paired_count
    assert production.modality_only_count == expected.modality_only_count
    assert production.duplicate_ambiguous_keys == expected.duplicate_ambiguous_keys
    assert production.missing_identity_rows == expected.missing_identity_rows
    assert production.overlap_graph_connected == expected.overlap_graph_connected
    assert production.disconnected_pairs == expected.disconnected_pairs
    assert production.row_accounting == expected.row_accounting
    assert production == expected
    assert_pairing_invariants(index, production, inputs)


def test_1000_scenario_pairing_parity_gate() -> None:
    """T005 gate: all 1,000 fixed-seed scenarios, production == oracle == truth."""
    scenarios = generate_scenarios(1000, MAIN_SEED)
    assert len(scenarios) == 1000
    for scenario in scenarios:
        inputs = [
            scenario.tables[modality].to_modality_input()
            for modality in scenario.modalities
        ]
        config = scenario.identity_config
        index = build_identity_keys(inputs, config)
        production = analyze_pairing(index)
        expected = oracle.reference_pairing(index)
        sid = scenario.scenario_id

        # Field-by-field oracle parity.
        assert production.modalities == expected.modalities, sid
        assert production.modality_counts == expected.modality_counts, sid
        assert production.raw_counts == expected.raw_counts, sid
        assert production.union_count == expected.union_count, sid
        assert production.intersection_count == expected.intersection_count, sid
        assert production.pairwise_overlap == expected.pairwise_overlap, sid
        assert production.pairwise_coverage == expected.pairwise_coverage, sid
        assert production.membership_patterns == expected.membership_patterns, sid
        assert production.complete_count == expected.complete_count, sid
        assert production.partial_paired_count == expected.partial_paired_count, sid
        assert production.modality_only_count == expected.modality_only_count, sid
        assert production.duplicate_ambiguous_keys == (
            expected.duplicate_ambiguous_keys
        ), sid
        assert production.missing_identity_rows == expected.missing_identity_rows, sid
        assert production.overlap_graph_connected == (
            expected.overlap_graph_connected
        ), sid
        assert production.disconnected_pairs == expected.disconnected_pairs, sid
        assert production.row_accounting == expected.row_accounting, sid
        assert production == expected, sid

        # Generator truth manifest (computed by construction).
        truth = scenario.truth
        assert production.union_count == truth.union, sid
        assert production.intersection_count == truth.intersection, sid
        assert production.complete_count == truth.complete, sid
        assert production.partial_paired_count == truth.partial_paired, sid
        assert production.modality_only_count == truth.modality_only, sid
        assert production.modality_counts == truth.modality_valid_counts, sid
        assert production.raw_counts == truth.modality_raw_counts, sid
        assert production.pairwise_overlap == truth.pairwise_overlap, sid
        assert production.duplicate_ambiguous_keys == (
            truth.duplicate_ambiguous_keys
        ), sid
        assert production.missing_identity_rows == truth.missing_identity_rows, sid
        assert {
            "+".join(p.modalities): p.count for p in production.membership_patterns
        } == truth.membership_patterns, sid
        assert production.row_accounting.input_rows == (
            truth.row_accounting["input_rows"]
        ), sid
        assert production.row_accounting.classified_rows == (
            truth.row_accounting["classified_rows"]
        ), sid
        assert production.row_accounting.unaccounted_rows == (
            truth.row_accounting["unaccounted_rows"]
        ), sid

        assert_pairing_invariants(index, production, inputs)
