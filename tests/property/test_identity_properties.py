"""T004 property tests: production identity vs the independent oracle.

Hypothesis generates small modality tables over a hostile value pool
(strict-typing traps, missing variants, whitespace, NumPy scalars,
dates); production ``build_identity_keys`` must equal the oracle's
``reference_identity_index`` field by field, and the row-accounting
invariants must hold. The fixed 1,000-scenario gate (seed 20261129)
cross-checks production against both the oracle and the generator's
by-construction truth.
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
from modalitymap.core.types import (
    Expectation,
    IdentityConfig,
    IdentityIndex,
    IdentitySource,
    ModalityInput,
    Normalization,
    RowStatus,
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
# np.datetime64("NaT") is included: the frozen contract makes every
# NaT a missing component, and since FIX-P060-01 the oracle treats it
# as missing exactly like production, so parity covers it here.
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
    # FIX-P060-09: sub-microsecond pd.Timedelta exact-ns spellings.
    pd.Timedelta(1500, unit="ns"),
    pd.Timedelta(1000, unit="ns"),
    np.timedelta64(1500, "ns"),
    pd.Timedelta(-1500, unit="ns"),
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


def _categorical_would_collide(values: Sequence[object]) -> bool:
    """True when pd.Categorical(values) can raise "categories must be unique".

    ``date``, ``datetime`` and ``np.datetime64`` values for the same
    instant are distinct pool entries, but pandas coerces them to one
    Timestamp category while factorizing a mixed column, which can
    produce duplicate categories and raise during generation
    (FIX-P060-03). Such columns are generated unwrapped instead; the
    values themselves (and the pool's type coverage) are unchanged,
    and single-representation date/datetime columns still exercise
    the categorical path.
    """
    representations: dict[pd.Timestamp, set[str]] = {}
    for value in values:
        if isinstance(value, datetime):  # before date: subclass
            tag = "datetime"
        elif isinstance(value, date):
            tag = "date"
        elif isinstance(value, np.datetime64):
            if np.isnat(value):
                continue
            tag = "np.datetime64"
        else:
            continue
        representations.setdefault(pd.Timestamp(value), set()).add(tag)
    return any(len(tags) > 1 for tags in representations.values())


@st.composite
def modality_tables(draw: st.DrawFn) -> tuple[list[ModalityInput], IdentityConfig]:
    source, fields = draw(st.sampled_from(_FIELD_SETS))
    normalization = draw(st.sampled_from(list(Normalization)))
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
        columns: dict[str, list[object]] = {
            f: [] for f in fields if f != "obs_names"
        }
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
            if categorical and not _categorical_would_collide(values):
                try:
                    frame_data[field_name] = pd.Categorical(values)
                except (TypeError, ValueError, OverflowError):
                    # Exotic pools (e.g. timedelta + int) cannot always
                    # form unique categories; fall back to plain column.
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
        expectation=Expectation.MOSAIC,
    )
    return inputs, config


def assert_index_invariants(index: IdentityIndex, inputs: Sequence[ModalityInput]) -> None:
    total_rows = sum(modality_input.n_obs for modality_input in inputs)
    assert len(index.row_records) == total_rows
    seen = [(r.modality, r.row_index) for r in index.row_records]
    assert len(set(seen)) == total_rows  # every row exactly once
    for modality in index.modalities:
        valid = index.valid_keys[modality]
        groups = index.duplicate_groups[modality]
        assert valid.isdisjoint(groups)  # duplicate keys never valid
        valid_rows = [
            r
            for r in index.row_records
            if r.modality == modality and r.status is RowStatus.VALID
        ]
        assert len(valid_rows) == len(valid)  # valid keys unique per modality
        assert {r.key for r in valid_rows} == set(valid)
        missing = index.missing_rows[modality]
        assert missing == tuple(sorted(missing))
        for row_index in missing:
            record = index.row_records[
                sum(
                    index.raw_counts[m]
                    for m in index.modalities[: index.modalities.index(modality)]
                )
                + row_index
            ]
            assert record.status is RowStatus.MISSING_IDENTITY
            assert record.key is None
        for indices in groups.values():
            assert len(indices) > 1
            assert indices == tuple(sorted(indices))
    # Duplicate groups are ordered by first row index.
    for modality in index.modalities:
        firsts = [indices[0] for indices in index.duplicate_groups[modality].values()]
        assert firsts == sorted(firsts)


# derandomize: fixed-seed reproducible examples on every machine (P2-16).
@settings(max_examples=250, deadline=None, derandomize=True)
@given(case=modality_tables())
def test_production_matches_oracle(case: tuple[list[ModalityInput], IdentityConfig]) -> None:
    inputs, config = case
    production = build_identity_keys(inputs, config)
    expected = oracle.reference_identity_index(inputs, config)
    assert production.modalities == expected.modalities
    assert production.raw_counts == expected.raw_counts
    assert production.valid_keys == expected.valid_keys
    assert production.duplicate_groups == expected.duplicate_groups
    assert production.missing_rows == expected.missing_rows
    assert production.row_records == expected.row_records
    assert production.type_family_mismatches == expected.type_family_mismatches
    assert_index_invariants(production, inputs)


def test_1000_scenario_parity_gate() -> None:
    """T004 gate: all 1,000 fixed-seed scenarios, production == oracle == truth."""
    scenarios = generate_scenarios(1000, MAIN_SEED)
    assert len(scenarios) == 1000
    for scenario in scenarios:
        inputs = [
            scenario.tables[modality].to_modality_input()
            for modality in scenario.modalities
        ]
        config = scenario.identity_config
        production = build_identity_keys(inputs, config)
        expected = oracle.reference_identity_index(inputs, config)

        assert production.valid_keys == expected.valid_keys, scenario.scenario_id
        assert production.duplicate_groups == expected.duplicate_groups, scenario.scenario_id
        assert production.missing_rows == expected.missing_rows, scenario.scenario_id
        assert production.row_records == expected.row_records, scenario.scenario_id
        assert production.type_family_mismatches == expected.type_family_mismatches, (
            scenario.scenario_id
        )
        # Gate metrics against the by-construction truth manifest.
        assert {
            m: len(production.valid_keys[m]) for m in production.modalities
        } == scenario.truth.modality_valid_counts, scenario.scenario_id
        assert production.duplicate_ambiguous_keys == (
            scenario.truth.duplicate_ambiguous_keys
        ), scenario.scenario_id
        assert production.missing_identity_rows == (
            scenario.truth.missing_identity_rows
        ), scenario.scenario_id
        assert production.raw_counts == scenario.truth.modality_raw_counts, (
            scenario.scenario_id
        )
        assert_index_invariants(production, inputs)
