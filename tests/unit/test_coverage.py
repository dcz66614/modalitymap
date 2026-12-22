"""T006 unit tests: batch/strata coverage (book sections 5.7, 3.4)."""

from __future__ import annotations

import dataclasses
import math
from collections import Counter
from datetime import date, datetime, timedelta
from decimal import Decimal

import numpy as np
import pandas as pd  # type: ignore[import-untyped]
import pytest

from modalitymap.core.coverage import MISSING_STRATA_VALUE, compute_batch_coverage
from modalitymap.core.identity import build_identity_keys
from modalitymap.core.pairing import analyze_pairing
from modalitymap.core.types import (
    BatchCoverage,
    BatchCoverageEntry,
    ConfigError,
    Expectation,
    IdentityConfig,
    IdentityIndex,
    IdentitySource,
    InputError,
    ModalityInput,
    ModalityMapError,
    Normalization,
    PairingResult,
    RowStatus,
    TypedKey,
)
from modalitymap.synthetic.generator import Scenario, generate_scenarios
from modalitymap.synthetic.presets import fixed_example_7_2, preset_mm_g


def make_input(
    name: str,
    obs_names: list[object],
    obs: dict[str, object] | None = None,
) -> ModalityInput:
    frame = pd.DataFrame(obs if obs is not None else {}, index=range(len(obs_names)))
    return ModalityInput(
        name=name,
        source_path=f"synthetic://{name}",
        obs_names=list(obs_names),
        obs=frame,
        n_vars=10,
    )


def make_config(
    modalities: list[str],
    fields: list[str] | None = None,
) -> IdentityConfig:
    return IdentityConfig(
        source=IdentitySource.OBS_NAMES,
        fields_by_modality={m: list(fields or ["obs_names"]) for m in modalities},
        normalization=Normalization.EXACT,
        expectation=Expectation.MOSAIC,
    )


def cover(
    inputs: list[ModalityInput],
    strata_field_map: dict[str, dict[str, str | None]] | None,
    fields: list[str] | None = None,
) -> tuple[IdentityIndex, PairingResult, BatchCoverage]:
    index = build_identity_keys(inputs, make_config([i.name for i in inputs], fields))
    pairing = analyze_pairing(index)
    return index, pairing, compute_batch_coverage(inputs, index, pairing, strata_field_map)


def entries_by_key(
    coverage: BatchCoverage,
) -> dict[tuple[str, str, str], BatchCoverageEntry]:
    return {
        (entry.modality, entry.strata_field, entry.strata_value): entry
        for entry in coverage.entries
    }


def object_series(values: list[object]) -> pd.Series:
    """Object-dtype series preserving the exact scalars given."""
    return pd.Series(values, dtype=object)


# ---------------------------------------------------------------------------
# Book section 7.2 hand-computed coverage by sample_id strata
# ---------------------------------------------------------------------------


def test_section_7_2_sample_strata_hand_computed() -> None:
    scenario = fixed_example_7_2()
    inputs = [scenario.tables[m].to_modality_input() for m in scenario.modalities]
    _, _, coverage = cover(
        inputs,
        {"sample_id": {m: "sample_id" for m in scenario.modalities}},
        fields=["sample_id", "obs_names"],
    )

    def entry(
        modality: str,
        value: str,
        raw: int,
        valid: int,
        complete: int,
        paired: int,
    ) -> BatchCoverageEntry:
        return BatchCoverageEntry(
            modality=modality,
            strata_field="sample_id",
            strata_value=value,
            raw_rows=raw,
            valid_identities=valid,
            complete_identities=complete,
            paired_identities=paired,
            complete_coverage=complete / valid if valid else None,
            paired_coverage=paired / valid if valid else None,
        )

    # Identities: s1:A complete; s1:B rna+atac; s1:C rna+protein;
    # s2:A rna+protein; s2:B atac-only.
    assert coverage.entries == (
        entry("rna", "str:s1", 3, 3, 1, 3),
        entry("rna", "str:s2", 1, 1, 0, 1),
        entry("atac", "str:s1", 2, 2, 1, 2),
        entry("atac", "str:s2", 1, 1, 0, 0),
        entry("protein", "str:s1", 2, 2, 1, 2),
        entry("protein", "str:s2", 1, 1, 0, 1),
    )


# ---------------------------------------------------------------------------
# MM-G: modality-specific batch labels stay per-modality
# ---------------------------------------------------------------------------


def test_mm_g_batch_labels_are_per_modality() -> None:
    scenario = preset_mm_g()
    inputs = [scenario.tables[m].to_modality_input() for m in scenario.modalities]
    _, pairing, coverage = cover(inputs, dict(scenario.strata_field_map))

    by_key = entries_by_key(coverage)
    assert set(by_key) == {
        ("rna", "batch_id", "str:rna_batch_A"),
        ("atac", "batch_id", "str:atac_batch_X"),
        ("protein", "batch_id", "str:prot_batch_1"),
    }
    rna = by_key[("rna", "batch_id", "str:rna_batch_A")]
    assert (rna.raw_rows, rna.valid_identities) == (4, 4)
    assert (rna.complete_identities, rna.paired_identities) == (3, 3)
    assert rna.complete_coverage == pytest.approx(0.75)
    assert rna.paired_coverage == pytest.approx(0.75)
    for modality, label in (("atac", "str:atac_batch_X"), ("protein", "str:prot_batch_1")):
        entry = by_key[(modality, "batch_id", label)]
        assert (entry.raw_rows, entry.valid_identities) == (3, 3)
        assert entry.complete_coverage == 1.0
        assert entry.paired_coverage == 1.0
    # No cross-modality joining happened: complete identities summed
    # per modality equal the pairing intersection, and pairing itself
    # is untouched by the coverage computation.
    assert pairing.intersection_count == 3
    assert pairing.union_count == 4


def test_batch_id_is_not_an_identity_component() -> None:
    # The same barcode in two batches of one modality stays a
    # duplicate identity: batch strata never rescue pairing.
    inputs = [
        make_input("rna", ["A", "A"], {"batch_id": ["b1", "b2"]}),
        make_input("atac", ["A"], {"batch_id": ["b1"]}),
        make_input("protein", ["A"], {"batch_id": ["b1"]}),
    ]
    _, pairing, coverage = cover(
        inputs, {"batch_id": {"rna": "batch_id", "atac": "batch_id", "protein": "batch_id"}}
    )
    assert pairing.modality_counts == {"rna": 0, "atac": 1, "protein": 1}
    assert pairing.union_count == 1
    assert pairing.complete_count == 0
    assert pairing.partial_paired_count == 1

    by_key = entries_by_key(coverage)
    for label in ("str:b1", "str:b2"):
        rna = by_key[("rna", "batch_id", label)]
        assert (rna.raw_rows, rna.valid_identities) == (1, 0)
        assert rna.complete_coverage is None
        assert rna.paired_coverage is None
    atac = by_key[("atac", "batch_id", "str:b1")]
    assert (atac.valid_identities, atac.complete_identities, atac.paired_identities) == (
        1,
        0,
        1,
    )
    assert atac.complete_coverage == 0.0  # real zero, not null
    assert atac.paired_coverage == 1.0


# ---------------------------------------------------------------------------
# Missing-stratum bucket and raw-row conservation
# ---------------------------------------------------------------------------


def test_missing_strata_bucket_conserves_raw_rows() -> None:
    inputs = [
        make_input(
            "rna",
            ["A", "B", "C", "D", ""],
            {"batch_id": object_series(["b1", None, "", float("nan"), "b1"])},
        ),
        make_input(
            "atac",
            ["A", "B", "C", "D"],
            {"batch_id": ["b1", "b1", "b1", "b1"]},
        ),
        make_input("protein", ["A", "B"], {"batch_id": ["b1", "b1"]}),
    ]
    index, _, coverage = cover(
        inputs, {"batch_id": {"rna": "batch_id", "atac": "batch_id", "protein": "batch_id"}}
    )
    by_key = entries_by_key(coverage)

    # A and B are complete; C and D are rna+atac paired. The rna
    # missing-identity row (batch b1) counts raw-only.
    rna_b1 = by_key[("rna", "batch_id", "str:b1")]
    assert (rna_b1.raw_rows, rna_b1.valid_identities) == (2, 1)
    assert (rna_b1.complete_identities, rna_b1.paired_identities) == (1, 1)
    rna_missing = by_key[("rna", "batch_id", MISSING_STRATA_VALUE)]
    assert (rna_missing.raw_rows, rna_missing.valid_identities) == (3, 3)
    assert (rna_missing.complete_identities, rna_missing.paired_identities) == (1, 3)
    assert rna_missing.complete_coverage == pytest.approx(1 / 3)
    assert rna_missing.paired_coverage == 1.0

    for modality in index.modalities:
        total = sum(
            entry.raw_rows for entry in coverage.entries if entry.modality == modality
        )
        assert total == index.raw_counts[modality]

    # The missing bucket sorts last within its modality/field group.
    rna_values = [
        entry.strata_value for entry in coverage.entries if entry.modality == "rna"
    ]
    assert rna_values == ["str:b1", MISSING_STRATA_VALUE]


def test_whitespace_stratum_is_a_real_string_bucket() -> None:
    inputs = [
        make_input("rna", ["A", "B"], {"batch_id": object_series([" ", "b1"])}),
        make_input("atac", ["A", "B"], {"batch_id": ["b1", "b1"]}),
    ]
    _, _, coverage = cover(inputs, {"batch_id": {"rna": "batch_id", "atac": "batch_id"}})
    rna_values = {
        entry.strata_value for entry in coverage.entries if entry.modality == "rna"
    }
    assert rna_values == {"str: ", "str:b1"}


def test_zero_denominator_coverage_is_null_not_zero() -> None:
    inputs = [
        make_input("rna", ["A", "A", "B"], {"batch_id": ["b1", "b1", "b2"]}),
        make_input("atac", ["A", "B"], {"batch_id": ["b1", "b2"]}),
    ]
    _, _, coverage = cover(inputs, {"batch_id": {"rna": "batch_id", "atac": "batch_id"}})
    by_key = entries_by_key(coverage)

    # rna b1 holds only duplicate rows: raw 2, no valid identities.
    rna_b1 = by_key[("rna", "batch_id", "str:b1")]
    assert (rna_b1.raw_rows, rna_b1.valid_identities) == (2, 0)
    assert rna_b1.complete_coverage is None
    assert rna_b1.paired_coverage is None
    # atac b1's A is valid but unpaired (duplicate in rna): real 0.0.
    atac_b1 = by_key[("atac", "batch_id", "str:b1")]
    assert atac_b1.valid_identities == 1
    assert atac_b1.complete_coverage == 0.0
    assert atac_b1.paired_coverage == 0.0
    # B is complete in both modalities.
    assert by_key[("rna", "batch_id", "str:b2")].complete_coverage == 1.0


# ---------------------------------------------------------------------------
# Typed strata values and ordering
# ---------------------------------------------------------------------------


def test_strata_values_are_strictly_typed() -> None:
    values: list[object] = [1, "1", True, 1.0, 1]
    inputs = [
        make_input("rna", ["A", "B", "C", "D", "E"], {"batch_id": object_series(values)}),
        make_input(
            "atac", ["A", "B", "C", "D", "E"], {"batch_id": object_series(list(values))}
        ),
    ]
    _, _, coverage = cover(inputs, {"batch_id": {"rna": "batch_id", "atac": "batch_id"}})
    rna_entries = [entry for entry in coverage.entries if entry.modality == "rna"]
    # int 1, "1", True and 1.0 are four distinct strata; the second
    # int 1 joins the int bucket. Order is strata-value string order.
    assert [entry.strata_value for entry in rna_entries] == [
        "bool:True",
        "float:1.0",
        "int:1",
        "str:1",
    ]
    assert [entry.raw_rows for entry in rna_entries] == [1, 1, 2, 1]
    assert all(entry.complete_coverage == 1.0 for entry in rna_entries)


def test_datetime_strata_bucket_by_instant() -> None:
    inputs = [
        make_input(
            "rna",
            ["A", "B", "C"],
            {
                "batch_id": object_series(
                    [
                        pd.Timestamp("2024-01-01"),
                        np.datetime64("2024-01-01"),
                        datetime(2024, 1, 2),
                    ]
                )
            },
        ),
        make_input(
            "atac",
            ["A", "B", "C"],
            {
                "batch_id": object_series(
                    [
                        datetime(2024, 1, 1),
                        date(2024, 1, 1),
                        np.datetime64("2024-01-02"),
                    ]
                )
            },
        ),
    ]
    _, _, coverage = cover(inputs, {"batch_id": {"rna": "batch_id", "atac": "batch_id"}})
    by_key = entries_by_key(coverage)
    jan1 = by_key[("rna", "batch_id", "datetime:2024-01-01T00:00:00")]
    assert (jan1.raw_rows, jan1.valid_identities, jan1.complete_identities) == (2, 2, 2)
    jan2 = by_key[("atac", "batch_id", "datetime:2024-01-02T00:00:00")]
    assert (jan2.raw_rows, jan2.valid_identities) == (1, 1)


def test_entry_ordering_modality_field_value_missing_last() -> None:
    inputs = [
        make_input(
            "rna",
            ["A", "B", "C", "D"],
            {
                "batch_id": object_series(["b2", "b10", "b1", None]),
                "sample_id": ["s1", "s1", "s1", "s1"],
            },
        ),
        make_input(
            "atac",
            ["A", "B", "C", "D"],
            {"batch_id": ["b1"] * 4, "sample_id": ["s1"] * 4},
        ),
    ]
    _, _, coverage = cover(
        inputs,
        {
            "batch_id": {"rna": "batch_id", "atac": "batch_id"},
            "sample_id": {"rna": "sample_id", "atac": "sample_id"},
        },
    )
    sequence = [
        (entry.modality, entry.strata_field, entry.strata_value)
        for entry in coverage.entries
    ]
    assert sequence == [
        ("rna", "batch_id", "str:b1"),
        ("rna", "batch_id", "str:b10"),
        ("rna", "batch_id", "str:b2"),
        ("rna", "batch_id", MISSING_STRATA_VALUE),
        ("rna", "sample_id", "str:s1"),
        ("atac", "batch_id", "str:b1"),
        ("atac", "sample_id", "str:s1"),
    ]


# ---------------------------------------------------------------------------
# Configuration discipline and fail-closed errors
# ---------------------------------------------------------------------------


def test_unconfigured_modalities_produce_no_entries() -> None:
    inputs = [
        make_input("rna", ["A"], {"batch_id": ["b1"]}),
        make_input("atac", ["A"], {"batch_id": ["b1"]}),
    ]
    _, _, only_rna = cover(inputs, {"batch_id": {"rna": "batch_id"}})
    assert {entry.modality for entry in only_rna.entries} == {"rna"}

    _, _, none_column = cover(
        inputs, {"batch_id": {"rna": None, "atac": "batch_id"}}
    )
    assert {entry.modality for entry in none_column.entries} == {"atac"}

    _, _, empty = cover(inputs, {})
    assert empty.entries == ()
    _, _, none_map = cover(inputs, None)
    assert none_map.entries == ()
    _, _, all_none = cover(inputs, {"batch_id": {"rna": None, "atac": None}})
    assert all_none.entries == ()


def test_zero_row_modality_produces_no_entries() -> None:
    inputs = [
        make_input("rna", ["A"], {"batch_id": ["b1"]}),
        make_input("atac", ["A"], {"batch_id": ["b1"]}),
        make_input("protein", [], {"batch_id": []}),
    ]
    _, _, coverage = cover(
        inputs,
        {"batch_id": {"rna": "batch_id", "atac": "batch_id", "protein": "batch_id"}},
    )
    assert {entry.modality for entry in coverage.entries} == {"rna", "atac"}


def test_missing_strata_column_raises_stable_error() -> None:
    inputs = [
        make_input("rna", ["A"], {"batch_id": ["b1"]}),
        make_input("atac", ["A"], {}),
    ]
    with pytest.raises(InputError) as excinfo:
        cover(inputs, {"batch_id": {"rna": "batch_id", "atac": "batch_id"}})
    assert excinfo.value.code == "MM_INPUT_STRATA_COLUMN_MISSING"
    assert "atac" in excinfo.value.message
    assert "batch_id" in excinfo.value.message


def test_duplicate_strata_column_labels_raise_ambiguous_error() -> None:
    frame = pd.DataFrame([[1, 2]], columns=["batch_id", "batch_id"])
    inputs = [
        ModalityInput(
            name="rna",
            source_path="synthetic://rna",
            obs_names=["A"],
            obs=frame,
            n_vars=10,
        ),
        make_input("atac", ["A"], {"batch_id": ["b1"]}),
    ]
    with pytest.raises(InputError) as excinfo:
        cover(inputs, {"batch_id": {"rna": "batch_id", "atac": "batch_id"}})
    assert excinfo.value.code == "MM_INPUT_STRATA_COLUMN_AMBIGUOUS"


def test_unhashable_strata_value_raises_stable_error() -> None:
    inputs = [
        make_input("rna", ["A", "B"], {"batch_id": object_series([[1], [2]])}),
        make_input("atac", ["A", "B"], {"batch_id": ["b1", "b1"]}),
    ]
    with pytest.raises(InputError) as excinfo:
        cover(inputs, {"batch_id": {"rna": "batch_id", "atac": "batch_id"}})
    assert excinfo.value.code == "MM_INPUT_UNHASHABLE_STRATA"


def test_unknown_modality_in_strata_map_raises_config_error() -> None:
    inputs = [make_input("rna", ["A"]), make_input("atac", ["A"])]
    with pytest.raises(ConfigError) as excinfo:
        cover(inputs, {"batch_id": {"rna": "batch_id", "protein": "batch_id"}})
    assert excinfo.value.code == "MM_CONFIG_STRATA_FIELD_MODALITIES"


def test_inconsistent_pairing_result_raises() -> None:
    inputs = [
        make_input("rna", ["A", "B"], {"batch_id": ["b1", "b1"]}),
        make_input("atac", ["A", "B"], {"batch_id": ["b1", "b1"]}),
    ]
    index, pairing, _ = cover(inputs, {"batch_id": {"rna": "batch_id", "atac": "batch_id"}})
    corrupted = dataclasses.replace(pairing, intersection_count=99)
    with pytest.raises(ModalityMapError) as excinfo:
        compute_batch_coverage(
            inputs, index, corrupted, {"batch_id": {"rna": "batch_id", "atac": "batch_id"}}
        )
    assert excinfo.value.code == "MM_COVERAGE_INCONSISTENT_INPUTS"


# ---------------------------------------------------------------------------
# 1,000-scenario gate: production == independent brute-force recomputation
# ---------------------------------------------------------------------------


def _brute_force_is_missing(value: object) -> bool:
    if value is None or value is pd.NA or value is pd.NaT:
        return True
    if isinstance(value, (float, np.floating)) and math.isnan(float(value)):
        return True
    if isinstance(value, np.datetime64) and bool(np.isnat(value)):
        return True
    return isinstance(value, str) and value == ""


def _brute_force_display(value: object) -> str:
    """Typed strata string form, written from the coverage contract."""
    if _brute_force_is_missing(value):
        return "<missing>"
    if isinstance(value, (bool, np.bool_)):
        return f"bool:{bool(value)}"
    if isinstance(value, (int, np.integer)):
        return f"int:{int(value)}"
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return f"float:{0.0 if number == 0.0 else number!r}"
    if isinstance(value, str):
        return f"str:{value}"
    if isinstance(value, (datetime, date, np.datetime64)):
        return f"datetime:{pd.Timestamp(value).isoformat()}"
    return f"other:{type(value).__name__}:{value!r}"


def _brute_force_coverage(
    inputs: list[ModalityInput],
    index: IdentityIndex,
    strata_field_map: dict[str, dict[str, str]],
) -> dict[tuple[str, str, str], tuple[int, int, int, int, float | None, float | None]]:
    """Plain set arithmetic over the IdentityIndex and raw tables.

    Deliberately shares no code with coverage.py: membership comes
    from intersecting the per-modality valid sets, buckets from
    counting raw table rows, identity buckets from the VALID row
    records.
    """
    modalities = index.modalities
    k = len(modalities)
    membership: dict[TypedKey, set[str]] = {}
    for modality in modalities:
        for key in index.valid_keys[modality]:
            membership.setdefault(key, set()).add(modality)
    valid_row: dict[str, dict[TypedKey, int]] = {m: {} for m in modalities}
    for record in index.row_records:
        if record.status is RowStatus.VALID and record.key is not None:
            valid_row[record.modality][record.key] = record.row_index
    by_name = {modality_input.name: modality_input for modality_input in inputs}

    expected: dict[
        tuple[str, str, str], tuple[int, int, int, int, float | None, float | None]
    ] = {}
    for modality in modalities:
        for logical_field, per_modality in strata_field_map.items():
            if modality not in per_modality:
                continue
            values = by_name[modality].obs[per_modality[modality]].tolist()
            buckets = [_brute_force_display(value) for value in values]
            raw = Counter(buckets)
            valid: Counter[str] = Counter()
            complete: Counter[str] = Counter()
            paired: Counter[str] = Counter()
            for key, row_index in valid_row[modality].items():
                bucket = buckets[row_index]
                valid[bucket] += 1
                if len(membership[key]) == k:
                    complete[bucket] += 1
                if len(membership[key]) >= 2:
                    paired[bucket] += 1
            for bucket, raw_rows in raw.items():
                valid_n = valid.get(bucket, 0)
                complete_n = complete.get(bucket, 0)
                paired_n = paired.get(bucket, 0)
                expected[(modality, logical_field, bucket)] = (
                    raw_rows,
                    valid_n,
                    complete_n,
                    paired_n,
                    complete_n / valid_n if valid_n else None,
                    paired_n / valid_n if valid_n else None,
                )
    return expected


@pytest.fixture(scope="module")
def scenarios_1000() -> list[Scenario]:
    return generate_scenarios(1000, 20261129)


def test_1000_scenarios_match_brute_force(scenarios_1000: list[Scenario]) -> None:
    assert len(scenarios_1000) == 1000
    mismatches: list[str] = []
    for scenario in scenarios_1000:
        inputs = [scenario.tables[m].to_modality_input() for m in scenario.modalities]
        index = build_identity_keys(inputs, scenario.identity_config)
        pairing = analyze_pairing(index)
        produced = compute_batch_coverage(inputs, index, pairing, scenario.strata_field_map)
        expected = _brute_force_coverage(inputs, index, scenario.strata_field_map)
        got = {
            (entry.modality, entry.strata_field, entry.strata_value): (
                entry.raw_rows,
                entry.valid_identities,
                entry.complete_identities,
                entry.paired_identities,
                entry.complete_coverage,
                entry.paired_coverage,
            )
            for entry in produced.entries
        }
        if got != expected:
            mismatches.append(scenario.scenario_id)
            continue
        # Ordering: modality order, field order, value order, missing last.
        modality_rank = {m: rank for rank, m in enumerate(index.modalities)}
        field_rank = {f: rank for rank, f in enumerate(scenario.strata_field_map)}
        order_keys = [
            (
                modality_rank[entry.modality],
                field_rank[entry.strata_field],
                entry.strata_value == MISSING_STRATA_VALUE,
                entry.strata_value,
            )
            for entry in produced.entries
        ]
        assert order_keys == sorted(order_keys), scenario.scenario_id
        # Raw-row conservation per configured modality/field.
        for modality in index.modalities:
            for logical_field in scenario.strata_field_map:
                total = sum(
                    entry.raw_rows
                    for entry in produced.entries
                    if entry.modality == modality and entry.strata_field == logical_field
                )
                assert total == index.raw_counts[modality], scenario.scenario_id
    assert mismatches == [], f"brute-force mismatches in scenarios: {mismatches[:10]}"


# ---------------------------------------------------------------------------
# FIX-P060-08: exotic strata bucketing (P2-06/09)
# ---------------------------------------------------------------------------


def test_timedelta_strata_merge_spellings_and_nat_missing() -> None:
    inputs = [
        make_input(
            "rna",
            ["A", "B", "C"],
            {
                "batch_id": object_series(
                    [np.timedelta64(1, "D"), timedelta(hours=24), np.timedelta64("NaT", "ns")]
                )
            },
        ),
        make_input("atac", ["A", "B", "C"], {"batch_id": ["b1", "b1", "b1"]}),
    ]
    _, _, coverage = cover(inputs, {"batch_id": {"rna": "batch_id", "atac": "batch_id"}})
    by_key = entries_by_key(coverage)
    merged = by_key[("rna", "batch_id", "timedelta:86400000000000ns")]
    assert (merged.raw_rows, merged.valid_identities) == (2, 2)
    missing = by_key[("rna", "batch_id", MISSING_STRATA_VALUE)]
    assert (missing.raw_rows, missing.valid_identities) == (1, 1)


def test_sub_microsecond_pd_timedelta_strata_are_exact_ns() -> None:
    # FIX-P060-09: 1500ns and 1000ns are distinct buckets (no
    # truncation); np.timedelta64(1500, "ns") shares the 1500ns
    # bucket; negative sub-microsecond values stay exact.
    inputs = [
        make_input(
            "rna",
            ["A", "B", "C", "D"],
            {
                "batch_id": object_series(
                    [
                        pd.Timedelta(1500, unit="ns"),
                        pd.Timedelta(1000, unit="ns"),
                        np.timedelta64(1500, "ns"),
                        pd.Timedelta(-1500, unit="ns"),
                    ]
                )
            },
        ),
        make_input("atac", ["A", "B", "C", "D"], {"batch_id": ["b1"] * 4}),
    ]
    _, _, coverage = cover(inputs, {"batch_id": {"rna": "batch_id", "atac": "batch_id"}})
    by_key = entries_by_key(coverage)
    merged = by_key[("rna", "batch_id", "timedelta:1500ns")]
    assert (merged.raw_rows, merged.valid_identities) == (2, 2)
    distinct = by_key[("rna", "batch_id", "timedelta:1000ns")]
    assert (distinct.raw_rows, distinct.valid_identities) == (1, 1)
    negative = by_key[("rna", "batch_id", "timedelta:-1500ns")]
    assert (negative.raw_rows, negative.valid_identities) == (1, 1)


def test_bytes_decimal_huge_int_strata_are_distinct_typed_buckets() -> None:
    inputs = [
        make_input(
            "rna",
            ["A", "B", "C", "D"],
            {
                "batch_id": object_series(
                    [b"b1", "b1", Decimal("0.1"), 10**30]
                )
            },
        ),
        make_input(
            "atac",
            ["A", "B", "C", "D"],
            {"batch_id": ["b1", "b1", "b1", "b1"]},
        ),
    ]
    _, _, coverage = cover(inputs, {"batch_id": {"rna": "batch_id", "atac": "batch_id"}})
    values = {
        entry.strata_value for entry in coverage.entries if entry.modality == "rna"
    }
    assert values == {
        "bytes:b'b1'",
        "str:b1",
        "decimal:1/10",
        f"int:{10**30}",
    }


def test_huge_timedelta_strata_beyond_int64_ns() -> None:
    # R1 P3-01: strata bucketing must not OverflowError on
    # non-ns-unit pd.Timedelta beyond the int64-ns range.
    huge = pd.Timedelta(days=200_000)
    inputs = [
        make_input(
            "rna",
            ["c1", "c2", "c3"],
            {"lag": object_series([huge, huge, -huge])},
        ),
        make_input("atac", ["c1", "c2", "c3"], {"lag": object_series([huge] * 3)}),
    ]
    _, _, coverage = cover(inputs, {"lag": {"rna": "lag", "atac": "lag"}})
    rna = [e for e in coverage.entries if e.modality == "rna"]
    assert sorted(e.raw_rows for e in rna) == [1, 2]  # huge vs -huge buckets
