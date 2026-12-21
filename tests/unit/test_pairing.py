"""T005 unit tests: pairing engine golden cases and fail-closed checks."""

from __future__ import annotations

import dataclasses
import importlib.util
import statistics
import sys
import time
from pathlib import Path
from types import ModuleType

import pandas as pd  # type: ignore[import-untyped]
import pytest

from modalitymap.core.identity import build_identity_keys
from modalitymap.core.pairing import (
    analyze_pairing,
    complete_coverage,
    is_orphan_expected,
    orphan_expected_count,
)
from modalitymap.core.types import (
    Expectation,
    IdentityConfig,
    IdentityIndex,
    IdentitySource,
    MembershipClass,
    ModalityInput,
    ModalityMapError,
    Normalization,
    PairingResult,
)
from modalitymap.synthetic.presets import fixed_example_7_2, preset_mm_a, preset_mm_b

ORACLE_PATH = Path(__file__).resolve().parents[1] / "oracle" / "reference_pairing.py"


def _load_oracle() -> ModuleType:
    spec = importlib.util.spec_from_file_location("reference_pairing", ORACLE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["reference_pairing"] = module
    spec.loader.exec_module(module)
    return module


oracle = _load_oracle()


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
    fields: list[str],
    *,
    expectation: Expectation = Expectation.MOSAIC,
) -> IdentityConfig:
    return IdentityConfig(
        source=IdentitySource.OBS_NAMES,
        fields_by_modality={m: list(fields) for m in modalities},
        normalization=Normalization.EXACT,
        expectation=expectation,
    )


def pair_inputs(
    inputs: list[ModalityInput], config: IdentityConfig
) -> PairingResult:
    return analyze_pairing(build_identity_keys(inputs, config))


def assert_matches_oracle(index: IdentityIndex, result: PairingResult) -> None:
    expected = oracle.reference_pairing(index)
    assert result == expected


# ---------------------------------------------------------------------------
# Book section 7.2 fixed example (golden)
# ---------------------------------------------------------------------------


def test_section_7_2_golden() -> None:
    scenario = fixed_example_7_2()
    inputs = [
        scenario.tables[modality].to_modality_input()
        for modality in scenario.modalities
    ]
    index = build_identity_keys(inputs, scenario.identity_config)
    result = analyze_pairing(index)

    assert result.union_count == 5
    assert result.intersection_count == 1
    assert result.complete_count == 1
    assert result.partial_paired_count == 3
    assert result.modality_only_count == 1
    assert result.modality_counts == {"rna": 4, "atac": 3, "protein": 3}
    assert result.pairwise_overlap == {
        "rna|atac": 2,
        "rna|protein": 3,
        "atac|protein": 1,
    }
    assert result.row_accounting.input_rows == 10
    assert result.row_accounting.classified_rows == 10
    assert result.row_accounting.unaccounted_rows == 0
    assert result.intersection_retention == pytest.approx(0.2)
    assert result.overlap_graph_connected is True
    assert result.disconnected_pairs == ()
    # Directional coverages: |Sa & Sb| / |Sa|.
    assert result.pairwise_coverage["rna->atac"] == pytest.approx(2 / 4)
    assert result.pairwise_coverage["atac->rna"] == pytest.approx(2 / 3)
    assert result.pairwise_coverage["rna->protein"] == pytest.approx(3 / 4)
    assert result.pairwise_coverage["protein->rna"] == pytest.approx(1.0)
    assert result.pairwise_coverage["atac->protein"] == pytest.approx(1 / 3)
    assert result.pairwise_coverage["protein->atac"] == pytest.approx(1 / 3)
    # Per-modality complete coverage |I| / |S_i|.
    assert complete_coverage(result) == {
        "rna": pytest.approx(1 / 4),
        "atac": pytest.approx(1 / 3),
        "protein": pytest.approx(1 / 3),
    }
    patterns = {p.modalities: p for p in result.membership_patterns}
    assert patterns[("rna", "atac", "protein")].count == 1
    assert patterns[("rna", "atac", "protein")].classification is MembershipClass.COMPLETE
    assert patterns[("rna", "atac")].count == 1
    assert patterns[("rna", "protein")].count == 2
    assert patterns[("atac",)].count == 1
    assert patterns[("atac",)].classification is MembershipClass.MODALITY_ONLY
    assert_matches_oracle(index, result)


def test_section_7_2_from_raw_tables() -> None:
    inputs = [
        make_input("rna", ["A", "B", "C", "A"], {"sample_id": ["s1", "s1", "s1", "s2"]}),
        make_input("atac", ["A", "B", "B"], {"sample_id": ["s1", "s1", "s2"]}),
        make_input("protein", ["A", "C", "A"], {"sample_id": ["s1", "s1", "s2"]}),
    ]
    config = make_config(["rna", "atac", "protein"], ["sample_id", "obs_names"])
    result = pair_inputs(inputs, config)
    assert (result.union_count, result.intersection_count) == (5, 1)
    assert (result.complete_count, result.partial_paired_count) == (1, 3)
    assert result.modality_only_count == 1
    assert result.pairwise_overlap["rna|atac"] == 2
    assert result.pairwise_overlap["rna|protein"] == 3
    assert result.pairwise_overlap["atac|protein"] == 1


# ---------------------------------------------------------------------------
# MM-A fully paired / MM-B mosaic
# ---------------------------------------------------------------------------


def test_mm_a_fully_paired() -> None:
    scenario = preset_mm_a()
    inputs = [
        scenario.tables[modality].to_modality_input()
        for modality in scenario.modalities
    ]
    index = build_identity_keys(inputs, scenario.identity_config)
    result = analyze_pairing(index)
    assert result.union_count == 6
    assert result.intersection_count == 6
    assert result.intersection_retention == 1.0
    assert result.complete_count == 6
    assert result.partial_paired_count == 0
    assert result.modality_only_count == 0
    assert result.overlap_graph_connected is True
    assert result.disconnected_pairs == ()
    assert all(v == 6 for v in result.pairwise_overlap.values())
    assert all(v == 1.0 for v in result.pairwise_coverage.values())
    assert len(result.membership_patterns) == 1
    assert_matches_oracle(index, result)


def test_mm_b_mosaic_patterns() -> None:
    scenario = preset_mm_b()
    inputs = [
        scenario.tables[modality].to_modality_input()
        for modality in scenario.modalities
    ]
    index = build_identity_keys(inputs, scenario.identity_config)
    result = analyze_pairing(index)
    assert result.union_count == 8
    assert result.complete_count == 2
    assert result.partial_paired_count == 3
    assert result.modality_only_count == 3
    assert result.intersection_count == 2
    assert result.intersection_retention == pytest.approx(0.25)
    patterns = {p.modalities: p.count for p in result.membership_patterns}
    assert patterns == {
        ("rna", "atac", "protein"): 2,
        ("rna", "atac"): 1,
        ("rna", "protein"): 1,
        ("atac", "protein"): 1,
        ("rna",): 1,
        ("atac",): 1,
        ("protein",): 1,
    }
    # Deterministic order: size desc, then modality-order tuple.
    assert [p.modalities for p in result.membership_patterns] == [
        ("rna", "atac", "protein"),
        ("rna", "atac"),
        ("rna", "protein"),
        ("atac", "protein"),
        ("rna",),
        ("atac",),
        ("protein",),
    ]
    assert_matches_oracle(index, result)


# ---------------------------------------------------------------------------
# Zero denominators, empty-but-consistent input, disconnected graph
# ---------------------------------------------------------------------------


def test_zero_denominator_coverage_is_null_not_zero() -> None:
    # protein: every row missing -> zero valid identities.
    inputs = [
        make_input("rna", ["A", "B"]),
        make_input("atac", ["A", "C"]),
        make_input("protein", ["", ""]),
    ]
    config = make_config(["rna", "atac", "protein"], ["obs_names"])
    result = pair_inputs(inputs, config)
    assert result.modality_counts == {"rna": 2, "atac": 2, "protein": 0}
    assert result.pairwise_coverage["protein->rna"] is None
    assert result.pairwise_coverage["protein->atac"] is None
    # Non-zero denominators keep real values (including a real 0.0).
    assert result.pairwise_coverage["rna->protein"] == 0.0
    assert result.pairwise_coverage["rna->atac"] == pytest.approx(0.5)
    assert complete_coverage(result)["protein"] is None
    assert complete_coverage(result)["rna"] == 0.0  # |I| = 0, real zero
    assert result.missing_identity_rows == 2
    assert result.row_accounting.unaccounted_rows == 0


def test_all_missing_yields_zero_counts_and_null_retention() -> None:
    inputs = [make_input("rna", ["", ""]), make_input("atac", [""])]
    result = pair_inputs(inputs, make_config(["rna", "atac"], ["obs_names"]))
    assert result.union_count == 0
    assert result.intersection_count == 0
    assert result.intersection_retention is None
    assert result.membership_patterns == ()
    assert result.pairwise_overlap == {"rna|atac": 0}
    assert result.pairwise_coverage == {"rna->atac": None, "atac->rna": None}
    assert result.overlap_graph_connected is False
    assert result.disconnected_pairs == (("rna", "atac"),)
    assert result.row_accounting.input_rows == 3
    assert result.row_accounting.classified_rows == 3
    assert result.row_accounting.unaccounted_rows == 0


def test_disconnected_graph_lists_zero_shared_pairs() -> None:
    # rna-atac share A; protein shares nothing with either.
    inputs = [
        make_input("rna", ["A", "B"]),
        make_input("atac", ["A", "C"]),
        make_input("protein", ["X", "Y"]),
    ]
    result = pair_inputs(
        inputs, make_config(["rna", "atac", "protein"], ["obs_names"])
    )
    assert result.pairwise_overlap == {
        "rna|atac": 1,
        "rna|protein": 0,
        "atac|protein": 0,
    }
    assert result.overlap_graph_connected is False
    assert result.disconnected_pairs == (
        ("rna", "protein"),
        ("atac", "protein"),
    )


def test_two_modality_disconnected() -> None:
    inputs = [make_input("rna", ["A"]), make_input("atac", ["B"])]
    result = pair_inputs(inputs, make_config(["rna", "atac"], ["obs_names"]))
    assert result.overlap_graph_connected is False
    assert result.disconnected_pairs == (("rna", "atac"),)
    assert result.modality_only_count == 2
    assert result.intersection_retention == 0.0


def test_chain_graph_is_connected_without_complete_identity() -> None:
    # rna-atac share A, atac-protein share B, rna-protein share none:
    # graph connected via atac even though intersection is empty.
    inputs = [
        make_input("rna", ["A"]),
        make_input("atac", ["A", "B"]),
        make_input("protein", ["B"]),
    ]
    result = pair_inputs(
        inputs, make_config(["rna", "atac", "protein"], ["obs_names"])
    )
    assert result.intersection_count == 0
    assert result.overlap_graph_connected is True
    assert result.disconnected_pairs == (("rna", "protein"),)


# ---------------------------------------------------------------------------
# Expectation: orphan interpretation only, counts never change
# ---------------------------------------------------------------------------


def test_fully_paired_orphan_flags_vs_mosaic_none() -> None:
    scenario = preset_mm_b()
    inputs = [
        scenario.tables[modality].to_modality_input()
        for modality in scenario.modalities
    ]
    mosaic_index = build_identity_keys(inputs, scenario.identity_config)
    fully_config = dataclasses.replace(
        scenario.identity_config, expectation=Expectation.FULLY_PAIRED
    )
    fully_index = build_identity_keys(inputs, fully_config)

    mosaic_result = analyze_pairing(mosaic_index)
    fully_result = analyze_pairing(fully_index)
    # Identical input, identical counts: expectation never changes them.
    assert mosaic_result == fully_result

    assert orphan_expected_count(fully_result, Expectation.FULLY_PAIRED) == 6
    assert orphan_expected_count(mosaic_result, Expectation.MOSAIC) == 0
    for pattern in fully_result.membership_patterns:
        expected_flag = pattern.classification is not MembershipClass.COMPLETE
        assert is_orphan_expected(pattern, Expectation.FULLY_PAIRED) is expected_flag
        assert is_orphan_expected(pattern, Expectation.MOSAIC) is False


# ---------------------------------------------------------------------------
# Duplicate-ambiguous identities contribute nowhere
# ---------------------------------------------------------------------------


def test_duplicate_ambiguous_contributes_to_no_pattern_or_pairwise() -> None:
    # A duplicated in rna -> excluded from rna's valid set; A still
    # pairs atac+protein. B complete.
    inputs = [
        make_input("rna", ["A", "A", "B"]),
        make_input("atac", ["A", "B"]),
        make_input("protein", ["A", "B"]),
    ]
    result = pair_inputs(
        inputs, make_config(["rna", "atac", "protein"], ["obs_names"])
    )
    assert result.duplicate_ambiguous_keys == 1
    assert result.modality_counts == {"rna": 1, "atac": 2, "protein": 2}
    assert result.union_count == 2
    assert result.complete_count == 1  # only B
    assert result.partial_paired_count == 1  # A as atac+protein
    assert result.pairwise_overlap == {
        "rna|atac": 1,  # B only; A must not count via rna
        "rna|protein": 1,
        "atac|protein": 2,
    }
    patterns = {p.modalities: p.count for p in result.membership_patterns}
    assert patterns == {("rna", "atac", "protein"): 1, ("atac", "protein"): 1}
    assert result.row_accounting.input_rows == 7
    assert result.row_accounting.classified_rows == 7
    assert result.row_accounting.unaccounted_rows == 0


def test_duplicate_in_every_modality_vanishes_from_union() -> None:
    inputs = [
        make_input("rna", ["A", "A", "B"]),
        make_input("atac", ["A", "A", "B"]),
    ]
    result = pair_inputs(inputs, make_config(["rna", "atac"], ["obs_names"]))
    assert result.union_count == 1  # B only; A is ambiguous everywhere
    assert result.duplicate_ambiguous_keys == 2
    assert result.pairwise_overlap == {"rna|atac": 1}


# ---------------------------------------------------------------------------
# Fail closed on inconsistent IdentityIndex
# ---------------------------------------------------------------------------


def _base_index() -> IdentityIndex:
    inputs = [
        make_input("rna", ["A", "A", "B", ""]),
        make_input("atac", ["A", "B", "C"]),
    ]
    return build_identity_keys(inputs, make_config(["rna", "atac"], ["obs_names"]))


def test_inconsistent_valid_row_key_absent_from_valid_set_raises() -> None:
    index = _base_index()
    corrupted_valid = dict(index.valid_keys)
    corrupted_valid["rna"] = frozenset()  # B's VALID row now dangles
    corrupted = dataclasses.replace(index, valid_keys=corrupted_valid)
    with pytest.raises(ModalityMapError) as excinfo:
        analyze_pairing(corrupted)
    assert excinfo.value.code == "MM_PAIRING_INCONSISTENT_IDENTITY_INDEX"


def test_inconsistent_duplicate_key_in_valid_set_raises() -> None:
    index = _base_index()
    dup_key = next(iter(index.duplicate_groups["rna"]))
    corrupted_valid = dict(index.valid_keys)
    corrupted_valid["rna"] = index.valid_keys["rna"] | {dup_key}
    corrupted = dataclasses.replace(index, valid_keys=corrupted_valid)
    with pytest.raises(ModalityMapError):
        analyze_pairing(corrupted)


def test_inconsistent_dropped_row_record_raises() -> None:
    index = _base_index()
    corrupted = dataclasses.replace(index, row_records=index.row_records[:-1])
    with pytest.raises(ModalityMapError):
        analyze_pairing(corrupted)


def test_inconsistent_raw_count_raises() -> None:
    index = _base_index()
    corrupted = dataclasses.replace(
        index, raw_counts={**index.raw_counts, "rna": index.raw_counts["rna"] + 1}
    )
    with pytest.raises(ModalityMapError):
        analyze_pairing(corrupted)


def test_inconsistent_missing_rows_raises() -> None:
    index = _base_index()
    corrupted = dataclasses.replace(
        index, missing_rows={**index.missing_rows, "rna": ()}
    )
    with pytest.raises(ModalityMapError):
        analyze_pairing(corrupted)


def test_inconsistent_duplicate_group_rows_raises() -> None:
    index = _base_index()
    dup_key = next(iter(index.duplicate_groups["rna"]))
    corrupted_groups = {m: dict(g) for m, g in index.duplicate_groups.items()}
    corrupted_groups["rna"][dup_key] = (0,)  # group of one is impossible
    corrupted = dataclasses.replace(index, duplicate_groups=corrupted_groups)
    with pytest.raises(ModalityMapError):
        analyze_pairing(corrupted)


def test_inconsistent_status_reason_pairing_raises() -> None:
    from modalitymap.core.types import ReasonCode

    index = _base_index()
    bad_record = dataclasses.replace(index.row_records[0], reason=ReasonCode.OK)
    corrupted = dataclasses.replace(
        index, row_records=(bad_record, *index.row_records[1:])
    )
    with pytest.raises(ModalityMapError):
        analyze_pairing(corrupted)


def test_consistent_base_index_passes() -> None:
    index = _base_index()
    result = analyze_pairing(index)
    assert result.row_accounting.unaccounted_rows == 0
    assert_matches_oracle(index, result)


# ---------------------------------------------------------------------------
# Timing smoke (formal Q04 benchmark with coverage is T010)
# ---------------------------------------------------------------------------


def test_timing_smoke_10k_union_3_modalities() -> None:
    """10,000 union identities x 3 modalities; P95 of 20 reps <= 3.0s."""
    n_union = 10_000
    modalities = ["rna", "atac", "protein"]
    # Deterministic pattern mix: 60% complete, then rotating partial /
    # modality-only patterns, so union == n_union with ~26k raw rows.
    patterns: list[tuple[str, ...]] = []
    partials = [("rna", "atac"), ("rna", "protein"), ("atac", "protein")]
    singles = [("rna",), ("atac",), ("protein",)]
    for i in range(n_union):
        bucket = i % 10
        if bucket < 6:
            patterns.append(tuple(modalities))
        elif bucket < 8:
            patterns.append(partials[i % 3])
        else:
            patterns.append(singles[i % 3])
    obs_names: dict[str, list[object]] = {m: [] for m in modalities}
    for i, pattern in enumerate(patterns):
        for modality in pattern:
            obs_names[modality].append(f"C{i:05d}")
    inputs = [make_input(m, obs_names[m]) for m in modalities]
    config = make_config(modalities, ["obs_names"])

    durations: list[float] = []
    result: PairingResult | None = None
    for _ in range(20):
        start = time.perf_counter()
        index = build_identity_keys(inputs, config)
        result = analyze_pairing(index)
        durations.append(time.perf_counter() - start)

    assert result is not None
    assert result.union_count == n_union
    assert result.row_accounting.unaccounted_rows == 0
    durations.sort()
    median = statistics.median(durations)
    p95 = durations[min(len(durations) - 1, int(0.95 * len(durations)))]
    print(
        f"\n10k union x 3 modalities, 20 reps: median={median:.3f}s "
        f"p95={p95:.3f}s max={durations[-1]:.3f}s"
    )
    assert p95 <= 3.0
