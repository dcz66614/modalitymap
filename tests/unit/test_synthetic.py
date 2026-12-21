"""T002 synthetic/oracle tests: fixed example, presets, 1,000-scenario gate."""

from __future__ import annotations

import importlib.util
import sys
from collections import Counter
from pathlib import Path
from types import ModuleType

import pytest

from modalitymap.config import MAIN_SEED
from modalitymap.core.types import (
    IdentityConfig,
    IdentitySource,
    MembershipClass,
    Normalization,
    RowStatus,
)
from modalitymap.synthetic.generator import (
    FAMILY_COUNTS,
    Scenario,
    generate_scenarios,
    scenario_hash,
    serialize_scenario,
)
from modalitymap.synthetic.presets import PRESETS, fixed_example_7_2, get_preset

ORACLE_PATH = Path(__file__).resolve().parents[1] / "oracle" / "reference_pairing.py"


def _load_oracle() -> ModuleType:
    spec = importlib.util.spec_from_file_location("reference_pairing", ORACLE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["reference_pairing"] = module
    spec.loader.exec_module(module)
    return module


oracle = _load_oracle()


def run_oracle(scenario: Scenario, identity_config: IdentityConfig | None = None):
    tables = [scenario.tables[m] for m in scenario.modalities]
    index = oracle.reference_identity_index(
        tables, identity_config or scenario.identity_config
    )
    pairing = oracle.reference_pairing(index)
    metadata = oracle.reference_metadata(tables, index, scenario.shared_field_map)
    return index, pairing, metadata


def assert_truth_matches_oracle(scenario: Scenario) -> None:
    truth = scenario.truth
    index, pairing, metadata = run_oracle(scenario)
    label = f"{scenario.scenario_id} ({scenario.family})"

    assert pairing.row_accounting.unaccounted_rows == 0, label
    assert pairing.row_accounting.input_rows == truth.row_accounting["input_rows"], label
    assert pairing.row_accounting.classified_rows == truth.row_accounting["classified_rows"], label
    assert pairing.raw_counts == truth.modality_raw_counts, label
    assert pairing.modality_counts == truth.modality_valid_counts, label
    assert pairing.union_count == truth.union, label
    assert pairing.intersection_count == truth.intersection, label
    assert pairing.complete_count == truth.complete, label
    assert pairing.partial_paired_count == truth.partial_paired, label
    assert pairing.modality_only_count == truth.modality_only, label
    assert pairing.duplicate_ambiguous_keys == truth.duplicate_ambiguous_keys, label
    assert pairing.missing_identity_rows == truth.missing_identity_rows, label
    assert pairing.pairwise_overlap == truth.pairwise_overlap, label

    oracle_patterns = {
        "+".join(pattern.modalities): pattern.count
        for pattern in pairing.membership_patterns
    }
    assert oracle_patterns == truth.membership_patterns, label

    for audit in metadata.fields:
        field = audit.logical_field
        assert audit.value_conflict_count == truth.metadata_value_conflicts[field], (
            f"{label} field {field} conflicts"
        )
        assert (
            audit.missingness_difference_count
            == truth.metadata_missingness_differences[field]
        ), f"{label} field {field} missingness differences"
        oracle_families = {
            modality: tuple(family.value for family in families)
            for modality, families in audit.type_families_by_modality.items()
        }
        assert oracle_families == truth.metadata_type_families[field], (
            f"{label} field {field} type families"
        )
        assert audit.missing_counts == truth.metadata_missing_counts[field], (
            f"{label} field {field} missing counts"
        )

    # Row accounting: every raw row classified exactly once.
    assert len(index.row_records) == truth.raw_observations, label
    statuses = Counter(record.status for record in index.row_records)
    assert statuses[RowStatus.MISSING_IDENTITY] == truth.missing_identity_rows, label


# ---------------------------------------------------------------------------
# Book section 7.2 fixed example
# ---------------------------------------------------------------------------


def test_fixed_example_7_2_through_oracle() -> None:
    scenario = fixed_example_7_2()
    _, pairing, _ = run_oracle(scenario)
    assert pairing.union_count == 5
    assert pairing.intersection_count == 1
    assert pairing.complete_count == 1
    assert pairing.partial_paired_count == 3
    assert pairing.modality_only_count == 1
    assert pairing.modality_counts == {"rna": 4, "atac": 3, "protein": 3}
    assert pairing.raw_counts == {"rna": 4, "atac": 3, "protein": 3}
    assert pairing.pairwise_overlap == {
        "rna|atac": 2,
        "rna|protein": 3,
        "atac|protein": 1,
    }
    assert pairing.row_accounting.input_rows == 10
    assert pairing.row_accounting.classified_rows == 10
    assert pairing.row_accounting.unaccounted_rows == 0
    assert pairing.intersection_retention == pytest.approx(0.2)


def test_fixed_example_truth_matches_oracle() -> None:
    assert_truth_matches_oracle(fixed_example_7_2())


# ---------------------------------------------------------------------------
# Presets MM-A..MM-H
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(PRESETS))
def test_preset_truth_matches_oracle(name: str) -> None:
    assert_truth_matches_oracle(get_preset(name))


@pytest.mark.parametrize("name", sorted(PRESETS))
def test_preset_row_accounting(name: str) -> None:
    _, pairing, _ = run_oracle(get_preset(name))
    assert pairing.row_accounting.unaccounted_rows == 0
    assert pairing.row_accounting.input_rows == pairing.row_accounting.classified_rows


def test_preset_mm_a_fully_paired() -> None:
    _, pairing, _ = run_oracle(get_preset("MM-A"))
    assert pairing.union_count == 6
    assert pairing.intersection_count == 6
    assert pairing.complete_count == 6
    assert pairing.partial_paired_count == 0
    assert pairing.modality_only_count == 0
    assert pairing.overlap_graph_connected is True


def test_preset_mm_b_mosaic_patterns() -> None:
    _, pairing, _ = run_oracle(get_preset("MM-B"))
    assert pairing.union_count == 8
    assert pairing.complete_count == 2
    assert pairing.partial_paired_count == 3
    assert pairing.modality_only_count == 3
    classifications = {p.classification for p in pairing.membership_patterns}
    assert classifications == {
        MembershipClass.COMPLETE,
        MembershipClass.PARTIAL_PAIRED,
        MembershipClass.MODALITY_ONLY,
    }


def test_preset_mm_c_barcode_reuse_needs_sample_scope() -> None:
    scenario = get_preset("MM-C")
    _, pairing, _ = run_oracle(scenario)
    assert pairing.union_count == 4
    assert pairing.intersection_count == 1
    assert pairing.complete_count == 1
    assert pairing.partial_paired_count == 2
    assert pairing.modality_only_count == 1
    assert pairing.duplicate_ambiguous_keys == 0

    bare_config = IdentityConfig(
        source=IdentitySource.OBS_NAMES,
        fields_by_modality={m: ["obs_names"] for m in scenario.modalities},
        normalization=Normalization.EXACT,
        expectation=scenario.identity_config.expectation,
    )
    _, bare_pairing, _ = run_oracle(scenario, bare_config)
    # Without sample scope, reused barcodes collide inside modalities.
    assert bare_pairing.duplicate_ambiguous_keys >= 1
    assert bare_pairing.union_count != pairing.union_count


def test_preset_mm_d_duplicates_excluded_from_pairing() -> None:
    scenario = get_preset("MM-D")
    index, pairing, _ = run_oracle(scenario)
    assert pairing.duplicate_ambiguous_keys == 2
    assert pairing.union_count == 4
    assert pairing.intersection_count == 1
    assert pairing.complete_count == 1
    assert pairing.partial_paired_count == 3
    assert pairing.modality_counts == {"rna": 3, "atac": 3, "protein": 3}
    # The duplicated keys are absent from the valid sets of the
    # modalities that duplicated them.
    c002 = (("str", "C002"),)
    c003 = (("str", "C003"),)
    assert c002 not in index.valid_keys["rna"]
    assert c002 in index.valid_keys["atac"]
    assert c003 not in index.valid_keys["atac"]
    assert c003 in index.valid_keys["rna"]
    duplicate_rows = [
        r for r in index.row_records if r.status is RowStatus.DUPLICATE_AMBIGUOUS
    ]
    assert len(duplicate_rows) == 4


def test_preset_mm_e_missing_rows_counted() -> None:
    scenario = get_preset("MM-E")
    index, pairing, _ = run_oracle(scenario)
    assert pairing.missing_identity_rows == 5
    assert pairing.union_count == 2
    assert pairing.intersection_count == 1
    assert pairing.row_accounting.input_rows == 10
    assert sum(len(rows) for rows in index.missing_rows.values()) == 5


def test_preset_mm_f_metadata_conflicts() -> None:
    _, _, metadata = run_oracle(get_preset("MM-F"))
    batch = metadata.by_field("batch_id")
    assert batch is not None
    assert batch.value_conflict_count == 4
    assert batch.missingness_difference_count == 0
    assert batch.type_families_by_modality["rna"][0].value == "integer"
    assert batch.type_families_by_modality["atac"][0].value == "string"
    assert batch.type_families_by_modality["protein"][0].value == "numeric"
    assert len(batch.conflict_examples) == 4

    donor = metadata.by_field("donor_id")
    assert donor is not None
    assert donor.value_conflict_count == 1
    assert donor.missingness_difference_count == 1

    sample = metadata.by_field("sample_id")
    assert sample is not None
    assert sample.value_conflict_count == 0
    assert sample.missingness_difference_count == 0


def test_preset_mm_g_batch_labels_are_strata_not_identity() -> None:
    scenario = get_preset("MM-G")
    for fields in scenario.identity_config.fields_by_modality.values():
        assert "batch_id" not in fields
    assert "batch_id" not in scenario.shared_field_map
    batch_values = {
        modality: set(scenario.tables[modality].obs["batch_id"].tolist())
        for modality in scenario.modalities
    }
    assert batch_values["rna"].isdisjoint(batch_values["atac"])
    assert batch_values["rna"].isdisjoint(batch_values["protein"])
    _, pairing, _ = run_oracle(scenario)
    assert pairing.complete_count == 3
    assert pairing.modality_only_count == 1
    assert pairing.duplicate_ambiguous_keys == 0


def test_preset_mm_h_trim_collision_only_under_trim() -> None:
    scenario = get_preset("MM-H")
    _, trim_pairing, _ = run_oracle(scenario)
    assert trim_pairing.duplicate_ambiguous_keys == 1
    assert trim_pairing.union_count == 2
    assert trim_pairing.intersection_count == 1
    assert trim_pairing.complete_count == 1
    assert trim_pairing.partial_paired_count == 1

    exact_config = IdentityConfig(
        source=scenario.identity_config.source,
        fields_by_modality=scenario.identity_config.fields_by_modality,
        normalization=Normalization.EXACT,
        expectation=scenario.identity_config.expectation,
    )
    _, exact_pairing, _ = run_oracle(scenario, exact_config)
    assert exact_pairing.duplicate_ambiguous_keys == 0
    assert exact_pairing.union_count == 3
    assert exact_pairing.intersection_count == 2
    assert exact_pairing.complete_count == 2
    assert exact_pairing.modality_only_count == 1


def test_presets_are_deterministic() -> None:
    for name in PRESETS:
        assert scenario_hash(get_preset(name)) == scenario_hash(get_preset(name))


def test_raw_table_converts_to_modality_input() -> None:
    scenario = get_preset("MM-A")
    modality_input = scenario.tables["rna"].to_modality_input()
    assert modality_input.name == "rna"
    assert modality_input.n_obs == 6
    assert len(modality_input.obs_names) == 6


# ---------------------------------------------------------------------------
# 1,000-scenario gate (plan section 8.1)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def scenarios_1000() -> list[Scenario]:
    return generate_scenarios(1000, MAIN_SEED)


def test_scenario_family_counts_match_plan(scenarios_1000: list[Scenario]) -> None:
    counts = Counter(scenario.family for scenario in scenarios_1000)
    assert dict(counts) == FAMILY_COUNTS
    assert len(scenarios_1000) == 1000


def test_scenario_generation_is_deterministic(scenarios_1000: list[Scenario]) -> None:
    again = generate_scenarios(1000, MAIN_SEED)
    first_hashes = [scenario_hash(s) for s in scenarios_1000]
    second_hashes = [scenario_hash(s) for s in again]
    assert first_hashes == second_hashes
    assert [serialize_scenario(s) for s in scenarios_1000[:5]] == [
        serialize_scenario(s) for s in again[:5]
    ]


def test_oracle_row_accounting_holds_for_all_scenarios(
    scenarios_1000: list[Scenario],
) -> None:
    for scenario in scenarios_1000:
        _, pairing, _ = run_oracle(scenario)
        assert pairing.row_accounting.unaccounted_rows == 0, scenario.scenario_id
        assert (
            pairing.row_accounting.input_rows == pairing.row_accounting.classified_rows
        ), scenario.scenario_id


def test_generator_truth_equals_oracle_for_all_1000_scenarios(
    scenarios_1000: list[Scenario],
) -> None:
    for scenario in scenarios_1000:
        assert_truth_matches_oracle(scenario)


def test_scenario_ids_and_seeds_are_stable(scenarios_1000: list[Scenario]) -> None:
    assert scenarios_1000[0].scenario_id == "MM-S0001"
    assert scenarios_1000[-1].scenario_id == "MM-S1000"
    assert all(s.seed == MAIN_SEED for s in scenarios_1000)
    assert len({s.scenario_id for s in scenarios_1000}) == 1000


def test_dtype_drift_identity_mismatch_is_reported_as_diagnostic(
    scenarios_1000: list[Scenario],
) -> None:
    mismatch_scenarios = [
        s
        for s in scenarios_1000
        if s.family == "dtype_drift"
        and s.identity_config.source is IdentitySource.OBS_COLUMNS
    ]
    assert mismatch_scenarios
    for scenario in mismatch_scenarios:
        index, pairing, _ = run_oracle(scenario)
        assert index.type_family_mismatches, scenario.scenario_id
        # int 1 / "1" / 1.0 never pair: only the planted string
        # identities are complete.
        assert pairing.complete_count == scenario.truth.complete
