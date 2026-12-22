"""T006 unit tests: metadata auditor (book section 5.8, Q09)."""

from __future__ import annotations

import dataclasses
import importlib.util
import sys
from datetime import date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd  # type: ignore[import-untyped]
import pytest

from modalitymap.core.identity import build_identity_keys
from modalitymap.core.metadata import audit_metadata, has_family_drift
from modalitymap.core.types import (
    ConfigError,
    Expectation,
    FieldAudit,
    IdentityConfig,
    IdentitySource,
    InputError,
    MetadataAudit,
    ModalityInput,
    ModalityMapError,
    Normalization,
    TypeFamily,
)
from modalitymap.synthetic.generator import Scenario, generate_scenarios
from modalitymap.synthetic.presets import preset_mm_f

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
    fields: list[str] | None = None,
) -> IdentityConfig:
    return IdentityConfig(
        source=IdentitySource.OBS_NAMES,
        fields_by_modality={m: list(fields or ["obs_names"]) for m in modalities},
        normalization=Normalization.EXACT,
        expectation=Expectation.MOSAIC,
    )


def audit(
    inputs: list[ModalityInput],
    shared_field_map: dict[str, dict[str, str]],
    fields: list[str] | None = None,
) -> MetadataAudit:
    index = build_identity_keys(inputs, make_config([i.name for i in inputs], fields))
    return audit_metadata(inputs, index, shared_field_map)


def audit_both(
    inputs: list[ModalityInput],
    shared_field_map: dict[str, dict[str, str]],
    fields: list[str] | None = None,
) -> MetadataAudit:
    """Production audit, asserted field-for-field equal to the oracle."""
    index = build_identity_keys(inputs, make_config([i.name for i in inputs], fields))
    produced = audit_metadata(inputs, index, shared_field_map)
    assert produced == oracle.reference_metadata(inputs, index, shared_field_map)
    return produced


def field_of(result: MetadataAudit, logical_field: str) -> FieldAudit:
    found = result.by_field(logical_field)
    assert found is not None
    return found


def object_series(values: list[object]) -> pd.Series:
    """Object-dtype series preserving the exact scalars given."""
    return pd.Series(values, dtype=object)


# ---------------------------------------------------------------------------
# Section 5.8 value-comparison matrix
# ---------------------------------------------------------------------------


def test_numeric_int_and_float_agree_but_families_drift() -> None:
    inputs = [
        make_input("rna", ["c1", "c2"], {"f": [1, 2]}),
        make_input("atac", ["c1", "c2"], {"f": [1.0, 2.5]}),
    ]
    result = field_of(audit(inputs, {"f": {"rna": "f", "atac": "f"}}), "f")
    assert result.value_conflict_count == 1  # only c2: 2 vs 2.5
    assert result.missingness_difference_count == 0
    assert result.type_families_by_modality == {
        "rna": (TypeFamily.INTEGER,),
        "atac": (TypeFamily.NUMERIC,),
    }
    # 1 == 1.0 agrees, yet integer vs numeric families are drift.
    assert has_family_drift(result) is True
    assert result.conflict_examples[0].identity_key == (("str", "c2"),)


def test_string_one_is_not_numeric_one() -> None:
    inputs = [
        make_input("rna", ["c1"], {"f": ["1"]}),
        make_input("atac", ["c1"], {"f": [1]}),
    ]
    result = field_of(audit(inputs, {"f": {"rna": "f", "atac": "f"}}), "f")
    assert result.value_conflict_count == 1
    assert result.type_families_by_modality["rna"] == (TypeFamily.STRING,)
    assert result.type_families_by_modality["atac"] == (TypeFamily.INTEGER,)


def test_bool_is_not_int() -> None:
    inputs = [
        make_input("rna", ["c1", "c2"], {"f": [True, False]}),
        make_input("atac", ["c1", "c2"], {"f": [1, 0]}),
    ]
    result = field_of(audit(inputs, {"f": {"rna": "f", "atac": "f"}}), "f")
    assert result.value_conflict_count == 2  # True vs 1 and False vs 0
    assert result.type_families_by_modality["rna"] == (TypeFamily.BOOLEAN,)


def test_null_matrix_agreement_and_missingness() -> None:
    inputs = [
        make_input(
            "rna",
            ["c1", "c2", "c3", "c4"],
            {"f": object_series([None, None, "x", "x"])},
        ),
        make_input(
            "atac",
            ["c1", "c2", "c3", "c4"],
            {"f": object_series([None, "y", None, "x"])},
        ),
    ]
    result = field_of(audit(inputs, {"f": {"rna": "f", "atac": "f"}}), "f")
    # c1 null/null agrees; c2 and c3 are missingness differences; c4 agrees.
    assert result.value_conflict_count == 0
    assert result.missingness_difference_count == 2
    assert result.missing_counts == {"rna": 2, "atac": 2}
    assert result.missing_fractions == {"rna": 0.5, "atac": 0.5}


def test_conflict_and_missingness_can_coincide() -> None:
    inputs = [
        make_input("rna", ["c1"], {"f": [1]}),
        make_input("atac", ["c1"], {"f": [2]}),
        make_input("protein", ["c1"], {"f": object_series([None])}),
    ]
    result = field_of(
        audit(inputs, {"f": {"rna": "f", "atac": "f", "protein": "f"}}), "f"
    )
    assert result.value_conflict_count == 1  # 1 vs 2
    assert result.missingness_difference_count == 1  # protein null
    assert result.type_families_by_modality["protein"] == (TypeFamily.NULL,)


def test_empty_string_is_a_value_not_a_null() -> None:
    inputs = [
        make_input("rna", ["c1", "c2"], {"f": object_series(["", "a"])}),
        make_input("atac", ["c1", "c2"], {"f": object_series(["", None])}),
    ]
    result = field_of(audit(inputs, {"f": {"rna": "f", "atac": "f"}}), "f")
    assert result.value_conflict_count == 0  # "" vs "" agrees
    assert result.missingness_difference_count == 1  # "a" vs null
    assert result.missing_counts == {"rna": 0, "atac": 1}
    assert result.type_families_by_modality["rna"] == (TypeFamily.STRING,)


def test_categorical_agrees_by_scalar_but_drifts_by_family() -> None:
    inputs = [
        make_input("rna", ["c1", "c2"], {"f": pd.Categorical(["a", "b"])}),
        make_input("atac", ["c1", "c2"], {"f": ["a", "c"]}),
    ]
    result = field_of(audit(inputs, {"f": {"rna": "f", "atac": "f"}}), "f")
    assert result.value_conflict_count == 1  # only c2: "b" vs "c"
    assert result.type_families_by_modality == {
        "rna": (TypeFamily.CATEGORICAL,),
        "atac": (TypeFamily.STRING,),
    }
    assert result.dtypes_by_modality["rna"] == "category"
    assert has_family_drift(result) is True


def test_categorical_bool_category_differs_from_int() -> None:
    inputs = [
        make_input("rna", ["c1", "c2"], {"f": pd.Categorical([True, False])}),
        make_input("atac", ["c1", "c2"], {"f": [1, 0]}),
    ]
    result = field_of(audit(inputs, {"f": {"rna": "f", "atac": "f"}}), "f")
    assert result.value_conflict_count == 2
    assert result.type_families_by_modality["rna"] == (TypeFamily.CATEGORICAL,)


def test_categorical_int_agrees_with_float() -> None:
    inputs = [
        make_input("rna", ["c1", "c2"], {"f": pd.Categorical([1, 2])}),
        make_input("atac", ["c1", "c2"], {"f": [1.0, 2.0]}),
    ]
    result = field_of(audit(inputs, {"f": {"rna": "f", "atac": "f"}}), "f")
    assert result.value_conflict_count == 0


def test_datetime_compares_by_instant() -> None:
    # Production compares datetimes by instant (canonical epoch token):
    # Timestamp / datetime / date / np.datetime64 spellings of one
    # instant agree, even where plain == would disagree (datetime vs
    # np.datetime64, date vs datetime).
    inputs = [
        make_input(
            "rna",
            ["d1", "d2", "d3", "d4", "d5"],
            {
                "f": object_series(
                    [
                        pd.Timestamp("2024-01-01"),
                        datetime(2024, 1, 2, 3, 4, 5),
                        date(2024, 1, 3),
                        pd.Timestamp("2024-01-04"),
                        np.datetime64("2024-01-05"),
                    ]
                )
            },
        ),
        make_input(
            "atac",
            ["d1", "d2", "d3", "d4", "d5"],
            {
                "f": object_series(
                    [
                        np.datetime64("2024-01-01"),
                        np.datetime64("2024-01-02T03:04:05"),
                        datetime(2024, 1, 3),
                        np.datetime64("2024-01-04T00:00:00"),
                        pd.Timestamp("2024-01-06"),
                    ]
                )
            },
        ),
    ]
    result = field_of(audit(inputs, {"f": {"rna": "f", "atac": "f"}}), "f")
    assert result.value_conflict_count == 1  # only d5
    assert result.conflict_examples[0].identity_key == (("str", "d5"),)
    assert result.type_families_by_modality == {
        "rna": (TypeFamily.DATETIME,),
        "atac": (TypeFamily.DATETIME,),
    }
    assert has_family_drift(result) is False


def test_datetime64_column_vs_object_datetimes() -> None:
    inputs = [
        make_input(
            "rna",
            ["d1", "d2"],
            {"f": pd.to_datetime(["2024-01-01", "2024-01-02"])},
        ),
        make_input(
            "atac",
            ["d1", "d2"],
            {"f": object_series([datetime(2024, 1, 1), np.datetime64("2024-01-03")])},
        ),
    ]
    result = field_of(audit(inputs, {"f": {"rna": "f", "atac": "f"}}), "f")
    assert result.value_conflict_count == 1  # d2: Jan 2 vs Jan 3
    assert result.missing_counts == {"rna": 0, "atac": 0}


def test_oracle_datetime_cross_type_instant_matrix() -> None:
    # FIX-02: the oracle compares datetime-family values by instant,
    # like production. Plain == disagrees on datetime vs np.datetime64
    # and on date vs datetime, so x2 and x5 conflicted pre-fix.
    inputs = [
        make_input(
            "rna",
            ["x1", "x2", "x3", "x4", "x5"],
            {
                "f": object_series(
                    [
                        pd.Timestamp("2024-03-01 12:00:00"),
                        date(2024, 3, 2),
                        pd.Timestamp("2024-03-03 01:02:03.123456"),
                        pd.Timestamp("2024-03-04"),
                        datetime(2024, 3, 5, 6, 0, 0),
                    ]
                )
            },
        ),
        make_input(
            "atac",
            ["x1", "x2", "x3", "x4", "x5"],
            {
                "f": object_series(
                    [
                        np.datetime64("2024-03-01T12:00:00", "us"),
                        datetime(2024, 3, 2, 0, 0, 0),
                        np.datetime64("2024-03-03T01:02:03.123456", "us"),
                        np.datetime64("2024-03-04T00:00:01", "s"),
                        np.datetime64("2024-03-05T06:00:00.000", "ms"),
                    ]
                )
            },
        ),
        make_input(
            "protein",
            ["x1", "x2", "x3", "x4", "x5"],
            {
                "f": object_series(
                    [
                        datetime(2024, 3, 1, 12, 0, 0),
                        np.datetime64("2024-03-02", "D"),
                        np.datetime64("2024-03-03T01:02:03.123456000", "ns"),
                        date(2024, 3, 4),
                        pd.Timestamp("2024-03-05 06:00:00"),
                    ]
                )
            },
        ),
    ]
    shared = {"f": {m: "f" for m in ("rna", "atac", "protein")}}
    result = field_of(audit_both(inputs, shared), "f")
    # x1/x3/x5: one instant in Timestamp/datetime/np.datetime64[us,ms,ns]
    # spellings. x2: date == midnight datetime == datetime64[D].
    # Only x4 differs (atac, in seconds, is one second later).
    assert result.value_conflict_count == 1
    assert result.missingness_difference_count == 0
    assert result.conflict_examples[0].identity_key == (("str", "x4"),)
    assert result.type_families_by_modality == {
        m: (TypeFamily.DATETIME,) for m in ("rna", "atac", "protein")
    }
    assert has_family_drift(result) is False


def test_oracle_datetime_different_instants_conflict() -> None:
    inputs = [
        make_input(
            "rna",
            ["y1", "y2", "y3"],
            {
                "f": object_series(
                    [
                        date(2024, 1, 3),
                        pd.Timestamp("2024-01-04 00:00:00"),
                        np.datetime64("2024-01-05", "D"),
                    ]
                )
            },
        ),
        make_input(
            "atac",
            ["y1", "y2", "y3"],
            {
                "f": object_series(
                    [
                        datetime(2024, 1, 3, 0, 0, 1),
                        np.datetime64("2024-01-04T00:00:00.000001", "us"),
                        pd.Timestamp("2024-01-05"),
                    ]
                )
            },
        ),
    ]
    result = field_of(audit_both(inputs, {"f": {"rna": "f", "atac": "f"}}), "f")
    # y1: midnight vs one second past; y2: one microsecond apart.
    # y3: datetime64[D] == Timestamp at midnight agrees.
    assert result.value_conflict_count == 2
    assert result.missingness_difference_count == 0
    assert [ex.identity_key for ex in result.conflict_examples] == [
        (("str", "y1"),),
        (("str", "y2"),),
    ]


def test_oracle_nat_counts_as_missingness_not_conflict() -> None:
    inputs = [
        make_input(
            "rna",
            ["n1", "n2", "n3", "n4"],
            {
                "f": object_series(
                    [
                        pd.NaT,
                        np.datetime64("NaT", "us"),
                        pd.NaT,
                        pd.Timestamp("2024-02-04"),
                    ]
                )
            },
        ),
        make_input(
            "atac",
            ["n1", "n2", "n3", "n4"],
            {
                "f": object_series(
                    [
                        pd.Timestamp("2024-02-01"),
                        datetime(2024, 2, 2),
                        np.datetime64("NaT", "ns"),
                        np.datetime64("2024-02-04", "D"),
                    ]
                )
            },
        ),
    ]
    result = field_of(audit_both(inputs, {"f": {"rna": "f", "atac": "f"}}), "f")
    # n1/n2: NaT vs instant is a missingness difference, never a value
    # conflict. n3: NaT vs NaT agrees. n4: same instant agrees.
    assert result.value_conflict_count == 0
    assert result.missingness_difference_count == 2
    assert result.missing_counts == {"rna": 3, "atac": 1}
    assert result.type_families_by_modality == {
        "rna": (TypeFamily.DATETIME,),
        "atac": (TypeFamily.DATETIME,),
    }


def test_mixed_family_and_declaration_order() -> None:
    values: list[object] = [1, "a", True, 1.5]
    inputs = [
        make_input("rna", ["c1", "c2", "c3", "c4"], {"f": object_series(values)}),
        make_input("atac", ["c1", "c2", "c3", "c4"], {"f": object_series(list(values))}),
    ]
    result = field_of(audit(inputs, {"f": {"rna": "f", "atac": "f"}}), "f")
    expected = (
        TypeFamily.BOOLEAN,
        TypeFamily.INTEGER,
        TypeFamily.NUMERIC,
        TypeFamily.STRING,
        TypeFamily.MIXED,
    )
    assert result.type_families_by_modality == {"rna": expected, "atac": expected}
    assert result.value_conflict_count == 0
    assert has_family_drift(result) is False


def test_all_null_column_reports_null_family() -> None:
    inputs = [
        make_input("rna", ["c1", "c2"], {"f": object_series([None, None])}),
        make_input("atac", ["c1", "c2"], {"f": ["x", "y"]}),
    ]
    result = field_of(audit(inputs, {"f": {"rna": "f", "atac": "f"}}), "f")
    assert result.type_families_by_modality["rna"] == (TypeFamily.NULL,)
    assert result.missing_counts["rna"] == 2
    assert result.missing_fractions["rna"] == 1.0
    assert result.value_conflict_count == 0
    assert result.missingness_difference_count == 2


def test_int_width_difference_is_not_drift() -> None:
    inputs = [
        make_input("rna", ["c1", "c2"], {"f": pd.array([1, 2], dtype="int32")}),
        make_input("atac", ["c1", "c2"], {"f": [1, 2]}),
    ]
    result = field_of(audit(inputs, {"f": {"rna": "f", "atac": "f"}}), "f")
    assert result.dtypes_by_modality == {"rna": "int32", "atac": "int64"}
    assert result.type_families_by_modality == {
        "rna": (TypeFamily.INTEGER,),
        "atac": (TypeFamily.INTEGER,),
    }
    assert has_family_drift(result) is False
    assert result.value_conflict_count == 0


# ---------------------------------------------------------------------------
# MM-F preset: conflicts located (Q09)
# ---------------------------------------------------------------------------


def test_mm_f_preset_conflicts_located() -> None:
    scenario = preset_mm_f()
    inputs = [scenario.tables[m].to_modality_input() for m in scenario.modalities]
    index = build_identity_keys(inputs, scenario.identity_config)
    result = audit_metadata(inputs, index, scenario.shared_field_map)

    assert result == oracle.reference_metadata(inputs, index, scenario.shared_field_map)

    batch = field_of(result, "batch_id")
    assert batch.value_conflict_count == 4  # string "1" vs numeric 1, all identities
    assert batch.missingness_difference_count == 0
    assert batch.type_families_by_modality == {
        "rna": (TypeFamily.INTEGER,),
        "atac": (TypeFamily.STRING,),
        "protein": (TypeFamily.NUMERIC,),
    }
    assert has_family_drift(batch) is True
    assert len(batch.conflict_examples) == 4
    assert batch.conflict_examples[0].identity_key == (("str", "C001"),)
    assert batch.conflict_examples[0].values_by_modality == {
        "rna": "np.int64(1)",
        "atac": "'1'",
        "protein": "np.float64(1.0)",
    }

    donor = field_of(result, "donor_id")
    assert donor.value_conflict_count == 1  # C002: d1 vs d9
    assert donor.missingness_difference_count == 1  # C004 null in rna
    assert donor.conflict_examples[0].identity_key == (("str", "C002"),)
    assert donor.missing_counts == {"rna": 1, "atac": 0, "protein": 0}

    sample = field_of(result, "sample_id")
    assert sample.value_conflict_count == 0
    assert sample.missingness_difference_count == 0
    assert has_family_drift(sample) is False


# ---------------------------------------------------------------------------
# Declaration discipline: only mapped fields, mapped modalities only
# ---------------------------------------------------------------------------


def test_undeclared_same_name_columns_are_not_compared() -> None:
    inputs = [
        make_input(
            "rna",
            ["c1"],
            {"sample_id": ["s1"], "extra": ["x"]},
        ),
        make_input(
            "atac",
            ["c1"],
            {"sample_id": ["s1"], "extra": ["y"]},
        ),
    ]
    result = audit(inputs, {"sample_id": {"rna": "sample_id", "atac": "sample_id"}})
    assert [f.logical_field for f in result.fields] == ["sample_id"]
    assert field_of(result, "sample_id").value_conflict_count == 0


def test_differently_named_columns_map_to_one_logical_field() -> None:
    inputs = [
        make_input("rna", ["c1", "c2"], {"donor_id": ["d1", "d2"]}),
        make_input("atac", ["c1", "c2"], {"donor": ["d1", "d9"]}),
    ]
    result = field_of(audit(inputs, {"donor": {"rna": "donor_id", "atac": "donor"}}), "donor")
    assert result.columns_by_modality == {"rna": "donor_id", "atac": "donor"}
    assert result.value_conflict_count == 1


def test_not_mapped_modality_is_recorded_by_absence() -> None:
    inputs = [
        make_input("rna", ["c1", "c2"], {"donor": ["d1", "d1"]}),
        make_input("atac", ["c1"], {"donor": ["d1"]}),
        make_input("protein", ["c1", "c2"], {"donor": ["d9", "d9"]}),
    ]
    result = field_of(
        audit(inputs, {"donor": {"rna": "donor", "atac": "donor"}}), "donor"
    )
    # protein is not mapped: absent from every profile dict, and its
    # d9 values never enter the comparison.
    assert set(result.columns_by_modality) == {"rna", "atac"}
    assert set(result.dtypes_by_modality) == {"rna", "atac"}
    assert set(result.type_families_by_modality) == {"rna", "atac"}
    assert set(result.missing_counts) == {"rna", "atac"}
    # c1 compares rna/atac (agree); c2 is valid in only one mapped
    # modality (rna), so it is not compared at all.
    assert result.value_conflict_count == 0
    assert result.missingness_difference_count == 0


def test_fields_follow_shared_field_map_order() -> None:
    inputs = [
        make_input("rna", ["c1"], {"donor": ["d1"], "sample": ["s1"]}),
        make_input("atac", ["c1"], {"donor": ["d1"], "sample": ["s1"]}),
    ]
    result = audit(
        inputs,
        {
            "donor": {"rna": "donor", "atac": "donor"},
            "sample": {"rna": "sample", "atac": "sample"},
        },
    )
    assert [f.logical_field for f in result.fields] == ["donor", "sample"]


def test_empty_shared_field_map_yields_no_fields() -> None:
    inputs = [make_input("rna", ["c1"]), make_input("atac", ["c1"])]
    assert audit(inputs, {}) == MetadataAudit(fields=())


# ---------------------------------------------------------------------------
# Population discipline: duplicates excluded, profiles cover all rows
# ---------------------------------------------------------------------------


def test_duplicate_ambiguous_identities_are_excluded() -> None:
    inputs = [
        make_input(
            "rna",
            ["A", "A", "B", "C"],
            {"donor": object_series(["d1", "dX", None, "d1"])},
        ),
        make_input("atac", ["A", "B", "C"], {"donor": ["d9", "d1", "d1"]}),
        make_input("protein", ["A", "B", "C"], {"donor": ["d9", "d1", "d2"]}),
    ]
    result = field_of(
        audit(inputs, {"donor": {"rna": "donor", "atac": "donor", "protein": "donor"}}),
        "donor",
    )
    # A is duplicate-ambiguous in rna: only atac/protein compare (agree).
    # B: rna null vs d1/d1 -> missingness. C: d1/d1/d2 -> conflict.
    assert result.value_conflict_count == 1
    assert result.missingness_difference_count == 1
    assert result.conflict_examples[0].identity_key == (("str", "C"),)
    # The rna profile still covers all 4 raw rows, duplicates included.
    assert result.missing_counts["rna"] == 1
    assert result.missing_fractions["rna"] == pytest.approx(0.25)


def test_column_profiles_cover_missing_identity_rows() -> None:
    inputs = [
        make_input(
            "rna",
            ["A", ""],
            {"donor": object_series([None, "d9"])},
        ),
        make_input("atac", ["A"], {"donor": ["d1"]}),
    ]
    result = field_of(
        audit(inputs, {"donor": {"rna": "donor", "atac": "donor"}}), "donor"
    )
    # The missing-identity row's "d9" keeps rna's family STRING (not
    # NULL) and the valid row's null counts as missing.
    assert result.type_families_by_modality["rna"] == (TypeFamily.STRING,)
    assert result.missing_counts["rna"] == 1
    assert result.missing_fractions["rna"] == 0.5
    assert result.missingness_difference_count == 1  # A: null vs d1
    assert result.value_conflict_count == 0


def test_conflict_examples_capped_at_five_sorted_by_key_repr() -> None:
    names = [f"C{i:03d}" for i in range(1, 9)]
    inputs = [
        make_input("rna", names, {"donor": ["d1"] * 8}),
        make_input("atac", names, {"donor": ["d9"] * 8}),
    ]
    result = field_of(
        audit(inputs, {"donor": {"rna": "donor", "atac": "donor"}}), "donor"
    )
    assert result.value_conflict_count == 8
    assert len(result.conflict_examples) == 5
    assert [ex.identity_key for ex in result.conflict_examples] == [
        (("str", f"C{i:03d}"),) for i in range(1, 6)
    ]
    assert result.conflict_examples[0].values_by_modality == {
        "rna": "'d1'",
        "atac": "'d9'",
    }


def test_zero_row_modality_profiles_as_null() -> None:
    inputs = [
        make_input("rna", ["c1"], {"donor": ["d1"]}),
        make_input("atac", ["c1"], {"donor": ["d1"]}),
        make_input("protein", [], {"donor": []}),
    ]
    result = field_of(
        audit(inputs, {"donor": {"rna": "donor", "atac": "donor", "protein": "donor"}}),
        "donor",
    )
    assert result.type_families_by_modality["protein"] == (TypeFamily.NULL,)
    assert result.missing_counts["protein"] == 0
    assert result.missing_fractions["protein"] == 0.0
    assert result.value_conflict_count == 0


# ---------------------------------------------------------------------------
# Fail-closed errors
# ---------------------------------------------------------------------------


def test_declared_missing_column_raises_stable_error() -> None:
    inputs = [
        make_input("rna", ["c1"], {"donor": ["d1"]}),
        make_input("atac", ["c1"], {}),
    ]
    with pytest.raises(InputError) as excinfo:
        audit(inputs, {"donor": {"rna": "donor", "atac": "donor"}})
    assert excinfo.value.code == "MM_INPUT_METADATA_COLUMN_MISSING"
    assert "atac" in excinfo.value.message
    assert "donor" in excinfo.value.message


def test_duplicate_column_labels_raise_ambiguous_error() -> None:
    frame = pd.DataFrame([[1, 2], [3, 4]], columns=["f", "f"])
    inputs = [
        ModalityInput(
            name="rna",
            source_path="synthetic://rna",
            obs_names=["c1", "c2"],
            obs=frame,
            n_vars=10,
        ),
        make_input("atac", ["c1", "c2"], {"f": [1, 3]}),
    ]
    with pytest.raises(InputError) as excinfo:
        audit(inputs, {"f": {"rna": "f", "atac": "f"}})
    assert excinfo.value.code == "MM_INPUT_METADATA_COLUMN_AMBIGUOUS"
    assert "rna" in excinfo.value.message


def test_invalid_shared_field_maps_raise_config_errors() -> None:
    inputs = [make_input("rna", ["c1"]), make_input("atac", ["c1"])]
    with pytest.raises(ConfigError) as excinfo:
        audit(inputs, {"f": {"rna": "f", "protein": "f"}})
    assert excinfo.value.code == "MM_CONFIG_SHARED_FIELD_MODALITIES"
    with pytest.raises(ConfigError) as excinfo:
        audit(inputs, {"f": {"rna": "f"}})
    assert excinfo.value.code == "MM_CONFIG_SHARED_FIELD_MODALITIES"


def test_inconsistent_identity_index_raises() -> None:
    inputs = [
        make_input("rna", ["A", "B"], {"f": [1, 2]}),
        make_input("atac", ["A", "B"], {"f": [1, 2]}),
    ]
    index = build_identity_keys(inputs, make_config(["rna", "atac"]))
    corrupted = dataclasses.replace(
        index, valid_keys={**index.valid_keys, "rna": frozenset()}
    )
    with pytest.raises(ModalityMapError) as excinfo:
        audit_metadata(inputs, corrupted, {"f": {"rna": "f", "atac": "f"}})
    assert excinfo.value.code == "MM_METADATA_INCONSISTENT_IDENTITY_INDEX"

    with pytest.raises(ModalityMapError):
        audit_metadata(list(reversed(inputs)), index, {"f": {"rna": "f", "atac": "f"}})


# ---------------------------------------------------------------------------
# 1,000-scenario gate: production == oracle == generator truth
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def scenarios_1000() -> list[Scenario]:
    return generate_scenarios(1000, 20261129)


def test_1000_scenarios_match_oracle_and_truth(scenarios_1000: list[Scenario]) -> None:
    assert len(scenarios_1000) == 1000
    mismatches: list[str] = []
    for scenario in scenarios_1000:
        inputs = [scenario.tables[m].to_modality_input() for m in scenario.modalities]
        index = build_identity_keys(inputs, scenario.identity_config)
        produced = audit_metadata(inputs, index, scenario.shared_field_map)
        expected = oracle.reference_metadata(inputs, index, scenario.shared_field_map)
        if produced != expected:
            mismatches.append(scenario.scenario_id)
            continue
        truth = scenario.truth
        for produced_field, expected_field in zip(
            produced.fields, expected.fields, strict=True
        ):
            logical = produced_field.logical_field
            assert produced_field.value_conflict_count == truth.metadata_value_conflicts[logical]
            assert (
                produced_field.missingness_difference_count
                == truth.metadata_missingness_differences[logical]
            )
            assert produced_field.missing_counts == truth.metadata_missing_counts[logical]
            assert {
                modality: tuple(family.value for family in families)
                for modality, families in produced_field.type_families_by_modality.items()
            } == truth.metadata_type_families[logical]
            assert has_family_drift(produced_field) == has_family_drift(expected_field)
            assert len(produced_field.conflict_examples) <= 5
    assert mismatches == [], f"oracle mismatches in scenarios: {mismatches[:10]}"


# ---------------------------------------------------------------------------
# FIX-P060-08: exact numeric / exotic metadata comparison (P2-06/08/09)
# ---------------------------------------------------------------------------


def test_exact_numeric_beyond_float53_conflicts() -> None:
    inputs = [
        make_input(
            "rna",
            ["c1", "c2", "c3", "c4"],
            {"f": object_series([2**53 + 1, np.uint64(2**64 - 1), 10**400, 1])},
        ),
        make_input(
            "atac",
            ["c1", "c2", "c3", "c4"],
            {
                "f": object_series(
                    [float(2**53), np.uint64(2**64 - 2), 10**400 + 1, 1.0]
                )
            },
        ),
    ]
    result = field_of(audit_both(inputs, {"f": {"rna": "f", "atac": "f"}}), "f")
    # c1/c2 differ beyond float precision; c3 huge ints differ exactly
    # (no OverflowError); only c4 (1 vs 1.0) agrees.
    assert result.value_conflict_count == 3
    assert result.missingness_difference_count == 0


def test_decimal_exact_metadata_and_numeric_family() -> None:
    inputs = [
        make_input(
            "rna",
            ["c1", "c2", "c3"],
            {"f": object_series([Decimal("0.1"), Decimal(1), Decimal("NaN")])},
        ),
        make_input(
            "atac",
            ["c1", "c2", "c3"],
            {"f": object_series([0.1, 1.0, Decimal("NaN")])},
        ),
    ]
    result = field_of(audit_both(inputs, {"f": {"rna": "f", "atac": "f"}}), "f")
    # Decimal("0.1") is exactly 1/10; float 0.1 is not -> conflict.
    # Decimal(1) == 1.0 agrees; Decimal NaN vs NaN is null vs null.
    assert result.value_conflict_count == 1
    assert result.missingness_difference_count == 0
    assert result.missing_counts == {"rna": 1, "atac": 1}
    assert result.type_families_by_modality == {
        "rna": (TypeFamily.NUMERIC,),
        "atac": (TypeFamily.NUMERIC,),
    }
    assert not has_family_drift(result)


def test_timedelta_metadata_agree_conflict_and_nat_null() -> None:
    inputs = [
        make_input(
            "rna",
            ["c1", "c2", "c3"],
            {
                "f": object_series(
                    [np.timedelta64(1, "D"), np.timedelta64(1, "D"), np.timedelta64("NaT", "ns")]
                )
            },
        ),
        make_input(
            "atac",
            ["c1", "c2", "c3"],
            {"f": object_series([timedelta(hours=24), timedelta(days=2), timedelta(days=1)])},
        ),
    ]
    result = field_of(audit_both(inputs, {"f": {"rna": "f", "atac": "f"}}), "f")
    assert result.value_conflict_count == 1  # c2 only
    assert result.missingness_difference_count == 1  # c3 NaT vs value
    assert result.type_families_by_modality == {
        "rna": (TypeFamily.DATETIME,),
        "atac": (TypeFamily.DATETIME,),
    }


def test_sub_microsecond_pd_timedelta_metadata_is_exact_ns() -> None:
    # FIX-P060-09: 1500ns vs 1000ns conflicts (no truncation);
    # 1500ns pd.Timedelta agrees with np.timedelta64(1500, "ns");
    # negative sub-microsecond values stay exact too.
    inputs = [
        make_input(
            "rna",
            ["c1", "c2", "c3"],
            {
                "f": object_series(
                    [
                        pd.Timedelta(1500, unit="ns"),
                        pd.Timedelta(1500, unit="ns"),
                        pd.Timedelta(-500, unit="ns"),
                    ]
                )
            },
        ),
        make_input(
            "atac",
            ["c1", "c2", "c3"],
            {
                "f": object_series(
                    [
                        pd.Timedelta(1000, unit="ns"),
                        np.timedelta64(1500, "ns"),
                        pd.Timedelta(-1000, unit="ns"),
                    ]
                )
            },
        ),
    ]
    result = field_of(audit_both(inputs, {"f": {"rna": "f", "atac": "f"}}), "f")
    assert result.value_conflict_count == 2  # c1 and c3, not c2
    assert result.missingness_difference_count == 0


def test_bytes_and_complex_metadata_families() -> None:
    inputs = [
        make_input(
            "rna",
            ["c1", "c2", "c3"],
            {"f": object_series([b"a", 1 + 2j, 1 + 0j])},
        ),
        make_input(
            "atac",
            ["c1", "c2", "c3"],
            {"f": object_series(["a", 1 + 2j, 1])},
        ),
    ]
    result = field_of(audit_both(inputs, {"f": {"rna": "f", "atac": "f"}}), "f")
    # bytes != str and complex(1,0) != int 1 conflict; complex agrees.
    assert result.value_conflict_count == 2
    assert TypeFamily.NUMERIC in result.type_families_by_modality["rna"]


def test_huge_timedelta_metadata_beyond_int64_ns() -> None:
    # R1 P3-01: metadata comparison must not OverflowError on
    # non-ns-unit pd.Timedelta beyond the int64-ns range.
    huge = pd.Timedelta(days=200_000)
    inputs = [
        make_input("rna", ["c1", "c2"], {"lag": object_series([huge, -huge])}),
        make_input(
            "atac",
            ["c1", "c2"],
            {"lag": object_series([huge, -huge + pd.Timedelta(microseconds=1)])},
        ),
    ]
    result = audit(inputs, {"lag": {"rna": "lag", "atac": "lag"}})
    # c1 agrees exactly; c2 differs by 1us at huge magnitude: 1 conflict.
    assert result.fields[0].value_conflict_count == 1
