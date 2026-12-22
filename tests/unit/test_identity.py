"""T004 unit tests: typed identity keys, normalization, duplicate isolation."""

from __future__ import annotations

import importlib.util
import sys
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd  # type: ignore[import-untyped]
import pytest

from modalitymap.core.identity import build_identity_keys
from modalitymap.core.types import (
    ConfigError,
    Expectation,
    IdentityConfig,
    IdentitySource,
    InputError,
    ModalityInput,
    Normalization,
    ReasonCode,
    RowStatus,
    TypeFamily,
)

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
    source: IdentitySource = IdentitySource.OBS_NAMES,
    normalization: Normalization = Normalization.EXACT,
) -> IdentityConfig:
    return IdentityConfig(
        source=source,
        fields_by_modality={m: list(fields) for m in modalities},
        normalization=normalization,
        expectation=Expectation.MOSAIC,
    )


# ---------------------------------------------------------------------------
# Book section 7.2 fixed example (sample_id + obs_names)
# ---------------------------------------------------------------------------


def _section_7_2_inputs() -> list[ModalityInput]:
    return [
        make_input(
            "rna",
            ["A", "B", "C", "A"],
            {"sample_id": ["s1", "s1", "s1", "s2"]},
        ),
        make_input(
            "atac",
            ["A", "B", "B"],
            {"sample_id": ["s1", "s1", "s2"]},
        ),
        make_input(
            "protein",
            ["A", "C", "A"],
            {"sample_id": ["s1", "s1", "s2"]},
        ),
    ]


def test_section_7_2_valid_sets_match_oracle_and_book() -> None:
    inputs = _section_7_2_inputs()
    config = make_config(
        ["rna", "atac", "protein"], ["sample_id", "obs_names"]
    )
    index = build_identity_keys(inputs, config)
    expected = oracle.reference_identity_index(inputs, config)

    assert index.valid_keys == expected.valid_keys
    assert index.duplicate_groups == expected.duplicate_groups
    assert index.missing_rows == expected.missing_rows
    assert index.row_records == expected.row_records

    def key(sample: str, barcode: str) -> tuple[tuple[str, object], ...]:
        return (("str", sample), ("str", barcode))

    assert index.valid_keys["rna"] == frozenset(
        {key("s1", "A"), key("s1", "B"), key("s1", "C"), key("s2", "A")}
    )
    assert index.valid_keys["atac"] == frozenset(
        {key("s1", "A"), key("s1", "B"), key("s2", "B")}
    )
    assert index.valid_keys["protein"] == frozenset(
        {key("s1", "A"), key("s1", "C"), key("s2", "A")}
    )
    union = set().union(*index.valid_keys.values())
    intersection = set.intersection(
        *(set(keys) for keys in index.valid_keys.values())
    )
    assert len(union) == 5
    assert intersection == {key("s1", "A")}
    assert index.raw_counts == {"rna": 4, "atac": 3, "protein": 3}
    assert len(index.row_records) == 10
    assert all(r.status is RowStatus.VALID for r in index.row_records)
    assert index.type_family_mismatches == ()


# ---------------------------------------------------------------------------
# Strict typing
# ---------------------------------------------------------------------------


def test_string_int_float_bool_are_four_distinct_keys() -> None:
    values: list[object] = [1, 1.0, "1", True]
    inputs = [
        make_input("rna", ["a", "b", "c", "d"], {"cell_id": values}),
        make_input("atac", ["a", "b", "c", "d"], {"cell_id": list(values)}),
    ]
    config = make_config(
        ["rna", "atac"], ["cell_id"], source=IdentitySource.OBS_COLUMNS
    )
    index = build_identity_keys(inputs, config)
    expected_keys = {
        (("int", 1),),
        (("float", 1.0),),
        (("str", "1"),),
        (("bool", True),),
    }
    assert index.valid_keys["rna"] == expected_keys
    assert index.valid_keys["atac"] == expected_keys
    assert len(index.valid_keys["rna"]) == 4
    assert index.duplicate_groups == {"rna": {}, "atac": {}}


def test_numpy_scalars_canonicalize_to_python_keys() -> None:
    inputs = [
        make_input(
            "rna",
            [np.int64(1), np.int64(2), np.bool_(True), np.float64(1.5)],
        ),
        make_input("atac", [1, 2, True, 1.5]),
    ]
    config = make_config(["rna", "atac"], ["obs_names"])
    index = build_identity_keys(inputs, config)
    assert index.valid_keys["rna"] == index.valid_keys["atac"]
    assert index.valid_keys["rna"] == {
        (("int", 1),),
        (("int", 2),),
        (("bool", True),),
        (("float", 1.5),),
    }


def test_numpy_int_column_matches_python_int_list() -> None:
    inputs = [
        make_input(
            "rna",
            ["a", "b"],
            {"sample_id": pd.array([7, 8], dtype="int64")},
        ),
        make_input("atac", ["a", "b"], {"sample_id": [7, 8]}),
    ]
    config = make_config(["rna", "atac"], ["sample_id", "obs_names"])
    index = build_identity_keys(inputs, config)
    assert index.valid_keys["rna"] == index.valid_keys["atac"] == {
        (("int", 7), ("str", "a")),
        (("int", 8), ("str", "b")),
    }


def test_datetime_canonicalization() -> None:
    inputs = [
        make_input(
            "rna",
            [date(2024, 1, 1), datetime(2024, 1, 2, 3, 4, 5), pd.Timestamp("2024-01-03")],
        ),
        make_input(
            "atac",
            [
                np.datetime64("2024-01-01"),
                datetime(2024, 1, 2, 3, 4, 5),
                datetime(2024, 1, 3),
            ],
        ),
    ]
    config = make_config(["rna", "atac"], ["obs_names"])
    index = build_identity_keys(inputs, config)
    assert index.valid_keys["rna"] == index.valid_keys["atac"]
    assert (("date", Fraction(1_704_067_200_000_000_000)),) in index.valid_keys["rna"]


def test_type_family_mismatch_recorded_without_coercion() -> None:
    inputs = [
        make_input("rna", ["A", "B"], {"sample_id": [1, 2]}),
        make_input("atac", ["A", "B"], {"sample_id": ["1", "2"]}),
    ]
    config = make_config(["rna", "atac"], ["sample_id", "obs_names"])
    index = build_identity_keys(inputs, config)
    assert index.valid_keys["rna"].isdisjoint(index.valid_keys["atac"])
    assert len(index.type_family_mismatches) == 1
    mismatch = index.type_family_mismatches[0]
    assert mismatch.field_position == 0
    assert mismatch.field_names_by_modality == {
        "rna": "sample_id",
        "atac": "sample_id",
    }
    assert mismatch.families_by_modality["rna"] == (TypeFamily.INTEGER,)
    assert mismatch.families_by_modality["atac"] == (TypeFamily.STRING,)


def test_categorical_sample_id_encodes_by_value() -> None:
    inputs = [
        make_input(
            "rna",
            ["A", "B"],
            {"sample_id": pd.Categorical(["s1", "s2"])},
        ),
        make_input("atac", ["A", "B"], {"sample_id": ["s1", "s2"]}),
    ]
    config = make_config(["rna", "atac"], ["sample_id", "obs_names"])
    index = build_identity_keys(inputs, config)
    assert index.valid_keys["rna"] == index.valid_keys["atac"] == {
        (("str", "s1"), ("str", "A")),
        (("str", "s2"), ("str", "B")),
    }
    assert index.type_family_mismatches == ()


# ---------------------------------------------------------------------------
# Normalization: EXACT vs TRIM
# ---------------------------------------------------------------------------


def test_trim_collision_merges_only_under_trim() -> None:
    inputs = [
        make_input("rna", [" A", "A", "B"]),
        make_input("atac", ["A", "B"]),
    ]
    trim_index = build_identity_keys(
        inputs, make_config(["rna", "atac"], ["obs_names"], normalization=Normalization.TRIM)
    )
    key_a = (("str", "A"),)
    assert trim_index.duplicate_groups["rna"] == {key_a: (0, 1)}
    assert key_a not in trim_index.valid_keys["rna"]
    assert trim_index.valid_keys["rna"] == {(("str", "B"),)}
    statuses = [r.status for r in trim_index.row_records if r.modality == "rna"]
    assert statuses == [
        RowStatus.DUPLICATE_AMBIGUOUS,
        RowStatus.DUPLICATE_AMBIGUOUS,
        RowStatus.VALID,
    ]

    exact_index = build_identity_keys(
        inputs, make_config(["rna", "atac"], ["obs_names"], normalization=Normalization.EXACT)
    )
    assert exact_index.duplicate_groups["rna"] == {}
    assert exact_index.valid_keys["rna"] == {
        (("str", " A"),),
        (("str", "A"),),
        (("str", "B"),),
    }


def test_trim_pairs_whitespace_variant_across_modalities() -> None:
    inputs = [make_input("rna", [" A "]), make_input("atac", ["A"])]
    index = build_identity_keys(
        inputs, make_config(["rna", "atac"], ["obs_names"], normalization=Normalization.TRIM)
    )
    assert index.valid_keys["rna"] == index.valid_keys["atac"] == {(("str", "A"),)}


def test_whitespace_only_missing_under_trim_valid_under_exact() -> None:
    inputs = [make_input("rna", ["   ", "A"]), make_input("atac", ["A"])]
    trim_index = build_identity_keys(
        inputs, make_config(["rna", "atac"], ["obs_names"], normalization=Normalization.TRIM)
    )
    assert trim_index.missing_rows["rna"] == (0,)
    assert trim_index.row_records[0].status is RowStatus.MISSING_IDENTITY
    assert trim_index.row_records[0].key is None

    exact_index = build_identity_keys(
        inputs, make_config(["rna", "atac"], ["obs_names"], normalization=Normalization.EXACT)
    )
    assert exact_index.missing_rows["rna"] == ()
    assert (("str", "   "),) in exact_index.valid_keys["rna"]


def test_trim_does_not_touch_non_strings_or_case() -> None:
    inputs = [
        make_input("rna", ["a", "A"], {"sample_id": [1, 1]}),
        make_input("atac", ["a"], {"sample_id": [1]}),
    ]
    index = build_identity_keys(
        inputs,
        make_config(
            ["rna", "atac"],
            ["sample_id", "obs_names"],
            normalization=Normalization.TRIM,
        ),
    )
    # No case folding: "a" and "A" stay distinct under TRIM.
    assert index.valid_keys["rna"] == {
        (("int", 1), ("str", "a")),
        (("int", 1), ("str", "A")),
    }


# ---------------------------------------------------------------------------
# Missing components and duplicates
# ---------------------------------------------------------------------------


def test_all_missing_variants_are_missing_identity() -> None:
    values: list[object] = [None, float("nan"), pd.NaT, pd.NA, "", "ok"]
    inputs = [
        make_input(
            "rna",
            [f"r{i}" for i in range(len(values))],
            {"cell_id": values},
        ),
        make_input("atac", ["x"], {"cell_id": ["ok"]}),
    ]
    config = make_config(
        ["rna", "atac"], ["cell_id"], source=IdentitySource.OBS_COLUMNS
    )
    index = build_identity_keys(inputs, config)
    assert index.missing_rows["rna"] == (0, 1, 2, 3, 4)
    for record in index.row_records[:5]:
        assert record.status is RowStatus.MISSING_IDENTITY
        assert record.reason is ReasonCode.MISSING_COMPONENT
        assert record.key is None
    assert index.valid_keys["rna"] == {(("str", "ok"),)}
    assert index.missing_identity_rows == 5


def test_missing_scope_component_makes_row_missing() -> None:
    inputs = [
        make_input("rna", ["A", "A"], {"sample_id": [None, "s1"]}),
        make_input("atac", ["A"], {"sample_id": ["s1"]}),
    ]
    config = make_config(["rna", "atac"], ["sample_id", "obs_names"])
    index = build_identity_keys(inputs, config)
    assert index.missing_rows["rna"] == (0,)
    assert index.valid_keys["rna"] == {(("str", "s1"), ("str", "A"))}


def test_duplicate_rows_all_ambiguous_and_excluded() -> None:
    inputs = [
        make_input("rna", ["A", "B", "A", "A", "C", "B"]),
        make_input("atac", ["A", "B", "C"]),
    ]
    config = make_config(["rna", "atac"], ["obs_names"])
    index = build_identity_keys(inputs, config)
    assert index.duplicate_groups["rna"] == {
        (("str", "A"),): (0, 2, 3),
        (("str", "B"),): (1, 5),
    }
    # Groups are ordered by first row index.
    assert list(index.duplicate_groups["rna"]) == [(("str", "A"),), (("str", "B"),)]
    assert index.valid_keys["rna"] == {(("str", "C"),)}
    dup_records = [
        r for r in index.row_records if r.status is RowStatus.DUPLICATE_AMBIGUOUS
    ]
    assert [r.row_index for r in dup_records] == [0, 1, 2, 3, 5]
    assert all(r.reason is ReasonCode.DUPLICATE_KEY for r in dup_records)
    assert all(r.key is not None for r in dup_records)
    assert index.duplicate_ambiguous_keys == 2


def test_barcode_reuse_distinguished_by_sample_scope() -> None:
    inputs = [
        make_input("rna", ["A", "A"], {"sample_id": ["s1", "s2"]}),
        make_input("atac", ["A"], {"sample_id": ["s2"]}),
    ]
    scoped = build_identity_keys(
        inputs, make_config(["rna", "atac"], ["sample_id", "obs_names"])
    )
    assert scoped.duplicate_groups["rna"] == {}
    assert len(scoped.valid_keys["rna"]) == 2

    unscoped = build_identity_keys(
        inputs, make_config(["rna", "atac"], ["obs_names"])
    )
    assert unscoped.duplicate_groups["rna"] == {(("str", "A"),): (0, 1)}


def test_every_row_accounted_exactly_once() -> None:
    inputs = [
        make_input("rna", ["A", "", "A", "B"]),
        make_input("atac", ["B", "B"]),
        make_input("protein", []),
    ]
    config = make_config(["rna", "atac", "protein"], ["obs_names"])
    index = build_identity_keys(inputs, config)
    seen = [(r.modality, r.row_index) for r in index.row_records]
    assert seen == [
        ("rna", 0),
        ("rna", 1),
        ("rna", 2),
        ("rna", 3),
        ("atac", 0),
        ("atac", 1),
    ]
    assert index.raw_counts == {"rna": 4, "atac": 2, "protein": 0}
    assert len(index.row_records) == sum(index.raw_counts.values())
    valid_rows = [r for r in index.row_records if r.status is RowStatus.VALID]
    assert len(valid_rows) == sum(len(v) for v in index.valid_keys.values())


# ---------------------------------------------------------------------------
# FIX-P060-01: np.datetime64("NaT") is a missing component / metadata null
# ---------------------------------------------------------------------------


def test_numpy_datetime64_nat_is_missing_identity_component() -> None:
    # obs_names values reach the encoders as the exact np.datetime64
    # scalars given here (no pandas dtype coercion to pd.NaT).
    inputs = [
        make_input(
            "rna",
            [
                np.datetime64("NaT"),
                np.datetime64("2024-01-01"),
                np.datetime64("2024-01-02"),
            ],
        ),
        make_input(
            "atac",
            [np.datetime64("2024-01-01"), np.datetime64("NaT")],
        ),
    ]
    config = make_config(["rna", "atac"], ["obs_names"])
    index = build_identity_keys(inputs, config)
    expected = oracle.reference_identity_index(inputs, config)

    assert index == expected  # full IdentityIndex equality
    assert index.missing_rows == {"rna": (0,), "atac": (1,)}
    # Day-unit datetime64 is the calendar-date family (FIX-P060-08).
    assert index.valid_keys["rna"] == {
        (("date", Fraction(1_704_067_200_000_000_000)),),
        (("date", Fraction(1_704_153_600_000_000_000)),),
    }
    assert index.valid_keys["atac"] == {
        (("date", Fraction(1_704_067_200_000_000_000)),)
    }
    nat_records = [
        r for r in index.row_records if r.status is RowStatus.MISSING_IDENTITY
    ]
    assert [(r.modality, r.row_index) for r in nat_records] == [
        ("rna", 0),
        ("atac", 1),
    ]
    assert all(
        r.key is None and r.reason is ReasonCode.MISSING_COMPONENT
        for r in nat_records
    )


def test_numpy_datetime64_nat_in_obs_column_is_missing() -> None:
    # dtype=object keeps the np.datetime64 scalars intact; a plain
    # all-datetime64 list would be coerced to datetime64[ns] / pd.NaT
    # and would not exercise the np.datetime64 NaT path.
    inputs = [
        make_input(
            "rna",
            ["a", "b", "c"],
            {
                "cell_id": pd.Series(
                    [
                        np.datetime64("NaT"),
                        np.datetime64("2024-01-01"),
                        np.datetime64("NaT"),
                    ],
                    dtype=object,
                )
            },
        ),
        make_input(
            "atac",
            ["a"],
            {
                "cell_id": pd.Series(
                    [np.datetime64("2024-01-01")], dtype=object
                )
            },
        ),
    ]
    config = make_config(
        ["rna", "atac"], ["cell_id"], source=IdentitySource.OBS_COLUMNS
    )
    index = build_identity_keys(inputs, config)
    expected = oracle.reference_identity_index(inputs, config)

    assert index == expected
    # Repeated NaT rows are missing, never a duplicate ("NaT") group.
    assert index.missing_rows == {"rna": (0, 2), "atac": ()}
    assert index.duplicate_groups == {"rna": {}, "atac": {}}
    assert index.valid_keys["rna"] == {
        (("date", Fraction(1_704_067_200_000_000_000)),)
    }
    assert index.valid_keys["atac"] == {
        (("date", Fraction(1_704_067_200_000_000_000)),)
    }


def test_metadata_numpy_nat_is_missingness_difference_not_conflict() -> None:
    # Book section 5.8 via the oracle (the production metadata auditor
    # is T006): null vs non-null is a missingness difference, null vs
    # null is nothing, and only real-vs-real disagreement conflicts.
    inputs = [
        make_input(
            "rna",
            ["c1", "c2", "c3", "c4"],
            {
                "assay_date": pd.Series(
                    [
                        np.datetime64("NaT"),
                        np.datetime64("2024-01-02"),
                        np.datetime64("NaT"),
                        np.datetime64("2024-01-03"),
                    ],
                    dtype=object,
                )
            },
        ),
        make_input(
            "atac",
            ["c1", "c2", "c3", "c4"],
            {
                "assay_date": pd.Series(
                    [
                        np.datetime64("2024-01-01"),
                        np.datetime64("2024-01-02"),
                        np.datetime64("NaT"),
                        np.datetime64("2024-01-04"),
                    ],
                    dtype=object,
                )
            },
        ),
    ]
    config = make_config(["rna", "atac"], ["obs_names"])
    index = oracle.reference_identity_index(inputs, config)
    assert build_identity_keys(inputs, config) == index
    audit = oracle.reference_metadata(
        inputs, index, {"assay_date": {"rna": "assay_date", "atac": "assay_date"}}
    )
    field = audit.by_field("assay_date")
    assert field is not None

    # c1: NaT vs real timestamp -> one missingness difference.
    # c3: NaT vs NaT -> null vs null, neither difference nor conflict.
    # c2: equal timestamps -> nothing. c4: real vs real -> conflict.
    assert field.missingness_difference_count == 1
    assert field.value_conflict_count == 1
    assert len(field.conflict_examples) == 1
    assert field.conflict_examples[0].identity_key == (("str", "c4"),)
    assert field.missing_counts == {"rna": 2, "atac": 1}
    assert field.missing_fractions == {"rna": 0.5, "atac": 0.25}
    assert field.type_families_by_modality == {
        "rna": (TypeFamily.DATETIME,),
        "atac": (TypeFamily.DATETIME,),
    }


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


def test_missing_obs_column_raises_stable_input_error() -> None:
    inputs = [
        make_input("rna", ["A"], {"sample_id": ["s1"]}),
        make_input("atac", ["A"], {}),
    ]
    config = make_config(["rna", "atac"], ["sample_id", "obs_names"])
    with pytest.raises(InputError) as excinfo:
        build_identity_keys(inputs, config)
    assert excinfo.value.code == "MM_INPUT_IDENTITY_FIELD_MISSING"
    assert "atac" in excinfo.value.message
    assert "sample_id" in excinfo.value.message


def test_unhashable_component_raises_input_error() -> None:
    inputs = [
        make_input("rna", ["a"], {"cell_id": [["not", "hashable"]]}),
        make_input("atac", ["a"], {"cell_id": ["x"]}),
    ]
    config = make_config(
        ["rna", "atac"], ["cell_id"], source=IdentitySource.OBS_COLUMNS
    )
    with pytest.raises(InputError) as excinfo:
        build_identity_keys(inputs, config)
    assert excinfo.value.code == "MM_INPUT_UNHASHABLE_IDENTITY"


def test_config_missing_modality_fields_raises_config_error() -> None:
    inputs = [make_input("rna", ["A"]), make_input("atac", ["A"])]
    config = IdentityConfig(
        source=IdentitySource.OBS_NAMES,
        fields_by_modality={"rna": ["obs_names"]},
        normalization=Normalization.EXACT,
        expectation=Expectation.MOSAIC,
    )
    with pytest.raises(ConfigError) as excinfo:
        build_identity_keys(inputs, config)
    assert excinfo.value.code == "MM_CONFIG_IDENTITY_FIELDS_MISSING_MODALITY"


# ---------------------------------------------------------------------------
# FIX-P060-08: exotic-type identity correctness (P2-06/07/09)
# ---------------------------------------------------------------------------


def test_timedelta_identity_pairs_across_spellings_and_nat_is_missing() -> None:
    inputs = [
        make_input(
            "rna",
            [np.timedelta64(1, "D"), np.timedelta64("NaT", "ns"), np.timedelta64(90, "m")],
        ),
        make_input("atac", [timedelta(hours=24), pd.Timedelta(minutes=90), timedelta(days=2)]),
    ]
    config = make_config(["rna", "atac"], ["obs_names"])
    index = build_identity_keys(inputs, config)
    assert index == oracle.reference_identity_index(inputs, config)
    assert index.missing_rows == {"rna": (1,), "atac": ()}
    assert index.valid_keys["rna"] & index.valid_keys["atac"] == {
        (("timedelta", Fraction(86_400_000_000_000)),),
        (("timedelta", Fraction(5_400_000_000_000)),),
    }


def test_sub_microsecond_pd_timedelta_identity_is_exact_ns() -> None:
    # FIX-P060-09: 1500ns must not truncate to 1000ns (false pair),
    # and must pair with the same np.timedelta64 duration.
    config = make_config(["rna", "atac"], ["obs_names"])
    apart = [
        make_input("rna", [pd.Timedelta(1500, unit="ns")]),
        make_input("atac", [pd.Timedelta(1000, unit="ns")]),
    ]
    index = build_identity_keys(apart, config)
    assert index == oracle.reference_identity_index(apart, config)
    assert index.valid_keys["rna"] & index.valid_keys["atac"] == set()
    assert len(index.valid_keys["rna"] | index.valid_keys["atac"]) == 2

    together = [
        make_input("rna", [pd.Timedelta(1500, unit="ns")]),
        make_input("atac", [np.timedelta64(1500, "ns")]),
    ]
    index = build_identity_keys(together, config)
    assert index == oracle.reference_identity_index(together, config)
    assert index.valid_keys["rna"] & index.valid_keys["atac"] == {
        (("timedelta", Fraction(1500)),)
    }


def test_negative_sub_microsecond_pd_timedelta_identity_is_exact_ns() -> None:
    config = make_config(["rna", "atac"], ["obs_names"])
    inputs = [
        make_input(
            "rna",
            [pd.Timedelta(-1500, unit="ns"), pd.Timedelta(-500, unit="ns")],
        ),
        make_input(
            "atac",
            [np.timedelta64(-1500, "ns"), pd.Timedelta(-1000, unit="ns")],
        ),
    ]
    index = build_identity_keys(inputs, config)
    assert index == oracle.reference_identity_index(inputs, config)
    # -500ns must not truncate to -1000ns; only -1500ns pairs.
    assert index.valid_keys["rna"] & index.valid_keys["atac"] == {
        (("timedelta", Fraction(-1500)),)
    }
    assert len(index.valid_keys["rna"] | index.valid_keys["atac"]) == 3


def test_huge_int_identity_pairs_exactly() -> None:
    inputs = [
        make_input("rna", [10**30, 10**400]),
        make_input("atac", [10**30, 10**400 + 1]),
    ]
    config = make_config(["rna", "atac"], ["obs_names"])
    index = build_identity_keys(inputs, config)
    assert index == oracle.reference_identity_index(inputs, config)
    assert index.valid_keys["rna"] & index.valid_keys["atac"] == {(("int", 10**30),)}


def test_datetime_identity_by_instant_offsets_and_naive() -> None:
    inputs = [
        make_input(
            "rna",
            [
                datetime.fromisoformat("2024-01-01T01:00:00+01:00"),
                datetime(2024, 1, 2, 3, 4, 5),
            ],
        ),
        make_input(
            "atac",
            [
                datetime(2024, 1, 1, tzinfo=UTC),
                np.datetime64("2024-01-02T03:04:05", "s"),
            ],
        ),
    ]
    config = make_config(["rna", "atac"], ["obs_names"])
    index = build_identity_keys(inputs, config)
    assert index == oracle.reference_identity_index(inputs, config)
    # Same instant in different offsets pairs; naive reads on UTC scale.
    assert index.valid_keys["rna"] == index.valid_keys["atac"]
    assert len(index.valid_keys["rna"]) == 2


def test_date_identity_distinct_from_datetime_midnight() -> None:
    inputs = [
        make_input("rna", [date(2024, 1, 1), datetime(2024, 1, 2)]),
        make_input(
            "atac",
            [np.datetime64("2024-01-01", "D"), np.datetime64("2024-01-02", "D")],
        ),
    ]
    config = make_config(["rna", "atac"], ["obs_names"])
    index = build_identity_keys(inputs, config)
    assert index == oracle.reference_identity_index(inputs, config)
    # date pairs with day-unit datetime64; datetime-at-midnight does not
    # pair with the calendar date of the same day.
    assert index.valid_keys["rna"] & index.valid_keys["atac"] == {
        (("date", Fraction(1_704_067_200_000_000_000)),)
    }


def test_nan_like_and_exotic_identity_families() -> None:
    inputs = [
        make_input(
            "rna",
            [Decimal("NaN"), Decimal("NaN"), Decimal(1), b"a", 1 + 2j, complex(float("nan"), 0)],
        ),
        make_input("atac", [Decimal(1), 1, "a", 1 + 2j, Decimal("sNaN")]),
    ]
    config = make_config(["rna", "atac"], ["obs_names"])
    index = build_identity_keys(inputs, config)
    assert index == oracle.reference_identity_index(inputs, config)
    # Decimal NaN / complex NaN are missing, never valid or duplicate keys.
    assert index.missing_rows == {"rna": (0, 1, 5), "atac": (4,)}
    assert index.duplicate_groups == {"rna": {}, "atac": {}}
    # Decimal(1) != int 1, bytes != str; complex pairs with complex.
    assert index.valid_keys["rna"] & index.valid_keys["atac"] == {
        (("decimal", Fraction(1)),),
        (("complex", (Fraction(1), Fraction(2))),),
    }
    families = index.type_family_mismatches[0].families_by_modality
    assert TypeFamily.NUMERIC in families["rna"]  # Decimal/complex, not string


def test_huge_timedelta_identity_beyond_int64_ns() -> None:
    # R1 P3-01: non-ns-unit pd.Timedelta beyond ~+/-292 years; .value
    # raises OverflowError there, exact field arithmetic must not.
    huge = pd.Timedelta(days=200_000)
    inputs = [
        make_input("rna", [huge, -huge, huge + pd.Timedelta(microseconds=1)]),
        make_input("atac", [huge, -huge, huge + pd.Timedelta(microseconds=2)]),
    ]
    config = make_config(["rna", "atac"], ["obs_names"])
    index = build_identity_keys(inputs, config)
    assert index == oracle.reference_identity_index(inputs, config)
    assert len(index.valid_keys["rna"] & index.valid_keys["atac"]) == 2
    assert len(index.valid_keys["rna"]) == 3  # +1us stays distinct


def test_timedelta_ns_helpers_agree_across_modules() -> None:
    # R1 P3-01: identity/coverage/metadata tokenize identically.
    from modalitymap.core.coverage import _timedelta_ns as coverage_ns
    from modalitymap.core.identity import _timedelta_ns as identity_ns
    from modalitymap.core.metadata import _timedelta_ns as metadata_ns

    values = [
        pd.Timedelta(days=200_000),
        pd.Timedelta(days=-200_000, microseconds=1),
        pd.Timedelta(days=10**9),
        pd.Timedelta(nanoseconds=-5),
        pd.Timedelta(days=100_000, nanoseconds=1),
        timedelta(days=3, microseconds=7),
    ]
    for value in values:
        expected = identity_ns(value)
        assert coverage_ns(value) == expected
        assert metadata_ns(value) == expected
    # Distinct magnitudes stay distinct (no truncation/wraparound).
    tokens = {identity_ns(value) for value in values}
    assert len(tokens) == len(values)


def test_families_recorded_after_missing_component() -> None:
    # R1 P3-05(a): a missing first component must not hide the type
    # family observed at later positions of the same row.
    inputs = [
        make_input("rna", ["A", "B"], {"sample_id": [None, "s1"]}),
        make_input("atac", [1, 2], {"sample_id": ["s1", "s1"]}),
    ]
    config = make_config(["rna", "atac"], ["sample_id", "obs_names"])
    index = build_identity_keys(inputs, config)
    assert index == oracle.reference_identity_index(inputs, config)
    positions = {m.field_position for m in index.type_family_mismatches}
    # Position 1 (str vs int) is seen even though rna row 0 is missing
    # at position 0; position 0 itself agrees (str in both).
    assert positions == {1}


def test_date_vs_datetime_subtype_mismatch_diagnostic() -> None:
    # R1 P3-05(b): same DATETIME family, different subtypes.
    inputs = [
        make_input("rna", [date(2024, 1, 1)]),
        make_input("atac", [datetime(2024, 1, 1)]),
    ]
    config = make_config(["rna", "atac"], ["obs_names"])
    index = build_identity_keys(inputs, config)
    assert index == oracle.reference_identity_index(inputs, config)
    assert index.valid_keys["rna"].isdisjoint(index.valid_keys["atac"])
    assert len(index.type_family_mismatches) == 1
    mismatch = index.type_family_mismatches[0]
    assert mismatch.families_by_modality["rna"] == (TypeFamily.DATETIME,)
    assert mismatch.families_by_modality["atac"] == (TypeFamily.DATETIME,)
    assert mismatch.subtypes_by_modality == {
        "rna": ("date",),
        "atac": ("datetime",),
    }


def test_bytes_vs_str_subtype_mismatch_diagnostic() -> None:
    # R1 P3-05(b): same STRING family, different subtypes.
    inputs = [make_input("rna", [b"A"]), make_input("atac", ["A"])]
    config = make_config(["rna", "atac"], ["obs_names"])
    index = build_identity_keys(inputs, config)
    assert index == oracle.reference_identity_index(inputs, config)
    assert len(index.type_family_mismatches) == 1
    assert index.type_family_mismatches[0].subtypes_by_modality == {
        "rna": ("bytes",),
        "atac": ("str",),
    }


def test_identical_subtype_mix_is_not_a_mismatch() -> None:
    # Both modalities use date and datetime identically: keys pair,
    # no diagnostic noise.
    values = [date(2024, 1, 1), datetime(2024, 1, 2)]
    inputs = [make_input("rna", list(values)), make_input("atac", list(values))]
    config = make_config(["rna", "atac"], ["obs_names"])
    index = build_identity_keys(inputs, config)
    assert index == oracle.reference_identity_index(inputs, config)
    assert index.type_family_mismatches == ()
