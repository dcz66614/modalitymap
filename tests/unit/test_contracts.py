"""T002 contract tests: report schema, config validation, oracle independence."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import jsonschema
import pytest

from modalitymap.config import (
    MAIN_SEED,
    MAX_MODALITIES,
    MIN_MODALITIES,
    NOT_MODEL_REGISTRATION_NOTICE,
    REPORT_SCHEMA_NAME,
    default_run_config,
    validate_run_config,
)
from modalitymap.core.types import (
    ConfigError,
    Expectation,
    IdentityConfig,
    IdentitySource,
    MembershipClass,
    Normalization,
    RowStatus,
    RunConfig,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SCHEMA_PATH = REPO_ROOT / "schemas" / "modalitymap.report.v1.schema.json"
ORACLE_PATH = REPO_ROOT / "tests" / "oracle" / "reference_pairing.py"


@pytest.fixture(scope="module")
def schema() -> dict:
    return json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def validator(schema: dict) -> jsonschema.Draft202012Validator:
    jsonschema.Draft202012Validator.check_schema(schema)
    return jsonschema.Draft202012Validator(schema)


def book_example_completed() -> dict:
    """PROJECT_BOOK section 6.3 example, completed with the remaining
    required report sections (the book prints a structural excerpt and
    states the formal schema file is authoritative).

    Membership patterns are derived from the section 7.2 identities:
    s1:A complete; s1:B rna+atac; s1:C and s2:A rna+protein; s2:B
    atac-only -- consistent with the example's pairwise counts.
    """
    return {
        "schema": "modalitymap.report/v1",
        "project": "P060",
        "run_id": "MM-DEMO-001",
        "expectation": "mosaic",
        "modalities": ["rna", "atac", "protein"],
        "identity": {
            "source": "obs_names",
            "scope_fields": ["sample_id"],
            "normalization": "exact",
            # ADR-002: fields_by_modality is required.
            "fields_by_modality": {
                "rna": ["sample_id", "obs_names"],
                "atac": ["sample_id", "obs_names"],
                "protein": ["sample_id", "obs_names"],
            },
        },
        "counts": {
            "raw_observations": 10,
            "unique_valid_identities": 5,
            "union": 5,
            "all_modalities_intersection": 1,
            "complete": 1,
            "partial_paired": 3,
            "modality_only": 1,
            "duplicate_ambiguous_keys": 0,
            "missing_identity_rows": 0,
            # ADR-001: mosaic expectation, so nothing is orphan-expected.
            "orphan_expected": 0,
            # ADR-002 per-modality raw/valid counts (section 7.2).
            "raw_by_modality": {"rna": 4, "atac": 3, "protein": 3},
            "valid_by_modality": {"rna": 4, "atac": 3, "protein": 3},
        },
        "pairwise_overlap": {
            "rna|atac": 2,
            "rna|protein": 3,
            "atac|protein": 1,
        },
        # ADR-001 directional coverage from section 7.2 valid counts
        # (rna 4, atac 3, protein 3) and complete coverage (1 each).
        "pairwise_coverage": {
            "rna->atac": 0.5,
            "atac->rna": 2 / 3,
            "rna->protein": 0.75,
            "protein->rna": 1.0,
            "atac->protein": 1 / 3,
            "protein->atac": 1 / 3,
        },
        "complete_coverage": {"rna": 0.25, "atac": 1 / 3, "protein": 1 / 3},
        "membership_patterns": [
            {
                "modalities": ["rna", "atac", "protein"],
                "count": 1,
                "classification": "complete",
                "orphan_expected": False,
            },
            {"modalities": ["rna", "atac"], "count": 1,
             "classification": "partial_paired", "orphan_expected": False},
            {"modalities": ["rna", "protein"], "count": 2,
             "classification": "partial_paired", "orphan_expected": False},
            {"modalities": ["atac"], "count": 1,
             "classification": "modality_only", "orphan_expected": False},
        ],
        # ADR-001 aggregates: section 7.2 has no identity anomalies.
        "identity_diagnostics": {
            "type_family_mismatches": [],
            "duplicate_ambiguous": {"keys": 0, "rows": 0},
            "missing_identity": {"rows": 0},
        },
        "batch_coverage": [],
        "metadata_audit": [],
        "retention_preview": {
            "intersection_retained": 1,
            "union_retained": 5,
            "intersection_retention": 0.2,
        },
        "row_accounting": {
            "input_rows": 10,
            "classified_rows": 10,
            "unaccounted_rows": 0,
        },
        # ADR-002: overlap_graph/diagnostics required; every pair
        # overlaps in section 7.2, so the graph is connected.
        "overlap_graph": {"connected": True, "disconnected_pairs": []},
        "diagnostics": [],
        "privacy": {
            "raw_ids_included": False,
            "raw_metadata_values_included": False,
            # ADR-002: no batch_coverage in this excerpt, so no labels.
            "strata_labels_included": False,
        },
        "limitations": [NOT_MODEL_REGISTRATION_NOTICE],
    }


def test_schema_is_valid_draft_2020_12(schema: dict) -> None:
    assert schema["$schema"] == "https://json-schema.org/draft/2020-12/schema"
    jsonschema.Draft202012Validator.check_schema(schema)


def test_schema_validates_book_6_3_example(
    validator: jsonschema.Draft202012Validator,
) -> None:
    errors = list(validator.iter_errors(book_example_completed()))
    assert errors == []


def test_schema_rejects_missing_required_key(
    validator: jsonschema.Draft202012Validator,
) -> None:
    report = book_example_completed()
    del report["counts"]
    errors = list(validator.iter_errors(report))
    assert errors
    assert any("counts" in error.message for error in errors)


def test_schema_rejects_wrong_schema_const(
    validator: jsonschema.Draft202012Validator,
) -> None:
    report = book_example_completed()
    report["schema"] = "modalitymap.report/v2"
    assert list(validator.iter_errors(report))


def test_schema_rejects_wrong_project_const(
    validator: jsonschema.Draft202012Validator,
) -> None:
    report = book_example_completed()
    report["project"] = "P999"
    assert list(validator.iter_errors(report))


def test_schema_rejects_negative_count(
    validator: jsonschema.Draft202012Validator,
) -> None:
    report = book_example_completed()
    report["counts"]["union"] = -1
    assert list(validator.iter_errors(report))


def test_schema_rejects_unknown_top_level_property(
    validator: jsonschema.Draft202012Validator,
) -> None:
    report = book_example_completed()
    report["surprise"] = 1
    assert list(validator.iter_errors(report))


def test_schema_rejects_bad_expectation_and_modality_count(
    validator: jsonschema.Draft202012Validator,
) -> None:
    report = book_example_completed()
    report["expectation"] = "diagonal"
    assert list(validator.iter_errors(report))

    report = book_example_completed()
    report["modalities"] = ["rna"]
    assert list(validator.iter_errors(report))

    report = book_example_completed()
    report["modalities"] = ["rna", "atac", "protein", "extra"]
    assert list(validator.iter_errors(report))


def test_schema_accepts_null_retention_and_two_modalities(
    validator: jsonschema.Draft202012Validator,
) -> None:
    report = book_example_completed()
    report["modalities"] = ["rna", "atac"]
    report["retention_preview"]["intersection_retention"] = None
    report["privacy"]["raw_ids_included"] = True  # boolean, opt-in allowed
    assert list(validator.iter_errors(report)) == []


def test_limitations_can_carry_not_model_registration_notice(
    validator: jsonschema.Draft202012Validator,
) -> None:
    report = book_example_completed()
    assert "not a model-registration validation" in report["limitations"][0]
    report["limitations"] = []
    assert list(validator.iter_errors(report))


def test_report_schema_name_constant() -> None:
    assert REPORT_SCHEMA_NAME == "modalitymap.report/v1"
    assert MAIN_SEED == 20261129
    assert MIN_MODALITIES == 2
    assert MAX_MODALITIES == 3


def test_default_run_config_is_valid() -> None:
    config = default_run_config()
    validate_run_config(config)
    assert config.modalities == ("rna", "atac", "protein")
    assert config.identity.source is IdentitySource.OBS_NAMES
    assert config.identity.normalization is Normalization.EXACT
    assert config.include_row_ids is False
    # batch_id is a stratum by default, never an identity field.
    for fields in config.identity.fields_by_modality.values():
        assert fields == ["obs_names"]


def _config_with_modalities(modalities: list[str]) -> RunConfig:
    return RunConfig(
        modalities=tuple(modalities),
        identity=IdentityConfig(
            source=IdentitySource.OBS_NAMES,
            fields_by_modality={m: ["obs_names"] for m in modalities},
            normalization=Normalization.EXACT,
            expectation=Expectation.MOSAIC,
        ),
        shared_field_map={"sample_id": {m: "sample_id" for m in modalities}},
    )


def test_config_rejects_one_modality() -> None:
    with pytest.raises(ConfigError) as excinfo:
        validate_run_config(_config_with_modalities(["rna"]))
    assert excinfo.value.code == "MM_CONFIG_MODALITY_COUNT"


def test_config_rejects_four_modalities() -> None:
    with pytest.raises(ConfigError) as excinfo:
        validate_run_config(_config_with_modalities(["rna", "atac", "protein", "extra"]))
    assert excinfo.value.code == "MM_CONFIG_MODALITY_COUNT"


def test_config_rejects_duplicate_modality_names() -> None:
    config = RunConfig(
        modalities=("rna", "rna"),
        identity=IdentityConfig(
            source=IdentitySource.OBS_NAMES,
            fields_by_modality={"rna": ["obs_names"]},
            normalization=Normalization.EXACT,
            expectation=Expectation.MOSAIC,
        ),
        shared_field_map={},
    )
    with pytest.raises(ConfigError) as excinfo:
        validate_run_config(config)
    assert excinfo.value.code == "MM_CONFIG_DUPLICATE_MODALITY"


def test_config_rejects_obs_columns_with_empty_fields() -> None:
    config = RunConfig(
        modalities=("rna", "atac"),
        identity=IdentityConfig(
            source=IdentitySource.OBS_COLUMNS,
            fields_by_modality={"rna": ["cell_id"], "atac": []},
            normalization=Normalization.EXACT,
            expectation=Expectation.MOSAIC,
        ),
        shared_field_map={},
    )
    with pytest.raises(ConfigError) as excinfo:
        validate_run_config(config)
    assert excinfo.value.code == "MM_CONFIG_IDENTITY_FIELDS_EMPTY"


def test_config_rejects_obs_names_source_without_obs_names_field() -> None:
    config = RunConfig(
        modalities=("rna", "atac"),
        identity=IdentityConfig(
            source=IdentitySource.OBS_NAMES,
            fields_by_modality={"rna": ["sample_id"], "atac": ["obs_names"]},
            normalization=Normalization.EXACT,
            expectation=Expectation.MOSAIC,
        ),
        shared_field_map={},
    )
    with pytest.raises(ConfigError) as excinfo:
        validate_run_config(config)
    assert excinfo.value.code == "MM_CONFIG_IDENTITY_OBS_NAMES_REQUIRED"


def test_config_rejects_missing_and_unknown_identity_modalities() -> None:
    config = RunConfig(
        modalities=("rna", "atac"),
        identity=IdentityConfig(
            source=IdentitySource.OBS_NAMES,
            fields_by_modality={"rna": ["obs_names"], "protein": ["obs_names"]},
            normalization=Normalization.EXACT,
            expectation=Expectation.MOSAIC,
        ),
        shared_field_map={},
    )
    with pytest.raises(ConfigError) as excinfo:
        validate_run_config(config)
    assert excinfo.value.code == "MM_CONFIG_IDENTITY_FIELDS_MISSING_MODALITY"


def test_config_rejects_shared_field_with_one_modality() -> None:
    config = default_run_config()
    broken = RunConfig(
        modalities=config.modalities,
        identity=config.identity,
        shared_field_map={"sample_id": {"rna": "sample_id"}},
        strata_field_map=config.strata_field_map,
        run_id=config.run_id,
    )
    with pytest.raises(ConfigError) as excinfo:
        validate_run_config(broken)
    assert excinfo.value.code == "MM_CONFIG_SHARED_FIELD_MODALITIES"


def test_enum_values_match_report_vocabulary() -> None:
    assert IdentitySource.OBS_NAMES.value == "obs_names"
    assert IdentitySource.OBS_COLUMNS.value == "obs_columns"
    assert Normalization.EXACT.value == "exact"
    assert Normalization.TRIM.value == "trim"
    assert Expectation.FULLY_PAIRED.value == "fully_paired"
    assert Expectation.MOSAIC.value == "mosaic"
    assert MembershipClass.COMPLETE.value == "complete"
    assert MembershipClass.PARTIAL_PAIRED.value == "partial_paired"
    assert MembershipClass.MODALITY_ONLY.value == "modality_only"
    assert RowStatus.VALID.value == "valid"
    assert RowStatus.DUPLICATE_AMBIGUOUS.value == "duplicate_ambiguous"
    assert RowStatus.MISSING_IDENTITY.value == "missing_identity"


def test_identity_config_accepts_string_enums_and_scope_fields() -> None:
    config = IdentityConfig(
        source="obs_names",  # type: ignore[arg-type]
        fields_by_modality={"rna": ["sample_id", "obs_names"]},
        normalization="trim",  # type: ignore[arg-type]
        expectation="mosaic",  # type: ignore[arg-type]
    )
    assert config.source is IdentitySource.OBS_NAMES
    assert config.normalization is Normalization.TRIM
    assert config.scope_fields("rna") == ["sample_id"]


def test_oracle_does_not_import_production_algorithms() -> None:
    source = ORACLE_PATH.read_text(encoding="utf-8")
    forbidden = [
        "modalitymap.core.identity",
        "modalitymap.core.pairing",
        "modalitymap.core.metadata",
        "modalitymap.core.coverage",
        "from modalitymap.core import identity",
        "from modalitymap.core import pairing",
        "from modalitymap.core import metadata",
        "from modalitymap.core import coverage",
    ]
    import_lines = [
        line.strip()
        for line in source.splitlines()
        if line.strip().startswith(("import ", "from "))
    ]
    for line in import_lines:
        for needle in forbidden:
            assert needle not in line, f"oracle imports production module: {line}"
    # The oracle may share the frozen contracts only.
    assert any("modalitymap.core.types" in line for line in import_lines)


def test_schema_counts_cover_book_example_fields(schema: dict) -> None:
    counts_required = set(schema["properties"]["counts"]["required"])
    assert counts_required == {
        "raw_observations",
        "unique_valid_identities",
        "union",
        "all_modalities_intersection",
        "complete",
        "partial_paired",
        "modality_only",
        "duplicate_ambiguous_keys",
        "missing_identity_rows",
        "orphan_expected",  # ADR-001
        "raw_by_modality",  # ADR-002
        "valid_by_modality",  # ADR-002
    }
    example = copy.deepcopy(book_example_completed())
    assert set(example["counts"]) == counts_required
