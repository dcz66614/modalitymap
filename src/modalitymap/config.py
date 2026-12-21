"""Run-configuration defaults and validation (P060, T002)."""

from __future__ import annotations

from collections.abc import Sequence

from modalitymap.core.types import (
    MAX_MODALITIES,
    MIN_MODALITIES,
    OBS_NAMES_FIELD,
    ConfigError,
    Expectation,
    IdentityConfig,
    IdentitySource,
    Normalization,
    RunConfig,
    validate_identity_config,
    validate_modalities,
    validate_shared_field_map,
    validate_strata_field_map,
)

__all__ = [
    "DEFAULT_MODALITIES",
    "DEFAULT_SHARED_FIELDS",
    "MAIN_SEED",
    "MAX_MODALITIES",
    "MIN_MODALITIES",
    "NOT_MODEL_REGISTRATION_NOTICE",
    "REPORT_SCHEMA_NAME",
    "default_run_config",
    "validate_run_config",
]

DEFAULT_MODALITIES: tuple[str, ...] = ("rna", "atac", "protein")
MAIN_SEED = 20261129
REPORT_SCHEMA_NAME = "modalitymap.report/v1"

#: Shared metadata fields mapped by default (same column name everywhere).
DEFAULT_SHARED_FIELDS: tuple[str, ...] = ("sample_id", "batch_id", "donor_id")

#: Mandatory report limitation: a structural preflight is not a model
#: compatibility certification (project book sections 2.2 and 11).
NOT_MODEL_REGISTRATION_NOTICE = (
    "This report is a structural identity/metadata preflight only. It is "
    "not a model-registration validation and does not guarantee that any "
    "specific model, tool, or version will accept the data."
)


def default_run_config(
    modalities: Sequence[str] = DEFAULT_MODALITIES,
    *,
    expectation: Expectation = Expectation.MOSAIC,
    normalization: Normalization = Normalization.EXACT,
    run_id: str = "MM-RUN-001",
) -> RunConfig:
    """Build the default run config: obs_names identity, EXACT, aggregate-only.

    The default identity is plain ``obs_names`` with no scope fields;
    ``batch_id`` is a coverage stratum only and is never folded into the
    identity key unless the user explicitly configures it.
    """
    modality_tuple = tuple(modalities)
    config = RunConfig(
        modalities=modality_tuple,
        identity=IdentityConfig(
            source=IdentitySource.OBS_NAMES,
            fields_by_modality={m: [OBS_NAMES_FIELD] for m in modality_tuple},
            normalization=normalization,
            expectation=expectation,
        ),
        shared_field_map={
            logical: {m: logical for m in modality_tuple} for logical in DEFAULT_SHARED_FIELDS
        },
        strata_field_map={"batch_id": {m: "batch_id" for m in modality_tuple}},
        include_row_ids=False,
        run_id=run_id,
    )
    validate_run_config(config)
    return config


def validate_run_config(config: RunConfig) -> None:
    """Raise ConfigError (stable ``MM_CONFIG_*`` codes) if invalid."""
    validate_modalities(config.modalities)
    validate_identity_config(config.identity, config.modalities)
    validate_shared_field_map(config.shared_field_map, config.modalities)
    validate_strata_field_map(config.strata_field_map, config.modalities)
    if not isinstance(config.run_id, str) or not config.run_id:
        raise ConfigError(
            "run_id must be a non-empty string",
            code="MM_CONFIG_RUN_ID",
        )
    if not isinstance(config.include_row_ids, bool):
        raise ConfigError(
            "include_row_ids must be a boolean",
            code="MM_CONFIG_INCLUDE_ROW_IDS",
        )
