"""FIX-P060-07 config regressions (T011 P2-04, P2-05, P2-11).

Identity-field arity must match across modalities, modality names
carrying report-key separators (``|`` / ``->``) are rejected up
front, and ``default_run_config()`` maps no shared fields or strata
unless the caller declares them explicitly.
"""

from __future__ import annotations

import pandas as pd  # type: ignore[import-untyped]
import pytest

from modalitymap.config import default_run_config, validate_run_config
from modalitymap.core.types import (
    ConfigError,
    Expectation,
    IdentityConfig,
    IdentitySource,
    ModalityInput,
    Normalization,
    RunConfig,
)


def _config(
    modalities: tuple[str, ...],
    fields_by_modality: dict[str, list[str]],
    *,
    source: IdentitySource = IdentitySource.OBS_NAMES,
) -> RunConfig:
    return RunConfig(
        modalities=modalities,
        identity=IdentityConfig(
            source=source,
            fields_by_modality=fields_by_modality,
            normalization=Normalization.EXACT,
            expectation=Expectation.MOSAIC,
        ),
        shared_field_map={},
    )


# ---------------------------------------------------------------------------
# P2-04: identity field arity mismatch
# ---------------------------------------------------------------------------


def test_identity_arity_mismatch_rejected_with_stable_code() -> None:
    # RNA scoped by sample_id, ATAC not: keys could never pair, so
    # this is a config error, not a silent "no overlap" result.
    config = _config(
        ("rna", "atac"),
        {"rna": ["sample_id", "obs_names"], "atac": ["obs_names"]},
    )
    with pytest.raises(ConfigError) as excinfo:
        validate_run_config(config)
    assert excinfo.value.code == "MM_CONFIG_IDENTITY_ARITY_MISMATCH"
    message = str(excinfo.value)
    assert "'rna' has 2" in message
    assert "'atac' has 1" in message


def test_identity_arity_mismatch_rejected_for_obs_columns() -> None:
    config = _config(
        ("rna", "atac"),
        {"rna": ["sample_id", "barcode"], "atac": ["barcode"]},
        source=IdentitySource.OBS_COLUMNS,
    )
    with pytest.raises(ConfigError) as excinfo:
        validate_run_config(config)
    assert excinfo.value.code == "MM_CONFIG_IDENTITY_ARITY_MISMATCH"


def test_identity_equal_arity_per_modality_mapping_accepted() -> None:
    # Per-modality column names may differ (book section 3.4); only
    # the arity must match.
    config = _config(
        ("rna", "atac"),
        {"rna": ["sample", "obs_names"], "atac": ["sample_id", "obs_names"]},
    )
    validate_run_config(config)


# ---------------------------------------------------------------------------
# P2-05: modality names containing report-key separators
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_name", ["rna|x", "rna->x", "a|b->c"])
def test_modality_name_with_separator_rejected(bad_name: str) -> None:
    config = _config(
        (bad_name, "atac"),
        {bad_name: ["obs_names"], "atac": ["obs_names"]},
    )
    with pytest.raises(ConfigError) as excinfo:
        validate_run_config(config)
    assert excinfo.value.code == "MM_CONFIG_MODALITY_NAME_SEPARATOR"
    assert bad_name in str(excinfo.value)
    assert "'|'" in str(excinfo.value)
    assert "'->'" in str(excinfo.value)


def test_default_run_config_rejects_separator_modality_name() -> None:
    with pytest.raises(ConfigError) as excinfo:
        default_run_config(("rna|x", "atac"))
    assert excinfo.value.code == "MM_CONFIG_MODALITY_NAME_SEPARATOR"


# ---------------------------------------------------------------------------
# P2-11: default_run_config is identity-only unless declared
# ---------------------------------------------------------------------------


def test_default_run_config_maps_no_shared_fields_or_strata() -> None:
    # Both modalities carry same-name batch + cell_type columns; the
    # default config must map neither (same name != same semantics,
    # and strata labels would land in the default report).
    inputs = [
        ModalityInput(
            name=name,
            source_path=f"synthetic://{name}",
            obs_names=["c1", "c2"],
            obs=pd.DataFrame(
                {"batch": ["b1", "b1"], "cell_type": ["t", "t"]}
            ),
        )
        for name in ("rna", "atac")
    ]
    assert all("batch" in modality_input.obs for modality_input in inputs)
    assert all("cell_type" in modality_input.obs for modality_input in inputs)

    config = default_run_config(("rna", "atac"))
    assert config.shared_field_map == {}
    assert config.strata_field_map == {}
    assert "batch" not in config.shared_field_map
    assert "cell_type" not in config.shared_field_map
    assert "batch" not in config.strata_field_map
    for fields in config.identity.fields_by_modality.values():
        assert fields == ["obs_names"]


def test_default_run_config_explicit_shared_and_strata_opt_in() -> None:
    config = default_run_config(
        ("rna", "atac"),
        shared_fields=["cell_type"],
        strata_field="batch",
    )
    assert config.shared_field_map == {
        "cell_type": {"rna": "cell_type", "atac": "cell_type"}
    }
    assert config.strata_field_map == {
        "batch": {"rna": "batch", "atac": "batch"}
    }
    validate_run_config(config)
