"""T003 S0 gate tests: backed read-only AnnData/MuData adapters.

S0 evidence produced here (plan section 1.2), per format:

* Backed API: ``anndata.read_h5ad(path, backed="r")`` and
  ``mudata.read_h5mu(path, backed="r")`` (anndata 0.13.5 /
  mudata 0.3.10). Test-local backed opens assert ``isbacked`` is True
  and ``X`` is an on-disk dataset reference (``h5py.Dataset`` /
  sparse dataset proxy), never a ``numpy.ndarray``.
* No X materialization through the real loaders: ``tracemalloc`` peak
  around the loader call on a 2500x5000 float32 fixture (50,000,000
  matrix bytes per modality) must stay below 25,000,000 bytes (half
  the matrix); measured peaks are printed for the handoff log.
* Handle closure: after a load returns, the input file can be
  reopened read/write and overwritten (HDF5 locking would reject
  this if a backed handle leaked), and the returned metadata is
  still fully usable.
* Input immutability: SHA-256 of every input file is identical
  before and after loading.

All fixtures are synthetic (T002 presets / in-test tables) written
under ``tmp_path``; no binary fixtures are committed.
"""

from __future__ import annotations

import hashlib
import importlib.util
import sys
import tracemalloc
import warnings
from pathlib import Path
from types import ModuleType

import anndata as ad
import mudata
import numpy as np
import pandas as pd
import pytest

from modalitymap.core.types import InputError, ModalityInput
from modalitymap.io import load_h5ad_inputs, load_h5mu
from modalitymap.synthetic.generator import RawModalityTable, Scenario
from modalitymap.synthetic.presets import fixed_example_7_2, get_preset

ORACLE_PATH = Path(__file__).resolve().parents[1] / "oracle" / "reference_pairing.py"

BIG_ROWS = 2500
BIG_COLS = 5000
BIG_MATRIX_BYTES = BIG_ROWS * BIG_COLS * 4  # float32 -> 50,000,000
PEAK_LIMIT_BYTES = BIG_MATRIX_BYTES // 2  # loader peak must stay below half


def _load_oracle() -> ModuleType:
    spec = importlib.util.spec_from_file_location("reference_pairing", ORACLE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["reference_pairing"] = module
    spec.loader.exec_module(module)
    return module


oracle = _load_oracle()


# ---------------------------------------------------------------------------
# Fixture helpers
# ---------------------------------------------------------------------------


def _anndata_from_table(table: RawModalityTable, n_vars: int = 4) -> ad.AnnData:
    obs = table.obs.copy()
    obs.index = pd.Index(table.obs_names)
    return ad.AnnData(
        X=np.zeros((len(table.obs_names), n_vars), dtype=np.float32),
        obs=obs,
    )


def _write_h5ad(table: RawModalityTable, path: Path, n_vars: int = 4) -> Path:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _anndata_from_table(table, n_vars=n_vars).write_h5ad(path)
    return path


def _write_h5mu(scenario: Scenario, path: Path, n_vars: int = 4) -> Path:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mdata = mudata.MuData(
            {
                name: _anndata_from_table(scenario.tables[name], n_vars)
                for name in scenario.modalities
            }
        )
        mdata.write(path)
    return path


def _write_scenario_h5ads(scenario: Scenario, directory: Path) -> dict[str, Path]:
    return {
        name: _write_h5ad(scenario.tables[name], directory / f"{name}.h5ad")
        for name in scenario.modalities
    }


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _assert_matches_table(loaded: ModalityInput, table: RawModalityTable, path: Path) -> None:
    assert loaded.name == table.name
    assert loaded.source_path == str(path)
    assert list(loaded.obs_names) == list(table.obs_names)
    assert loaded.n_vars == 4
    assert loaded.n_obs == len(table.obs_names)
    assert list(loaded.obs.columns) == list(table.obs.columns)
    for column in table.obs.columns:
        assert loaded.obs[column].tolist() == table.obs[column].tolist(), column


def _big_table(name: str) -> RawModalityTable:
    return RawModalityTable(
        name=name,
        obs_names=[f"C{i:05d}" for i in range(BIG_ROWS)],
        obs=pd.DataFrame({"sample_id": ["s1"] * BIG_ROWS}),
    )


# ---------------------------------------------------------------------------
# Round trips
# ---------------------------------------------------------------------------


def test_h5ad_roundtrip_mm_b(tmp_path: Path) -> None:
    scenario = get_preset("MM-B")
    paths = _write_scenario_h5ads(scenario, tmp_path)
    hashes_before = {name: _sha256(p) for name, p in paths.items()}

    loaded = load_h5ad_inputs(paths)

    assert [m.name for m in loaded] == ["rna", "atac", "protein"]
    for modality in loaded:
        _assert_matches_table(modality, scenario.tables[modality.name], paths[modality.name])
    assert {name: _sha256(p) for name, p in paths.items()} == hashes_before


def test_h5ad_two_modalities_and_order_preserved(tmp_path: Path) -> None:
    scenario = get_preset("MM-A")
    paths = _write_scenario_h5ads(scenario, tmp_path)
    loaded = load_h5ad_inputs({"atac": paths["atac"], "rna": paths["rna"]})
    assert [m.name for m in loaded] == ["atac", "rna"]


def test_h5mu_roundtrip_mm_b(tmp_path: Path) -> None:
    scenario = get_preset("MM-B")
    path = _write_h5mu(scenario, tmp_path / "mm_b.h5mu")
    hash_before = _sha256(path)

    loaded = load_h5mu(path)

    assert [m.name for m in loaded] == ["rna", "atac", "protein"]
    for modality in loaded:
        _assert_matches_table(modality, scenario.tables[modality.name], path)
    assert _sha256(path) == hash_before


def test_numeric_and_bool_dtypes_preserved(tmp_path: Path) -> None:
    obs = pd.DataFrame(
        {
            "sample_id": ["s1", "s2"],
            "n_reads": [10, 20],
            "score": [1.5, 2.5],
            "passed": [True, False],
        }
    )
    tables = {
        name: RawModalityTable(name=name, obs_names=["A", "B"], obs=obs.copy())
        for name in ("rna", "atac")
    }
    paths = {name: _write_h5ad(t, tmp_path / f"{name}.h5ad") for name, t in tables.items()}

    loaded = load_h5ad_inputs(paths)

    for modality in loaded:
        assert modality.obs["n_reads"].dtype == np.dtype("int64")
        assert modality.obs["score"].dtype == np.dtype("float64")
        assert modality.obs["passed"].dtype == np.dtype("bool")
        assert modality.obs["n_reads"].tolist() == [10, 20]
        assert modality.obs["score"].tolist() == [1.5, 2.5]
        assert modality.obs["passed"].tolist() == [True, False]
        assert modality.obs["sample_id"].tolist() == ["s1", "s2"]


def test_duplicate_obs_names_preserved_verbatim(tmp_path: Path) -> None:
    scenario = get_preset("MM-D")  # C002 duplicated in RNA, C003 in ATAC
    paths = _write_scenario_h5ads(scenario, tmp_path)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        loaded = load_h5ad_inputs(paths)

    by_name = {m.name: m for m in loaded}
    assert list(by_name["rna"].obs_names).count("C002") == 2
    assert list(by_name["atac"].obs_names).count("C003") == 2
    for modality in loaded:
        assert list(modality.obs_names) == list(scenario.tables[modality.name].obs_names)


def test_obs_only_file_without_x_loads(tmp_path: Path) -> None:
    paths: dict[str, Path] = {}
    for name in ("rna", "atac"):
        obs = pd.DataFrame({"sample_id": ["s1", "s2"]}, index=["A", "B"])
        path = tmp_path / f"{name}.h5ad"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ad.AnnData(obs=obs).write_h5ad(path)
        paths[name] = path

    loaded = load_h5ad_inputs(paths)

    assert [m.n_vars for m in loaded] == [0, 0]
    assert [list(m.obs_names) for m in loaded] == [["A", "B"], ["A", "B"]]


def test_returned_obs_is_detached_copy(tmp_path: Path) -> None:
    scenario = get_preset("MM-A")
    paths = _write_scenario_h5ads(scenario, tmp_path)

    loaded = load_h5ad_inputs(paths)
    loaded[0].obs["injected_column"] = "MUTATED"
    loaded[0].obs_names[0] = "MUTATED"  # type: ignore[index]

    reloaded = load_h5ad_inputs(paths)
    assert "injected_column" not in reloaded[0].obs.columns
    assert reloaded[0].obs.iloc[0, 0] == scenario.tables["rna"].obs.iloc[0, 0]
    assert list(reloaded[0].obs_names) == list(scenario.tables["rna"].obs_names)


# ---------------------------------------------------------------------------
# S0: backed state, no X materialization, handle closure
# ---------------------------------------------------------------------------


def test_h5ad_backed_no_x_materialization(tmp_path: Path) -> None:
    big_path = _write_h5ad(_big_table("rna"), tmp_path / "big.h5ad", n_vars=BIG_COLS)
    small_path = _write_h5ad(get_preset("MM-A").tables["atac"], tmp_path / "atac.h5ad")
    hash_before = _sha256(big_path)

    # Test-local backed open mirroring the loader's exact call.
    probe = ad.read_h5ad(big_path, backed="r")
    try:
        assert probe.isbacked
        assert probe.file.is_open
        assert not isinstance(probe.X, np.ndarray)
        x_type = type(probe.X).__name__
    finally:
        probe.file.close()
    assert not probe.file.is_open

    tracemalloc.start()
    loaded = load_h5ad_inputs({"rna": big_path, "atac": small_path})
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    print(
        f"S0 h5ad: X type={x_type}, matrix={BIG_MATRIX_BYTES} bytes, "
        f"loader tracemalloc peak={peak} bytes (limit {PEAK_LIMIT_BYTES})"
    )
    assert peak < PEAK_LIMIT_BYTES, f"loader peak {peak} suggests X materialization"
    assert loaded[0].n_obs == BIG_ROWS and loaded[0].n_vars == BIG_COLS
    assert _sha256(big_path) == hash_before


def test_h5mu_backed_no_x_materialization(tmp_path: Path) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mdata = mudata.MuData(
            {
                "rna": _anndata_from_table(_big_table("rna"), n_vars=BIG_COLS),
                "atac": _anndata_from_table(_big_table("atac"), n_vars=BIG_COLS),
            }
        )
        path = tmp_path / "big.h5mu"
        mdata.write(path)
    del mdata
    hash_before = _sha256(path)

    probe = mudata.read_h5mu(path, backed="r")
    try:
        assert probe.isbacked
        x_types = {}
        for name, modality in probe.mod.items():
            assert modality.isbacked
            assert not isinstance(modality.X, np.ndarray)
            x_types[name] = type(modality.X).__name__
    finally:
        probe.file.close()
    assert not probe.file.is_open
    assert all(not m.file.is_open for m in probe.mod.values())

    tracemalloc.start()
    loaded = load_h5mu(path)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    print(
        f"S0 h5mu: X types={x_types}, matrices=2x{BIG_MATRIX_BYTES} bytes, "
        f"loader tracemalloc peak={peak} bytes (limit {PEAK_LIMIT_BYTES})"
    )
    assert peak < PEAK_LIMIT_BYTES, f"loader peak {peak} suggests X materialization"
    assert [m.n_vars for m in loaded] == [BIG_COLS, BIG_COLS]
    assert _sha256(path) == hash_before


def test_handle_closure_allows_overwrite_and_delete(tmp_path: Path) -> None:
    scenario = get_preset("MM-A")
    paths = _write_scenario_h5ads(scenario, tmp_path)
    mu_path = _write_h5mu(scenario, tmp_path / "mm_a.h5mu")

    loaded_h5ad = load_h5ad_inputs(paths)
    loaded_h5mu = load_h5mu(mu_path)

    # Returned metadata stays valid after the handles are closed.
    assert loaded_h5ad[0].obs["sample_id"].tolist() == ["s1"] * 6
    assert loaded_h5mu[0].obs["sample_id"].tolist() == ["s1"] * 6

    # Overwriting proves no backed handle (HDF5 lock) leaked.
    _write_h5ad(scenario.tables["rna"], paths["rna"])
    _write_h5mu(scenario, mu_path)
    paths["rna"].unlink()
    mu_path.unlink()
    assert not paths["rna"].exists() and not mu_path.exists()


# ---------------------------------------------------------------------------
# Oracle round trip (book section 7.2: union 5 / intersection 1)
# ---------------------------------------------------------------------------


def _assert_fixed_example(loaded: list[ModalityInput], scenario: Scenario) -> None:
    index = oracle.reference_identity_index(loaded, scenario.identity_config)
    pairing = oracle.reference_pairing(index)
    assert pairing.union_count == 5
    assert pairing.intersection_count == 1
    assert pairing.complete_count == 1
    assert pairing.partial_paired_count == 3
    assert pairing.modality_only_count == 1
    assert pairing.row_accounting.input_rows == 10
    assert pairing.row_accounting.classified_rows == 10
    assert pairing.row_accounting.unaccounted_rows == 0


def test_oracle_roundtrip_7_2_via_h5ad(tmp_path: Path) -> None:
    scenario = fixed_example_7_2()
    loaded = load_h5ad_inputs(_write_scenario_h5ads(scenario, tmp_path))
    _assert_fixed_example(loaded, scenario)


def test_oracle_roundtrip_7_2_via_h5mu(tmp_path: Path) -> None:
    scenario = fixed_example_7_2()
    loaded = load_h5mu(_write_h5mu(scenario, tmp_path / "fixed.h5mu"))
    _assert_fixed_example(loaded, scenario)


# ---------------------------------------------------------------------------
# Error discipline
# ---------------------------------------------------------------------------


def test_h5ad_missing_file(tmp_path: Path) -> None:
    good = _write_h5ad(get_preset("MM-A").tables["rna"], tmp_path / "rna.h5ad")
    with pytest.raises(InputError) as excinfo:
        load_h5ad_inputs({"rna": good, "atac": tmp_path / "missing.h5ad"})
    assert excinfo.value.code == "MM_INPUT_FILE_NOT_FOUND"
    assert "atac" in str(excinfo.value)


def test_h5ad_text_file_with_h5ad_suffix(tmp_path: Path) -> None:
    good = _write_h5ad(get_preset("MM-A").tables["rna"], tmp_path / "rna.h5ad")
    fake = tmp_path / "fake.h5ad"
    fake.write_text("not hdf5", encoding="utf-8")
    with pytest.raises(InputError) as excinfo:
        load_h5ad_inputs({"rna": good, "atac": fake})
    assert excinfo.value.code == "MM_INPUT_UNREADABLE"
    # The good file was read first; its handle must already be closed.
    _write_h5ad(get_preset("MM-A").tables["rna"], good)


def test_h5ad_wrong_extension(tmp_path: Path) -> None:
    good = _write_h5ad(get_preset("MM-A").tables["rna"], tmp_path / "rna.h5ad")
    renamed = tmp_path / "atac.txt"
    renamed.write_bytes(good.read_bytes())
    with pytest.raises(InputError) as excinfo:
        load_h5ad_inputs({"rna": good, "atac": renamed})
    assert excinfo.value.code == "MM_INPUT_BAD_EXTENSION"


def test_h5ad_directory_path(tmp_path: Path) -> None:
    good = _write_h5ad(get_preset("MM-A").tables["rna"], tmp_path / "rna.h5ad")
    directory = tmp_path / "dir.h5ad"
    directory.mkdir()
    with pytest.raises(InputError) as excinfo:
        load_h5ad_inputs({"rna": good, "atac": directory})
    assert excinfo.value.code == "MM_INPUT_NOT_A_FILE"


def test_h5ad_modality_count_and_name_errors(tmp_path: Path) -> None:
    scenario = get_preset("MM-A")
    paths = _write_scenario_h5ads(scenario, tmp_path)
    with pytest.raises(InputError) as one:
        load_h5ad_inputs({"rna": paths["rna"]})
    assert one.value.code == "MM_INPUT_MODALITY_COUNT"
    with pytest.raises(InputError) as four:
        load_h5ad_inputs({**paths, "extra": paths["rna"]})
    assert four.value.code == "MM_INPUT_MODALITY_COUNT"
    with pytest.raises(InputError) as empty_name:
        load_h5ad_inputs({"": paths["rna"], "atac": paths["atac"]})
    assert empty_name.value.code == "MM_INPUT_MODALITY_NAME"


def test_h5mu_modality_count_errors(tmp_path: Path) -> None:
    scenario = get_preset("MM-A")
    table = scenario.tables["rna"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        one_path = tmp_path / "one.h5mu"
        mudata.MuData({"rna": _anndata_from_table(table)}).write(one_path)
        four_path = tmp_path / "four.h5mu"
        mudata.MuData(
            {name: _anndata_from_table(table) for name in ("rna", "atac", "protein", "extra")}
        ).write(four_path)
    with pytest.raises(InputError) as one:
        load_h5mu(one_path)
    assert one.value.code == "MM_INPUT_MODALITY_COUNT"
    with pytest.raises(InputError) as four:
        load_h5mu(four_path)
    assert four.value.code == "MM_INPUT_MODALITY_COUNT"


def test_h5mu_missing_and_corrupt(tmp_path: Path) -> None:
    with pytest.raises(InputError) as missing:
        load_h5mu(tmp_path / "missing.h5mu")
    assert missing.value.code == "MM_INPUT_FILE_NOT_FOUND"
    fake = tmp_path / "fake.h5mu"
    fake.write_text("not hdf5", encoding="utf-8")
    with pytest.raises(InputError) as corrupt:
        load_h5mu(fake)
    assert corrupt.value.code == "MM_INPUT_UNREADABLE"
    h5ad = _write_h5ad(get_preset("MM-A").tables["rna"], tmp_path / "rna.h5ad")
    with pytest.raises(InputError) as wrong_ext:
        load_h5mu(h5ad)
    assert wrong_ext.value.code == "MM_INPUT_BAD_EXTENSION"
