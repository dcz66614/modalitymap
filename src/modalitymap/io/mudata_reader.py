"""Read-only MuData (.h5mu) adapter (P060, T003).

S0 contract (project book section 0, plan section 1.2): the file is
opened through the official ``mudata.read_h5mu(path, backed="r")``
path. Verified on mudata 0.3.10: the returned ``MuData`` reports
``isbacked == True``, every per-modality ``AnnData`` in ``mdata.mod``
is itself backed with ``X`` held as an on-disk ``h5py.Dataset``
reference, and ``obs_names``/``obs``/``n_vars`` are readable per
modality without materializing any ``X`` (two 2500x5000 float32
modalities load with a tracemalloc peak under 2 MB; see
``tests/integration/test_io_backed.py``). Because the official backed
path proves out, no modality-level fallback reader and no hand-rolled
HDF5 parsing is needed. All handles are closed explicitly via the
MuData file manager (``mdata.file.close()`` closes every modality's
backing file) before returning; returned ``ModalityInput`` objects
hold deep copies and stay valid afterwards.

Modality names are the ``MuData.mod`` keys, in file order. A file
with fewer than 2 modalities cannot be paired and a file with more
than 3 exceeds the frozen MVP scope; both raise ``InputError`` with
code ``MM_INPUT_MODALITY_COUNT``. Other failures follow the error
discipline documented in ``anndata_reader`` (stable ``MM_INPUT_*``
codes, offending path in the message, no partial results).
"""

from __future__ import annotations

from pathlib import Path

import mudata  # type: ignore[import-untyped]

from modalitymap.core.types import MAX_MODALITIES, MIN_MODALITIES, InputError, ModalityInput
from modalitymap.io.anndata_reader import (
    _extract_modality_input,
    _suppress_known_upstream_warnings,
    _validate_input_path,
)

__all__ = ["load_h5mu"]


def load_h5mu(path: Path) -> list[ModalityInput]:
    """Load one ``.h5mu`` file as 2-3 read-only modality inputs.

    Modalities are returned in ``MuData.mod`` key order. Each
    modality's ``obs_names``/``obs``/``n_vars`` are copied into memory
    from the backed object and every file handle is closed before this
    function returns. On any failure an :class:`InputError` is raised
    and no partial list is returned.
    """
    validated = _validate_input_path(path, suffix=".h5mu", label="load_h5mu")
    try:
        with _suppress_known_upstream_warnings():
            mdata = mudata.read_h5mu(validated, backed="r")
            try:
                names = list(mdata.mod.keys())
                if len(names) < MIN_MODALITIES:
                    raise InputError(
                        f"load_h5mu: {validated} contains {len(names)} "
                        f"modalit{'y' if len(names) == 1 else 'ies'}; a "
                        f"single-modality file cannot be paired (need "
                        f"{MIN_MODALITIES}-{MAX_MODALITIES})",
                        code="MM_INPUT_MODALITY_COUNT",
                    )
                if len(names) > MAX_MODALITIES:
                    raise InputError(
                        f"load_h5mu: {validated} contains {len(names)} "
                        f"modalities; ModalityMap supports at most "
                        f"{MAX_MODALITIES}",
                        code="MM_INPUT_MODALITY_COUNT",
                    )
                results = [
                    _extract_modality_input(
                        mdata.mod[name], name=name, source_path=str(validated)
                    )
                    for name in names
                ]
            finally:
                mdata.file.close()
    except InputError:
        raise
    except FileNotFoundError as exc:
        raise InputError(
            f"load_h5mu: input file not found: {validated}",
            code="MM_INPUT_FILE_NOT_FOUND",
        ) from exc
    except Exception as exc:
        raise InputError(
            f"load_h5mu: could not read {validated} as backed MuData "
            f"({type(exc).__name__}: {exc})",
            code="MM_INPUT_UNREADABLE",
        ) from exc
    return results
