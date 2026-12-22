"""Read-only AnnData (.h5ad) adapter (P060, T003).

S0 contract (project book section 0, plan section 1.2): each file is
opened with ``anndata.read_h5ad(path, backed="r")`` and only
``obs_names``, ``obs`` and ``n_vars`` (shape metadata) are extracted.
``X`` is never accessed -- not its values, not its type -- so the
expression matrix stays an on-disk reference (verified on anndata
0.13.5: backed ``X`` is an ``h5py.Dataset`` / sparse dataset proxy,
``AnnData.isbacked`` is True, and a 2500x5000 float32 matrix loads
with a tracemalloc peak under 1 MB; see
``tests/integration/test_io_backed.py``). The backed file handle is
closed explicitly before returning, and the returned
:class:`~modalitymap.core.types.ModalityInput` carries a deep copy of
``obs`` plus a plain list of ``obs_names`` values, so it stays valid
after the handle is gone. ``obs_names`` are returned verbatim:
duplicates are preserved, ``obs_names_make_unique`` is never called,
and nothing is ever written back to the input file.

Error discipline: every failure raises
:class:`~modalitymap.core.types.InputError` with a stable code and the
offending modality/path in the message, and no partial result list is
returned. IO-specific codes (all prefixed ``MM_INPUT_``):

* ``MM_INPUT_MODALITY_COUNT`` -- not 2-3 modalities.
* ``MM_INPUT_MODALITY_NAME`` -- empty/non-string modality name (same
  code as ``ModalityInput`` validation in ``core.types``).
* ``MM_INPUT_FILE_NOT_FOUND`` -- path does not exist.
* ``MM_INPUT_NOT_A_FILE`` -- path exists but is not a regular file.
* ``MM_INPUT_BAD_EXTENSION`` -- suffix is not ``.h5ad`` (or ``.h5mu``
  for the MuData adapter).
* ``MM_INPUT_UNREADABLE`` -- the file could not be opened/parsed as
  HDF5 AnnData (corrupt, not HDF5, truncated, permission error, ...).
* ``MM_INPUT_NOT_BACKED`` -- the reader did not return a backed
  object, so the no-X-materialization invariant cannot be honored.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

import anndata as ad

from modalitymap.core.types import MAX_MODALITIES, MIN_MODALITIES, InputError, ModalityInput

if TYPE_CHECKING:
    from anndata import AnnData

__all__ = ["load_h5ad_inputs"]

#: Known upstream warnings emitted by anndata/mudata (and pandas via
#: mudata) during backed reads, matched by exact category + message
#: pattern (T011 P3-04). Each is noise for this product: duplicate
#: obs_names are a finding we report, never something to "fix" with
#: ``obs_names_make_unique``; the mudata ``.update()``/join notices
#: concern global obs/var pulling we never use. Anything not listed
#: here still propagates -- this is not a blanket suppression.
_KNOWN_UPSTREAM_WARNINGS: tuple[tuple[type[Warning], str], ...] = (
    (
        UserWarning,
        r"Observation names are not unique\. To make them unique, "
        r"call `\.obs_names_make_unique`\.",
    ),
    (
        FutureWarning,
        r"From 0\.4 \.update\(\) will not pull obs/var columns from "
        r"individual modalities by default anymore\.",
    ),
    (
        UserWarning,
        r"Cannot join columns with the same name because var_names "
        r"are intersecting\.",
    ),
    (
        # pandas.errors.Pandas4Warning (a DeprecationWarning) raised
        # from mudata's internal DataFrame.drop call.
        DeprecationWarning,
        r"The inplace keyword in DataFrame\.drop is deprecated",
    ),
)


@contextmanager
def _suppress_known_upstream_warnings() -> Iterator[None]:
    """Ignore only the known upstream warnings above, scoped to a read."""
    with warnings.catch_warnings():
        for category, message in _KNOWN_UPSTREAM_WARNINGS:
            warnings.filterwarnings("ignore", message=message, category=category)
        yield


def _validate_modality_names(names: list[str], *, source: str) -> None:
    if not MIN_MODALITIES <= len(names) <= MAX_MODALITIES:
        raise InputError(
            f"{source}: expected {MIN_MODALITIES}-{MAX_MODALITIES} modalities, "
            f"got {len(names)}",
            code="MM_INPUT_MODALITY_COUNT",
        )
    for name in names:
        if not isinstance(name, str) or not name:
            raise InputError(
                f"{source}: modality names must be non-empty strings, got {name!r}",
                code="MM_INPUT_MODALITY_NAME",
            )


def _validate_input_path(raw_path: Path | str, *, suffix: str, label: str) -> Path:
    path = Path(raw_path)
    if not path.exists():
        raise InputError(
            f"{label}: input file not found: {path}",
            code="MM_INPUT_FILE_NOT_FOUND",
        )
    if not path.is_file():
        raise InputError(
            f"{label}: input path is not a regular file: {path}",
            code="MM_INPUT_NOT_A_FILE",
        )
    if path.suffix.lower() != suffix:
        raise InputError(
            f"{label}: expected a {suffix} file, got: {path}",
            code="MM_INPUT_BAD_EXTENSION",
        )
    return path


def _extract_modality_input(adata: AnnData, *, name: str, source_path: str) -> ModalityInput:
    """Copy obs metadata out of a backed AnnData; never touches ``X``."""
    if not adata.isbacked:
        raise InputError(
            f"modality {name!r}: reader did not return a backed object for "
            f"{source_path}; refusing to risk materializing X",
            code="MM_INPUT_NOT_BACKED",
        )
    return ModalityInput(
        name=name,
        source_path=source_path,
        obs_names=list(adata.obs_names),
        obs=adata.obs.copy(deep=True),
        n_vars=int(adata.n_vars),
    )


def _read_one_h5ad(name: str, raw_path: Path | str) -> ModalityInput:
    path = _validate_input_path(raw_path, suffix=".h5ad", label=f"modality {name!r}")
    try:
        with _suppress_known_upstream_warnings():
            adata = ad.read_h5ad(path, backed="r")
            try:
                result = _extract_modality_input(
                    adata, name=name, source_path=str(path)
                )
            finally:
                adata.file.close()
    except InputError:
        raise
    except FileNotFoundError as exc:
        raise InputError(
            f"modality {name!r}: input file not found: {path}",
            code="MM_INPUT_FILE_NOT_FOUND",
        ) from exc
    except Exception as exc:
        raise InputError(
            f"modality {name!r}: could not read {path} as backed AnnData "
            f"({type(exc).__name__}: {exc})",
            code="MM_INPUT_UNREADABLE",
        ) from exc
    return result


def load_h5ad_inputs(paths_by_modality: Mapping[str, Path]) -> list[ModalityInput]:
    """Load 2-3 ``.h5ad`` files as read-only modality inputs.

    ``paths_by_modality`` maps each modality name to its file; the
    returned list preserves the mapping's order. Each file is opened
    backed read-only, its ``obs_names``/``obs``/``n_vars`` are copied
    into memory, and the file handle is closed before this function
    returns. On any failure an :class:`InputError` is raised and no
    partial list is returned.
    """
    names = list(paths_by_modality)
    _validate_modality_names(names, source="load_h5ad_inputs")
    return [_read_one_h5ad(name, paths_by_modality[name]) for name in names]
