"""Read-only AnnData / MuData input adapters (P060, T003).

Both loaders open their files in backed read-only mode, copy out only
``obs_names``/``obs``/``n_vars`` metadata, close every file handle
before returning, and raise ``InputError`` with stable ``MM_INPUT_*``
codes on any failure (see ``anndata_reader`` for the code list).
"""

from modalitymap.io.anndata_reader import load_h5ad_inputs
from modalitymap.io.mudata_reader import load_h5mu

__all__ = ["load_h5ad_inputs", "load_h5mu"]
