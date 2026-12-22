"""ModalityMap (P060) — multi-omics cell identity pairing preflight checker.

Local-only, read-only preflight: typed cell-identity pairing, missing
modalities, duplicate IDs, batch coverage, and declared shared-field
metadata conflicts for 2-3 modalities from one ``.h5mu`` file or 2-3
``.h5ad`` files, exported as an aggregate ``modalitymap.report/v1``
bundle. See ``README.md`` and ``docs/USER_GUIDE.md``.
"""

__version__ = "1.0.0"
