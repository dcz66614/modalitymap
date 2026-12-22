# Sources and provenance — ModalityMap v1.0.0 (P060)

## Specification provenance

ModalityMap was built to a frozen specification, not reverse-engineered
from the code:

- **Project book** `PROJECT_BOOK.md`, SPEC_VERSION 1.0.0, established
  2026-11-29, status at freeze of the spec `SPEC_FROZEN`. It is the
  product/algorithm authority: scope (§3), identity and pairing
  definitions (§5), report format (§6), acceptance gates Q01–Q10 (§8),
  privacy/licensing (§10), and release definition (§12).
  SHA-256 `c4d69f680e5e3fad22c8a9e03d663227d169fca54b7238ff3c96e62da086c7aa`
  (32,998 bytes; DOCX twin `d00857f7526f6edbc7d3434d679c96389166e388b348fec1ed099561d2cac9e3`).
- **Implementation plan** `IMPLEMENTATION_PLAN.md` (tasks T001–T012,
  command contract §4, test/oracle strategy §8, delivery checklist
  §11). SHA-256
  `a6a62d5f9612a19c45f40bdf006a58705868ce9dd53f84c1188c161dd0317d19`
  (31,163 bytes; DOCX twin `9004edc8ed91dc0d84835631cfca851ebece13114de8af80c47538e08c328c2d`).
- Where the plan and the book conflict, the book wins. Deviations
  during construction were recorded as ADRs in `docs/ADR/`
  (ADR-001 report orphan/diagnostics fields; ADR-002 schema
  amendments and semantic validation) rather than silently editing
  the spec.
- The specification files themselves are archived with the project
  record; they are not part of the source zip. Their hashes above let
  a reviewer confirm exactly which frozen text this release was built
  against.

## Data provenance

All development, test, benchmark, demo and screenshot data is
synthetic: fixed presets MM-A…MM-H and a seeded scenario generator
(seed `20261129`) in `src/modalitymap/synthetic/`, checked against an
independent reference implementation in
`tests/oracle/reference_pairing.py`. No real research data was used,
and none is in the repository, the evidence, or the screenshots.

## Dependency sources

- Runtime/dev dependencies are declared in `pyproject.toml` and pinned
  exactly in `uv.lock` (77 packages, SHA-256
  `a8cfad31a6280147a9bc6d18ddcf7659ccfb162fc3751bfd69d023ed7662a6ce`),
  resolved from PyPI by uv. `uv sync --frozen` reproduces the exact
  set; direct dependencies are anndata, mudata, pandas, numpy, typer,
  streamlit, plotly, jsonschema (runtime) and pytest, hypothesis,
  ruff, mypy, types-jsonschema (dev).
- Per-package versions and licenses: `THIRD_PARTY_NOTICES.md`
  (generated from the lock joined with installed package metadata;
  dependencies are not all MIT).
- Deliberately absent (book §9.1): scvi-tools, PyTorch, Scanpy, GPU
  runtimes. ModalityMap reads observation metadata only and runs no
  model; pydantic appears only as a transitive Streamlit dependency
  and is not imported by project code (dataclasses + JSON Schema
  instead).

## References (as cited in the project book §13, verified 2026-11-29)

1. Ashuach et al., *MultiVI: deep generative model for the integration
   of multimodal data*, Nature Methods (2023),
   https://doi.org/10.1038/s41592-023-01909-9
2. scvi-tools stable MultiVI tutorial,
   https://docs.scvi-tools.org/en/stable/tutorials/notebooks/multimodal/MultiVI_tutorial.html
3. scvi-tools MULTIVI API,
   https://docs.scvi-tools.org/en/stable/api/reference/scvi.model.MULTIVI.html
4. scvi-tools issue #3834, https://github.com/scverse/scvi-tools/issues/3834
5. AnnData `read_h5ad`,
   https://anndata.readthedocs.io/en/stable/generated/anndata.io.read_h5ad.html
6. AnnData usage principles, https://scanpy.scverse.org/en/stable/usage-principles.html
7. MuData API, https://mudata.scverse.org/latest/generated/mudata.MuData.html
8. MuData `read_h5mu`,
   https://mudata.scverse.org/latest/generated/mudata.read_h5mu.html
9. Scanpy issue #4384, https://github.com/scverse/scanpy/issues/4384
   — verified live 2026-12-22: "Multi-column `groupby` crashes on
   non-string observations in dotplot/matrixplot/heatmap" (published
   2026-09-28). Passing several `groupby` keys raised `TypeError`
   when any key was an integer-categorical or plain numeric `.obs`
   column, because the multi-key path joined values with `"_".join`
   and assumed categorical columns; single-key `groupby` handled the
   same columns. It is an example of non-string observation fields
   causing type friction in a downstream tool, not evidence about
   current Scanpy behaviour.
10. Scanpy PR #4385, https://github.com/scverse/scanpy/pull/4385
    — verified live 2026-12-22: the fix for #4384 (values converted
    with `astype(str)`, levels from `np.unique`/`pd.unique` for
    non-categorical columns). Scanpy's release notes list it under
    1.12.6 (2026-11-05): multi-column `groupby` in `dotplot()`,
    `matrixplot()`, `stacked_violin()`, `tracksplot()` and
    `heatmap()` accepts integer-categorical and numeric observation
    columns instead of raising `TypeError`. ModalityMap does not
    repair Scanpy and makes no claim that current Scanpy still has
    this problem.
11. AnnData GitHub, https://github.com/scverse/anndata
12. MuData GitHub, https://github.com/scverse/mudata
13. scvi-tools GitHub, https://github.com/scverse/scvi-tools
14. Scanpy GitHub, https://github.com/scverse/scanpy

These references motivate the preflight problem (identity pairing
before integration) and the backed read-only I/O approach. Citing
MultiVI/scvi-tools does not imply compatibility certification:
ModalityMap does not run, register, or validate any model.

## Prior art added after final review R1 (verified 2026-12-22)

- **Bioconductor MultiAssayExperiment** (Ramos et al., 2017),
  vignettes:
  https://www.bioconductor.org/packages/release/bioc/vignettes/MultiAssayExperiment/inst/doc/MultiAssayExperiment.html
  and
  https://www.bioconductor.org/packages/release/bioc/vignettes/MultiAssayExperiment/inst/doc/QuickStartMultiAssay.html
  MultiAssayExperiment is an R/Bioconductor container for
  multi-omics experiments: an `ExperimentList` of assay datasets, a
  single primary `colData` table (one row per biological unit), and
  a `sampleMap` relating every assay column to exactly one `colData`
  row, which permits missing and replicate observations per assay.
  Its `prepMultiAssay` helper diagnoses common construction
  problems (mismatched names, orphaned assay columns, dropped
  entries) before the object is built, and `upsetSamples` plots
  per-assay sample overlap. Positioning vs ModalityMap:
  MultiAssayExperiment is a container that owns the assay data and
  the unit-level metadata in one `colData`, with identity resolved
  through the declared `sampleMap`. ModalityMap is a Python auditor
  that owns no data: it opens backed `.h5mu`/`.h5ad` files
  read-only, never reads `X`, and cross-checks the per-modality
  `obs_names`/`.obs` tables against each other — membership
  patterns, duplicate identities isolated fail-closed (never
  auto-uniquified or mapped to a primary row), missing identities,
  and declared shared-field dtype/value conflicts — emitting an
  aggregate report before the data enters an integration pipeline.
  The two overlap in purpose (making cross-assay identity structure
  explicit, including overlap summaries) and differ in ecosystem,
  data ownership, and where metadata lives (one `colData` vs
  per-modality `.obs` tables that can disagree). No priority claim
  is made: cross-assay identity bookkeeping long predates this
  project, and MultiAssayExperiment is cited as established prior
  art for it.
