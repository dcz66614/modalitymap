# ModalityMap user guide (v1.0.0)

ModalityMap is a local, read-only preflight checker for multi-omics
cell-identity pairing. Before RNA/ATAC/protein (or any 2–3 modalities)
enter an integration workflow, it reports which identities are complete
across modalities, which are partial or modality-only, which rows have
duplicate or missing identities, how coverage breaks down by batch
strata, and where declared shared metadata fields conflict.

It is a structural identity/metadata preflight only. It is **not** a
model-registration validation and does not certify compatibility with
MultiVI or any other specific model, tool, or version; it makes no
claim about whether a given model supports unpaired data. It has been
validated on synthetic data only (fixed presets, 1,000 generated
scenarios, and an independent oracle), not on real research data.

## Install

Requires Python 3.12 (`>=3.12,<3.13`) and
[uv](https://docs.astral.sh/uv/). From the repository root:

```bash
uv sync --frozen
uv run modalitymap --version   # modalitymap 1.0.0
```

`--frozen` installs exactly the versions in `uv.lock` (77 packages;
licenses in `THIRD_PARTY_NOTICES.md` — not all MIT). Everything runs
locally on CPU; there is no telemetry and no network use at runtime.

## The four CLI commands

### `inspect` — check your own files

One MuData file (2–3 modalities inside):

```bash
uv run modalitymap inspect sample.h5mu \
  --expectation mosaic --out reports/run-001
```

Or 2–3 AnnData files, here with `sample_id` scoping the identity so
barcodes reused across samples do not collide:

```bash
uv run modalitymap inspect \
  --modality rna=rna.h5ad \
  --modality atac=atac.h5ad \
  --modality protein=protein.h5ad \
  --expectation fully_paired \
  --scope-key sample_id \
  --strata-key batch_id \
  --shared-field donor_id \
  --out reports/run-002
```

Options:

- `--out DIR` (required): report bundle directory, created if needed.
- `--expectation mosaic|fully_paired` (default `mosaic`): interpretation
  only. `fully_paired` flags non-complete identities as
  orphan-expected; `mosaic` treats them as legitimate members. It never
  changes the data or the counts.
- `--id-source obs_names|obs_columns` (default `obs_names`): where the
  identity comes from. With `obs_columns`, repeat `--id-field COLUMN`
  for each identity component (use the literal field name `obs_names`
  to include the obs names as one component).
- `--scope-key COLUMN` (repeatable): extra obs column(s) added to the
  identity key of **every** modality, e.g. `sample_id`. Batch is never
  added unless you name it here.
- `--normalization exact|trim` (default `exact`): `trim` strips
  leading/trailing whitespace from identity strings. No case folding,
  no fuzzy matching, and no numeric coercion is ever applied: the
  string `"1"` and the integer `1` are different identities.
- `--strata-key COLUMN`: one coverage stratum field for every
  modality, e.g. `batch_id`. Strata group labels are aggregate labels
  and appear in the default report (the report's
  `privacy.strata_labels_included` flag says so); the CLI warns when
  the field name looks sample/donor-like.
- `--shared-field COLUMN` (repeatable): metadata field compared across
  modalities. Only declared fields are compared — nothing is compared
  or stratified by default, even when same-name columns exist in every
  modality, because same name does not imply same semantics.
- `--include-row-ids`: also write row-level `observations.csv` and
  metadata conflict example values. Prints a privacy warning; keep
  that output directory local and private.
- `--run-id TEXT`: deterministic run identifier stored in the report.

Modality names (from `--modality` or the `.h5mu` file's modality keys)
must not contain `|` or `->`: report keys join modality names with
those separators, so such names are rejected up front with a clear
error. Rename the modality.

### `demo` — fixed synthetic presets

```bash
uv run modalitymap demo --preset MM-A --out reports/MM-A
```

Presets `MM-A`…`MM-H` plant one scenario each: fully paired, mosaic,
barcode reuse across samples, duplicates, missing identities, metadata
drift/conflicts, modality-specific batch labels, and trim collisions.
Selecting a preset uses its own planted configuration.

`--seed` is accepted for reproducibility bookkeeping but the presets
are fixed synthetic tables: **changing `--seed` does not change the
demo data or the report** (the seed is recorded, the tables are
fixed). The seed does affect `benchmark` and the scenario generator,
where tables are generated from it.

### `benchmark` — core timing

```bash
uv run modalitymap benchmark --cells 10000 --modalities 3 --repeat 20 --seed 20261129
```

Generates in-memory synthetic tables with the given union size and
times identity + pairing + metadata + coverage (generation and I/O
excluded), printing JSON with median/P95/max. The formal gate is
10,000 union identities, 3 modalities, 20 repeats, P95 ≤ 3 s; see
`evidence/benchmark_10k.json` and `evidence/q01_q10_checklist.md`.

### `validate-report` — check an exported report

```bash
uv run modalitymap validate-report reports/run-001/report.json
# OK modalitymap.report/v1 run_id=...
```

Validates against the `modalitymap.report/v1` JSON Schema
(`schemas/modalitymap.report.v1.schema.json`) plus a semantic
consistency layer: counts arithmetic, row accounting, modality-set
consistency, privacy-flag consistency, and presence of the mandatory
preflight-only limitation notice. Duplicate JSON keys are rejected.
It is a consistency check, not an authenticity check — reports carry
no signature, and `diagnostics` free text is required to be present
but is not parsed (see `docs/ADR/ADR-002-report-schema-amendments.md`).

## What a run writes

Each `inspect`/`demo` run writes into `--out`:

| File | Contents |
|---|---|
| `report.json` | Full `modalitymap.report/v1` report (aggregate by default) |
| `pairwise_matrix.csv` | Pairwise shared-identity counts and directional coverage |
| `membership_patterns.csv` | Identity counts per modality-membership pattern |
| `batch_coverage.csv` | Per-stratum coverage (empty of rows if no strata declared) |
| `metadata_conflicts.csv` | Declared shared-field type/value conflict summary |
| `index.html` | Static offline summary page (no external references) |
| `observations.csv` | Row-level identities — **only** with `--include-row-ids` |

The console summary prints per-modality raw/valid counts, union,
intersection, complete/partial/modality-only, orphan-expected,
duplicate keys, missing rows, metadata conflicts, any diagnostics
(including the identity-scope warning when duplicate identities appear
without a scope key), and the report path.

Reading the numbers:

- **raw** rows are input observations; **valid** identities exclude
  duplicate-ambiguous keys (fail-closed: a duplicated identity never
  enters the pairing sets) and missing-identity rows. Every input row
  is accounted for: `input_rows == classified_rows`,
  `unaccounted_rows == 0`.
- **union** counts distinct valid identities in any modality;
  **intersection** counts identities valid in all modalities;
  **complete / partial / modality-only** split the union by how many
  modalities each identity is valid in.
- **orphan-expected** is non-zero only under `--expectation
  fully_paired`: identities that would be dropped by an
  intersection-only workflow.

## Local UI

```bash
uv run streamlit run src/modalitymap/ui/app.py \
  --server.address 127.0.0.1 --server.headless true \
  --browser.gatherUsageStats false
```

Keep the flags: they bind the server to loopback only and turn
Streamlit usage stats off from any working directory (the repo's
`.streamlit/config.toml` sets the same values but is only picked up
when launched from the repository root).

The single page offers demo presets or local `.h5mu`/`.h5ad` paths
(opened backed read-only, nothing copied or uploaded), the same
expectation/normalization/scope/strata/shared-field configuration,
views A–E (pairwise matrix, membership patterns, batch coverage,
anomalies, retention preview), the limitations notice, and downloads
of the same export bundle the CLI writes. Row-level export is off by
default behind an explicit checkbox with a privacy warning.

Before you click **Run preflight**, the page shows a structure
inspection of the selected input: per-modality `n_obs`, `n_vars`
(shape metadata only; `X` is never read), `obs_names` unique count
with duplicate presence flagged, and every `.obs` column with its
dtype. It refreshes when the selected preset or file paths change;
no preflight computation happens until Run is clicked.

UI limitation: the UI identity is always `obs_names` plus optional
same-name scope columns. It has **no `obs_columns` identity mode** —
if your identity lives in obs columns, use the CLI
(`--id-source obs_columns --id-field ...`) or the core API below.

## Privacy defaults

- Inputs are opened backed read-only; only `obs_names`/`obs` metadata
  is read, never the expression matrix. Source files are never
  modified, and duplicate IDs are reported, never silently made
  unique.
- The default report contains no raw cell IDs and no raw metadata
  values. Strata group labels (the declared strata values) are the one
  exception: they are aggregate labels, they appear by design, and
  `privacy.strata_labels_included` discloses them. Do not use a
  sensitive field as the strata key if its labels must not be shared.
- Row-level output requires the explicit `--include-row-ids` opt-in
  (CLI) or checkbox (UI).
- No uploads, no telemetry, no external requests in the core/CLI/
  export path; the exported `index.html` has no external references.

## Configuration surface: same-name CLI/UI, per-modality core API

The CLI and UI apply one field name to every modality: `--scope-key`,
`--id-field`, `--strata-key` and `--shared-field` each name a column
that must exist under that same name in all modalities. If your
modalities use different column names for the same concept (RNA
`sample`, ATAC `sample_id`), the CLI/UI cannot express the mapping —
use the core API, where identity fields, shared fields and strata are
mapped per modality:

```python
from pathlib import Path

from modalitymap.core.coverage import compute_batch_coverage
from modalitymap.core.identity import build_identity_keys
from modalitymap.core.metadata import audit_metadata
from modalitymap.core.pairing import analyze_pairing
from modalitymap.core.types import (
    Expectation,
    IdentityConfig,
    IdentitySource,
    Normalization,
    RunConfig,
)
from modalitymap.io import load_h5ad_inputs  # or load_h5mu(Path("sample.h5mu"))
from modalitymap.report import build_report, export_report

inputs = load_h5ad_inputs({"rna": Path("rna.h5ad"), "atac": Path("atac.h5ad")})
config = RunConfig(
    modalities=("rna", "atac"),
    identity=IdentityConfig(
        source=IdentitySource.OBS_NAMES,
        # scope column name differs per modality:
        fields_by_modality={"rna": ["sample", "obs_names"],
                            "atac": ["sample_id", "obs_names"]},
        normalization=Normalization.EXACT,
        expectation=Expectation.MOSAIC,
    ),
    # logical field -> concrete column per modality:
    shared_field_map={"donor": {"rna": "donor", "atac": "donor_id"}},
    strata_field_map={"batch": {"rna": "batch", "atac": "batch_id"}},
    run_id="mapped-example",
)
index = build_identity_keys(inputs, config.identity)
pairing = analyze_pairing(index)
report = build_report(
    pairing,
    audit_metadata(inputs, index, config.shared_field_map),
    compute_batch_coverage(inputs, index, pairing, config.strata_field_map),
    index,
    config,
)
export_report(report, Path("reports/mapped"), identity_index=index)
```

The same per-modality shape covers `obs_columns` identities with
different component columns per modality
(`source=IdentitySource.OBS_COLUMNS` and per-modality field lists).

## Identity typing notes

Identities are typed: values pair only within their type family, with
exact semantics inside it — integers exactly (including beyond 2^53),
floats/`Decimal` by exact value (`Decimal("0.1")` ≠ float `0.1`),
datetimes by instant (timezone offsets honoured), timedeltas by exact
nanosecond duration, bytes distinct from strings. Two deliberate
boundaries:

- A plain `date` is **not** the same identity as a datetime at
  midnight; they are different typed families by design.
- `np.longdouble` / `np.clongdouble` values are tokenized at float64
  precision: two extended-precision values that differ only beyond
  float64 precision will pair (identity) and show no metadata
  conflict. Exactness is not claimed for these types. (Extended-
  precision obs columns are not a realistic `.h5ad` shape, but the
  boundary is stated rather than silent.)

Missing-like values (null/NaN/NaT/Decimal NaN) are missing identities,
never a pairable key.

## Limitations

- 2–3 modalities, from one `.h5mu` or 2–3 `.h5ad` files. No other
  formats, no expression-matrix reading, no model execution.
- Validated on synthetic data only; not validated on real research
  data. Precision/recall figures in the evidence are within the
  synthetic truth definition (exact/trim identity, injected faults),
  not biological matching accuracy. ModalityMap verifies that the
  identity key you declared is consistent; it cannot prove two
  observations are the same biological cell.
- `WINDOWS_NOT_TESTED`: developed and tested on Linux x86_64,
  CPython 3.12.3. No Windows run has been performed.
- Demo `--seed` does not change the fixed presets (see above).
- UI has no `obs_columns` identity mode; CLI/UI field mapping is
  same-name only (core API workaround above).
- `np.longdouble`/`np.clongdouble` tokenize at float64 precision
  (above).

See also: `README.md`, `docs/HOW_TO_REPRODUCE.md`,
`docs/RELEASE_NOTES.md`, `evidence/q01_q10_checklist.md`.
