# ModalityMap

Before RNA, ATAC, protein, and other multi-omics data enter an
integration workflow, ModalityMap turns cell-identity pairing, missing
modalities, duplicate IDs, batch coverage, and metadata conflicts into
a reproducible, exportable preflight report — so you can see in advance
which cells would be retained, which would be excluded, and which
identities cannot be matched safely.

> **Status: pre-release.** ModalityMap is validated on synthetic data
> only (fixed presets, generated scenarios, and a deterministic
> oracle). It has not been validated on real research data.

## Install

```bash
uv sync --frozen
```

## Commands

```bash
uv run python -m modalitymap --help
uv run modalitymap --version
```

Inspect one MuData file (2–3 modalities):

```bash
uv run modalitymap inspect sample.h5mu --expectation mosaic --out reports/run-001
```

Inspect 2–3 AnnData files, with `sample_id` scoping the identity:

```bash
uv run modalitymap inspect \
  --modality rna=rna.h5ad \
  --modality atac=atac.h5ad \
  --modality protein=protein.h5ad \
  --expectation fully_paired \
  --scope-key sample_id \
  --out reports/run-002
```

Useful `inspect` options: `--id-source obs_names|obs_columns` (with
repeatable `--id-field` for `obs_columns`), repeatable `--scope-key`,
`--normalization exact|trim`, `--strata-key batch_id`, repeatable
`--shared-field donor_id` (only declared shared fields are compared),
`--run-id TEXT`, and `--include-row-ids` (see Privacy below).
`--out DIR` is required. Modality names (from `--modality` or the
`.h5mu` file's modality keys) must not contain `|` or `->` — report
keys join modality names with those separators, so such names are
rejected up front; rename the modality. Nothing is compared or
stratified by default: the CLI, UI, and the library
`default_run_config()` map no shared fields and no strata unless you
declare them explicitly, even when same-name columns exist in every
modality.

Run a fixed synthetic preset (`MM-A` … `MM-H`):

```bash
uv run modalitymap demo --preset MM-A --out reports/MM-A
uv run modalitymap demo --preset MM-B --seed 20261129 --out reports/MM-B
```

Time the core pipeline on in-memory synthetic tables (prints JSON):

```bash
uv run modalitymap benchmark --cells 10000 --modalities 3 --repeat 20 --seed 20261129
```

Validate an exported report against the `modalitymap.report/v1`
schema:

```bash
uv run modalitymap validate-report reports/run-001/report.json
```

Each `inspect`/`demo` run writes `report.json`,
`pairwise_matrix.csv`, `membership_patterns.csv`,
`batch_coverage.csv`, `metadata_conflicts.csv`, and a static offline
`index.html` into the `--out` directory, and prints a concise summary
(per-modality raw/valid counts, union, intersection,
complete/partial/modality-only, orphan-expected, duplicate keys,
missing rows, metadata conflicts, and the report path).

## Local UI

Launch the single-page Streamlit UI (demo presets, or local
`.h5mu`/`.h5ad` paths opened backed read-only) with:

```bash
uv run streamlit run src/modalitymap/ui/app.py --server.address 127.0.0.1 --server.headless true --browser.gatherUsageStats false
```

The flags bind the server to loopback only and turn Streamlit usage
stats off. The repository's `.streamlit/config.toml` sets the same
values, but Streamlit only picks that file up when launched from the
repository root; the flags make the command safe from any working
directory, so keep them.

## Privacy and limitations

- **Local-only, read-only.** Inputs are opened backed read-only; only
  `obs_names`/`obs` metadata is read, never the expression matrix.
  Nothing is uploaded and there is no telemetry. Source files are
  never modified, and duplicate IDs are reported, never silently made
  unique.
- **Aggregate by default.** The default report contains no raw cell
  IDs or raw metadata values. Row-level `observations.csv` (and
  metadata conflict examples) are written only with the explicit
  `--include-row-ids` opt-in, which prints a privacy warning; keep
  that output directory local and private. Strata group labels are
  aggregate labels and do appear in the default report — the CLI
  warns when `--strata-key` names a sample/donor-like field.
- **Scope.** 2–3 modalities from one `.h5mu` or 2–3 `.h5ad` files.
  Identity matching is typed and exact by default (`trim` optional);
  there is no fuzzy matching and no numeric coercion of IDs.
- **Not a model-registration validation.** This is a structural
  identity/metadata preflight only. It does not certify compatibility
  with MultiVI or any other specific model, tool, or version, and it
  makes no claim about whether a given model supports unpaired data.

## License

MIT.
