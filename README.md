# ModalityMap

Before RNA, ATAC, protein, and other multi-omics data enter an
integration workflow, ModalityMap turns cell-identity pairing, missing
modalities, duplicate IDs, batch coverage, and metadata conflicts into
a reproducible, exportable preflight report — so you can see in advance
which cells would be retained, which would be excluded, and which
identities cannot be matched safely.

> **Status: v1.0.0, validated on synthetic data only** (fixed presets,
> 1,000 generated scenarios against an independent oracle, 391 tests).
> It has not been validated on real research data. `WINDOWS_NOT_TESTED`
> (Linux x86_64 / CPython 3.12.3 only).
>
> This is a structural identity/metadata preflight only. It is **not**
> a model-registration validation and does not certify compatibility
> with MultiVI or any other specific model, tool, or version, and it
> makes no claim about whether a given model supports unpaired data.

![ModalityMap UI, MM-B demo preset: overview (union 8, intersection 2) and pairwise matrix](evidence/screenshots/ui_mm_b_overview_pairwise.png)

*Real screenshot of the running UI on the synthetic MM-B preset
(Playwright + Chromium headless shell at the T012 freeze); more views
in `evidence/screenshots/`.*

## Install

Requires Python 3.12 (`>=3.12,<3.13`) and uv:

```bash
uv sync --frozen
uv run modalitymap --version   # modalitymap 1.0.0
```

`--frozen` installs exactly the `uv.lock` set (77 packages; licenses
in `THIRD_PARTY_NOTICES.md` — not all MIT). Local CPU only, no
telemetry, no network use at runtime.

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
```

`--seed` is accepted for reproducibility bookkeeping, but the presets
are fixed synthetic tables: changing `--seed` does not change the
demo data or the report.

Time the core pipeline on in-memory synthetic tables (prints JSON):

```bash
uv run modalitymap benchmark --cells 10000 --modalities 3 --repeat 20 --seed 20261129
```

Validate an exported report against the `modalitymap.report/v1`
schema (plus semantic consistency checks):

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
directory, so keep them. After input selection and before **Run
preflight**, the page shows a structure inspection (per-modality
`n_obs`/`n_vars`, `obs_names` uniqueness, `.obs` columns with
dtypes) read through the backed readers without touching `X`.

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
  aggregate labels and do appear in the default report (disclosed by
  `privacy.strata_labels_included`) — the CLI warns when
  `--strata-key` names a sample/donor-like field.
- **Scope.** 2–3 modalities from one `.h5mu` or 2–3 `.h5ad` files.
  Identity matching is typed and exact by default (`trim` optional);
  there is no fuzzy matching and no numeric coercion of IDs (`"1"` ≠
  `1`). Duplicate-ambiguous identities fail closed.
- **Same-name mapping in CLI/UI.** `--scope-key`, `--id-field`,
  `--strata-key` and `--shared-field` each name one column that must
  exist under that same name in every modality. If your modalities
  name the same concept differently (RNA `sample`, ATAC `sample_id`),
  per-modality mapping is available only through the core API
  (`RunConfig` with per-modality `fields_by_modality` /
  `shared_field_map` / `strata_field_map`) — worked example in
  `docs/USER_GUIDE.md`.
- **UI identity.** The UI identity is `obs_names` plus optional
  same-name scope columns; it has no `obs_columns` identity mode.
  Use the CLI (`--id-source obs_columns`) or the core API for
  column-based identities.
- **Typing boundaries.** Integers (including beyond 2^53), floats/
  `Decimal`, datetime instants and nanosecond timedeltas are exact;
  a plain `date` is a different identity family from a datetime at
  midnight; `np.longdouble`/`np.clongdouble` tokenize at float64
  precision, so exactness is not claimed for extended-precision
  values.
- **Not a model-registration validation.** This is a structural
  identity/metadata preflight only. It does not certify compatibility
  with MultiVI or any other specific model, tool, or version, and it
  makes no claim about whether a given model supports unpaired data.
  It also cannot prove two observations are the same biological cell;
  it checks the identity key you declared.

## Documentation and evidence

- `docs/USER_GUIDE.md` — commands, report reading, privacy,
  core-API mapping example, limitations.
- `docs/HOW_TO_REPRODUCE.md` — exact reproduction commands with
  expected outputs/counts.
- `docs/RELEASE_NOTES.md` — v1.0.0 features and known limitations.
- `docs/SOURCES.md` — specification and dependency provenance.
- `docs/ENVIRONMENT.md` — locked environment record.
- `evidence/q01_q10_checklist.md` — project-book §8 gates Q01–Q10
  with exact commands and freeze results;
  `evidence/benchmark_10k.json`,
  `evidence/scenarios_1000_summary.json`.
- Release bundle: `uv run python scripts/verify_release.py build`
  then `... verify` (source zip, manifest, SHA256SUMS.txt under
  `release/`).

## License

MIT (see `LICENSE`). Dependencies keep their own licenses — see
`THIRD_PARTY_NOTICES.md`.
