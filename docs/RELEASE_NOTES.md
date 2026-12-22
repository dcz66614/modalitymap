# ModalityMap v1.0.0 — release notes

First frozen release of P060 ModalityMap, a local, read-only
multi-omics cell-identity pairing preflight checker. Validated on
synthetic data only (fixed presets MM-A…MM-H, 1,000 generated
scenarios against an independent oracle, deterministic tests); not
validated on real research data. This is a structural
identity/metadata preflight only — not a model-registration
validation, and no claim is made about MultiVI or any other specific
model, tool, or version, including whether any model supports
unpaired data.

## What's in v1.0.0

- **Inputs:** 2–3 modalities from one `.h5mu` file or 2–3 `.h5ad`
  files, opened backed read-only. Only `obs_names`/`obs` metadata is
  read, never the expression matrix; source files are never modified
  (input SHA-256 verified unchanged in tests); duplicate IDs are
  reported, never silently made unique.
- **Identity:** typed composite keys from `obs_names` or obs columns,
  optional same-name scope keys (CLI/UI) or per-modality field mapping
  (core API), `exact` (default) or `trim` normalization. No fuzzy
  matching, no numeric coercion (`"1"` ≠ `1`). Duplicate-ambiguous
  keys fail closed and never enter the pairing sets; missing-like
  values are missing identities. Exact semantics for integers beyond
  2^53, floats/`Decimal`, datetime instants, and nanosecond
  timedeltas.
- **Pairing:** union/intersection, pairwise overlap and directional
  coverage, membership patterns, complete/partial/modality-only
  split, orphan-expected under `fully_paired`, 100% row accounting
  (`unaccounted_rows == 0` asserted every run).
- **Metadata & coverage:** only user-declared shared fields are
  compared (type-family drift, value conflicts, missingness); nothing
  is compared or stratified by default. Batch/sample strata coverage
  per declared stratum, with strata labels disclosed by the
  `privacy.strata_labels_included` flag.
- **Report:** `modalitymap.report/v1` bundle — `report.json`,
  pairwise/membership/batch/conflict CSVs, static offline
  `index.html`; aggregate-only by default, row-level
  `observations.csv` only behind explicit `--include-row-ids`.
  CSV formula injection is neutralized, export is atomic and refuses
  symlinked bundle members, and `validate-report` runs JSON Schema
  plus semantic consistency checks (counts arithmetic, row
  accounting, modality-set and privacy-flag consistency, mandatory
  limitation notice; duplicate JSON keys rejected).
- **CLI:** `inspect`, `demo` (MM-A…MM-H), `benchmark`,
  `validate-report`, `--version`.
- **UI:** single-page Streamlit app (demo presets or local paths,
  views A–E, bundle downloads), loopback-bound with usage stats off;
  user-controlled names are markdown/HTML-escaped in every sink.
- **Evidence:** `evidence/q01_q10_checklist.md` (project-book §8
  gates Q01–Q10 with exact commands and freeze results),
  `evidence/benchmark_10k.json`, `evidence/scenarios_1000_summary.json`.
- **Packaging:** `uv.lock` (77 packages), MIT `LICENSE`,
  `THIRD_PARTY_NOTICES.md` (dependencies are not all MIT),
  `scripts/verify_release.py` building/verifying the source zip,
  manifest and SHA256SUMS.txt under `release/`.

## Freeze gate results

- Tests: **391 passed** (`uv run pytest -q`); ruff clean; mypy clean
  (24 source files).
- Q01: 1,000/1,000 scenarios at exact oracle parity (identity index,
  pairing, metadata audit), aggregate digest
  `feb064a5e56f830ba6b3a151e749e4c1e5821ca85323295113809787b7f77019`.
- Q02: precision = recall = 1.0 for duplicate rows, missing rows,
  identity type-family mismatch, metadata value conflict and family
  drift — within the synthetic truth definition only (book §8.1).
- Q04: 10,000 union identities / 3 modalities / 20 repeats — median
  0.704 s, P95 0.870 s, max 0.875 s against the 3 s gate
  (Linux x86_64, CPython 3.12.3, 4 CPUs; shared VM, loadavg ~2–3).
- Independent review: T011 FAIL (P0=0/P1=2/P2=16/P3=6) → fixes
  FIX-P060-04…09 → T011R PASS (P0=0/P1=0); remaining P2/P3 items are
  the documented limitations below, closed as disclosures at freeze.

## Known limitations

- `WINDOWS_NOT_TESTED` — Linux x86_64 / CPython 3.12.3 only; no
  Windows run has been performed.
- Synthetic-data validation only; no real-data validation, and no
  biological identity claim: the tool checks the identity key you
  declared, it cannot prove two observations are the same cell.
- CLI/UI field mapping is same-name across modalities (scope, identity
  fields, strata, shared fields); per-modality column-name mapping is
  core-API only (worked example in `docs/USER_GUIDE.md`).
- UI identity is `obs_names` + scope columns only; no `obs_columns`
  identity mode in the UI (CLI and core API support it).
- Demo `--seed` is accepted but does not change the fixed presets.
- `np.longdouble`/`np.clongdouble` tokenize at float64 precision;
  exactness is not claimed for extended-precision values. A plain
  `date` is a different identity family from a datetime at midnight.
- `validate-report` is a consistency check, not authenticity (no
  signature; `diagnostics` free text is not parsed) — see
  `docs/ADR/ADR-002-report-schema-amendments.md`.
- Modality names must not contain `|` or `->` (report key
  separators); such names are rejected up front.
- UI screenshots are real captures of the synthetic MM-B preset
  (`evidence/screenshots/`, Playwright + Chromium headless shell at
  freeze); they show demo data only.

## Upgrade / compatibility

First release; no prior version to upgrade from. The report schema
name is `modalitymap.report/v1`; any field change after this release
requires a new schema version (ADR-001/ADR-002 rule).
