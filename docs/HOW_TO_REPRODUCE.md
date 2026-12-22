# How to reproduce — ModalityMap v1.0.0 (P060)

Exact commands, in order, from a fresh checkout or an extracted
`modalitymap-1.0.0-source.zip`. All data is synthetic; no real
research data, no paid services, no network use at runtime (installing
dependencies with uv is the only network step). Expected results are
the T012 freeze results on Linux x86_64, CPython 3.12.3, 4 CPUs
(`docs/ENVIRONMENT.md`); timings vary with machine load, counts and
digests do not.

If `uv` lives in `~/.local/bin` and is not on your `PATH`:

```bash
export PATH="$HOME/.local/bin:$PATH"
```

## 1. Install (locked)

```bash
uv sync --frozen
uv run modalitymap --version
```

Expected: installs 76 packages plus the editable `modalitymap 1.0.0`
project (77 locked packages; the 77th, `colorama`, is Windows-only),
then prints:

```text
modalitymap 1.0.0
```

`uv.lock` SHA-256:
`a8cfad31a6280147a9bc6d18ddcf7659ccfb162fc3751bfd69d023ed7662a6ce`.

## 2. Static checks

```bash
uv run ruff check .
uv run mypy src/modalitymap
```

Expected: `All checks passed!` and
`Success: no issues found in 24 source files`.

## 3. Full test suite

```bash
uv run pytest -q
```

Expected: **391 passed** (exit 0). The suite includes the formal
1,000-scenario oracle-parity gate, CLI/UI end-to-end tests, backed
read-only I/O tests with input-hash checks, and the offline/privacy
socket-block tests. On a contended machine it takes roughly
1.5–3 minutes. Warnings from upstream libraries may be shown; they do
not fail the suite.

## 4. Demo + report validation

```bash
uv run modalitymap demo --preset MM-A --out reports/MM-A
uv run modalitymap validate-report reports/MM-A/report.json
```

Expected demo summary (paths will match your `--out`):

```text
preset: MM-A
run_id: MM-DEMO-MM-A
modalities:
  rna: raw=6 valid=6
  atac: raw=6 valid=6
  protein: raw=6 valid=6
union: 6
intersection: 6
complete: 6
partial_paired: 0
modality_only: 0
orphan_expected: 0
duplicate_ambiguous_keys: 0
missing_identity_rows: 0
metadata_value_conflicts: 0
```

`reports/MM-A/` then contains `report.json`, `pairwise_matrix.csv`,
`membership_patterns.csv`, `batch_coverage.csv`,
`metadata_conflicts.csv`, `index.html` (no `observations.csv` — that
needs `--include-row-ids`), and validation prints:

```text
OK modalitymap.report/v1 run_id=MM-DEMO-MM-A
```

Presets `MM-B`…`MM-H` work the same way. Note: demo `--seed` is
accepted but the presets are fixed tables, so it does not change the
output.

## 5. Inspect your own files (shape of the command)

```bash
uv run modalitymap inspect sample.h5mu --expectation mosaic --out reports/run-001
# or
uv run modalitymap inspect \
  --modality rna=rna.h5ad --modality atac=atac.h5ad \
  --scope-key sample_id --strata-key batch_id \
  --shared-field donor_id --out reports/run-002
```

Inputs are opened backed read-only; only `obs_names`/`obs` metadata
is read. See `docs/USER_GUIDE.md` for every option and the core-API
workaround for per-modality column-name mapping.

## 6. Benchmark (Q04 gate)

```bash
uv run modalitymap benchmark --cells 10000 --modalities 3 --repeat 20 --seed 20261129
```

Expected: one JSON object with exactly the fields `cells`,
`modalities`, `repeat`, `seed`, `median_s`, `p95_s`, `max_s`,
`python_version` and `platform`, with `p95_s` well under the 3 s
gate. The CLI benchmark is a timing check only; it does not emit
table-shape or row-accounting fields.

The rich Q04 evidence record (union identities, raw rows,
intersection, unaccounted rows, `uv.lock` SHA-256, git HEAD and the
3 s budget verdict) comes from the evidence script, same parameters:

```bash
uv run python scripts/benchmark_pairing.py --cells 10000 \
  --modalities 3 --repeat 20 --seed 20261129 \
  --out evidence/benchmark_10k.json
```

Freeze run (`evidence/benchmark_10k.json`): `union_identities`
10,000, 24,449 raw rows, intersection 5,963, unaccounted 0; median
0.747 s, P95 0.794 s, max 0.940 s. Your absolute timings will differ
with hardware/load; the table shape and counts are exact.

## 7. 1,000-scenario evidence (Q01/Q02/Q03/Q09)

```bash
uv run python scripts/generate_scenarios.py --count 1000 --seed 20261129 --out /tmp/mm-scenarios
uv run pytest tests/e2e/test_scenarios_1000.py -q -s
```

Expected: `4 passed`; the printed `EVIDENCE_SUMMARY_JSON` line is the
content of `evidence/scenarios_1000_summary.json` — 1,000/1,000
scenarios at oracle parity, precision = recall = 1.0 on all five
confusion matrices, `unaccounted_rows` 0, aggregate digest
`feb064a5e56f830ba6b3a151e749e4c1e5821ca85323295113809787b7f77019`.
The scenario manifest is byte-identical across runs at the same seed.

## 8. Local UI

```bash
uv run streamlit run src/modalitymap/ui/app.py \
  --server.address 127.0.0.1 --server.headless true \
  --browser.gatherUsageStats false
```

Then open the printed loopback URL, pick a demo preset (default
MM-B), check the pre-run structure inspection (per-modality
`n_obs`/`n_vars`, `obs_names` uniqueness, `.obs` columns/dtypes),
and click **Run preflight**. Expected for MM-B: union 8,
intersection 2 across rna/atac/protein, with views A–E populated.
Keep the flags (loopback bind, usage stats off) from any working
directory.

Browser network evidence (Q07/Q08): `scripts/check_ui_network.py`
drives this UI with Playwright Chromium and asserts every request
host is loopback, writing `evidence/ui_network_requests.json`.
Playwright is not a project dependency; run it from a throwaway
venv as documented in the script header. Freeze-adjacent capture
(2026-12-22): 80 requests, all loopback, 0 external.

## 9. Release bundle build + verify

```bash
uv run python scripts/verify_release.py build
uv run python scripts/verify_release.py verify
sha256sum -c release/SHA256SUMS.txt
```

Expected: `build` writes `release/modalitymap-1.0.0-source.zip`
(every git-tracked file, sorted entries, fixed timestamps),
`release/MANIFEST.json`, `release/source_manifest.csv` and
`release/SHA256SUMS.txt`; `verify` prints
`verify_release: PASS (version 1.0.0, N tracked files, 77 lock
packages in notices)` and `sha256sum -c` reports `OK` for each entry.
Tampering with any bundled file, the manifest, or the zip makes
`verify` exit non-zero naming the mismatch. `release/` is a build
artifact directory (gitignored), not source.

## Gate checklist

`evidence/q01_q10_checklist.md` maps each project-book §8 gate
(Q01–Q10) to its exact command and freeze result, including the
honest scope of the Q07/Q08 offline/privacy checks and the Q10
screenshot status.
