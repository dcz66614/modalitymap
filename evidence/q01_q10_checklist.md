# P060 ModalityMap — Q01–Q10 formal gate checklist (T010)

Spec: PROJECT_BOOK 1.0.0 §8 (Q01–Q10) + §8.1 interpretation
boundaries; plan §8 test/oracle strategy. Base commit `c170640`
(T009). All data synthetic; seed `20261129` throughout. Numbers below
come from actual runs in this task; the exact commands are recorded
under each gate and in the command log at the end.

Environment for the evidence runs: 4 CPUs, 8,386,322,432 B RAM,
Linux-7.0.0-58-generic-x86_64-with-glibc2.39, CPython 3.12.3,
pandas 3.1.2, `uv.lock` SHA-256
`9ebbf68bb58211d52d86a336726bef9684abfb7dd070c95410749cb40675387f`.
The VM is shared with other factory lines; wall-clock timings below
note the machine load where it matters (Q04).

| Gate | Requirement (book §8) | Evidence (test / script) | Result |
|---|---|---|---|
| Q01 | 1,000 fixed-seed scenarios, identity classification 100% vs independent oracle | `tests/e2e/test_scenarios_1000.py::test_1000_scenarios_full_pipeline_parity`; `evidence/scenarios_1000_summary.json` | PASS — 1,000/1,000 scenarios; identity index, pairing result and metadata audit exactly equal the oracle per scenario; counts/pairwise/patterns/diagnostics equal generator truth; aggregate digest `feb064a5…77019` |
| Q02 | duplicate / missing / mismatch detection precision = recall = 100% (synthetic scope, §8.1) | `tests/e2e/test_scenarios_1000.py::test_confusion_matrix_precision_recall_are_exact`; confusion matrix in `evidence/scenarios_1000_summary.json` | PASS — duplicate rows TP 684/FP 0/FN 0/TN 13,331; missing rows TP 298/FP 0/FN 0/TN 13,717; identity type-family mismatch TP 40/FP 0/FN 0/TN 1,090; metadata value conflict TP 194/FP 0/FN 0/TN 2,806; metadata family drift TP 40/FP 0/FN 0/TN 2,960; precision = recall = 1.0 for all five |
| Q03 | row accounting 100%, `input_rows == classified_rows` | scenario gate (per-scenario report + pairing accounting); CLI E2E report accounting vs preset truth | PASS — `unaccounted_rows == 0` in all 1,000 scenarios (14,015 raw rows) and in every CLI demo/inspect report |
| Q04 | 10,000 union identities, 3 modalities, core P95 ≤ 3 s (20 repeats, I/O excluded) | `scripts/benchmark_pairing.py`; `evidence/benchmark_10k.json` | PASS — formal run exit 0: median 1.732 s, P95 1.979 s, max 2.066 s (nearest-rank P95, 20 repeats; union exactly 10,000, 24,449 raw rows, intersection 5,963, unaccounted 0; loadavg ~0.97 before / 0.56 after). Two earlier attempts under heavy shared-VM contention (loadavg up to 11.4 from other factory lines) exceeded the budget on wall clock (P95 12.787 s and 7.236 s, median 8.102 s / 1.979 s) while CPU time stayed ~1.2 s per core run; see the headroom note below |
| Q05 | `.h5ad` / `.h5mu` backed read-only fixtures pass | `tests/e2e/test_cli_e2e.py::test_inspect_h5mu_mm_b_input_unchanged`, `::test_inspect_three_h5ad_inputs_unchanged[MM-B/MM-F]` (plus T003 `tests/integration/test_io_backed.py`) | PASS — subprocess `inspect` exit 0 on in-test-written `.h5mu` and 3×`.h5ad`; counts match preset truth; MM-F conflicts survive the round trip (batch_id 4 + family drift, donor_id 1 + 1 missingness difference) |
| Q06 | input SHA-256 unchanged | same inspect E2E tests (hash before/after every input file) | PASS — `.h5mu` and all `.h5ad` hashes identical after inspect |
| Q07 | no outbound requests; default report has no raw IDs | `tests/integration/test_offline_privacy.py` (socket creation blocked + attempt log; byte grep of default demo bundle) | PASS — zero socket attempts during pipeline+export and CLI demo; no fixture cell ID (`C001`–`C004`) or donor value (`d1`/`d2`/`d3`/`d9`, whole-token grep) in any exported file; no `observations.csv` by default |
| Q08 | core preflight + report rendering offline | same socket-block tests; UI source AST check from T009 (`tests/unit/test_charts.py::test_ui_sources_are_offline`, referenced not duplicated) | PASS — pipeline, export and CLI demo complete with socket creation raising; exported bundle contains no `http://`/`https://` references |
| Q09 | synthetic type/value conflicts all located | scenario gate metadata truth comparison + confusion matrix; MM-F demo/inspect E2E | PASS — per-field conflict/missingness/type-family counts equal truth in all 1,000 scenarios (286 value conflicts, 80 missingness differences in total); MM-F located exactly |
| Q10 | MM-A…MM-H runnable end-to-end from CLI/UI | `tests/e2e/test_cli_e2e.py::test_demo_preset_end_to_end[MM-A..MM-H]` (subprocess demo + `validate-report`); UI via T009 AppTest (`tests/integration/test_ui_apptest.py`) | PASS (CLI) — all 8 presets exit 0 with report counts/pairwise/patterns equal to preset truth and `validate-report` exit 0. Screenshots: SCREENSHOTS_UNAVAILABLE (no browser in environment; see below) — UI evidence is the T009 AppTest suite, coordinator/T012 to decide |

## Scenario manifest

`scripts/generate_scenarios.py --count 1000 --seed 20261129 --out <dir>`
writes `scenario_manifest.json` (family counts, per-scenario family +
identity configuration + truth counts + `scenario_hash`, aggregate
digest over the scenario hashes). Family counts are exactly the plan
§8.1 split (fully_paired 150, mosaic 200, modality_only 100,
duplicate 120, missing_empty 100, barcode_reused 100, dtype_drift 80,
value_conflict 80, trim_collision 40, mixed_adversarial 30). The
manifest aggregate digest equals the evidence summary digest
(`feb064a5e56f830ba6b3a151e749e4c1e5821ca85323295113809787b7f77019`),
and two runs at the same seed are byte-identical
(`test_generate_scenarios_script_is_deterministic`, plus the formal
1,000-scenario run in the command log).

## Interpretation boundaries (book §8.1, respected)

- Precision/recall 1.0 is within the synthetic definition scope
  only: exact/trim identity truth and injected faults. It is not a
  claim about biological identity matching on real data, and the
  report itself carries the not-model-registration limitation.
- 10,000 means union identities (24,449 raw rows in the benchmark
  tables, ≤ 30,000); generation and I/O are excluded from Q04
  timings, one untimed verification/warm-up run proves the union
  size and row accounting first.
- Known limitations from earlier cards were not re-litigated here:
  `timedelta64` NaT handling, datetime `str()` identity
  canonicalization, >2^53 numeric metadata precision and strata
  group labels remain as recorded in the build state for T011.

## Command log (actual runs, exit codes)

```bash
export PATH="$HOME/.local/bin:$PATH" TMPDIR=~/workspace/p060-establishment/tmp
uv run python scripts/generate_scenarios.py --count 1000 --seed 20261129 --out <tmpdir-a>  # exit 0
uv run python scripts/generate_scenarios.py --count 1000 --seed 20261129 --out <tmpdir-b>  # exit 0
cmp <tmpdir-a>/scenario_manifest.json <tmpdir-b>/scenario_manifest.json  # byte-identical
# manifest SHA-256 31d79e209c30cdc72273cefea99cb2c1ea228b576d854be5c07873cfe3b46648
uv run python scripts/benchmark_pairing.py --cells 10000 --modalities 3 --repeat 20 \
    --seed 20261129 --out evidence/benchmark_10k.json  # exit 0, P95 1.979 s
uv run pytest tests/e2e/test_scenarios_1000.py -q -s  # 4 passed; EVIDENCE_SUMMARY_JSON
#   line captured verbatim into evidence/scenarios_1000_summary.json
uv run pytest tests/e2e tests/integration/test_offline_privacy.py -q  # 20 passed
uv run pytest -q  # 262 passed (see flaky-test note below)
uv run ruff check .  # exit 0
```

Notes on the two non-clean observations, neither in T010-owned files
and neither patched here (defects become FIX cards for the
coordinator):

- Q04 headroom: profiling at 2,000 union identities showed the
  metadata auditor dominating core time (~1.13 s of ~1.49 s under
  load), because `audit_metadata` reads present values via
  `Series.iloc` per identity/field/modality although it already
  materialized `series.tolist()` for the column profile. Caching the
  list values would give the 3 s budget much more headroom on a
  contended machine. Proposed FIX card, not applied: T010 must not
  modify `src/`.
- One full-suite run failed in the pre-existing hypothesis strategy
  `tests/property/test_identity_properties.py::test_production_matches_oracle`
  during example generation: `pd.Categorical(values)` raises
  `ValueError: Categorical categories must be unique` when a drawn
  column contains both `date(2024, 1, 1)` and
  `datetime(2024, 1, 1)` (pandas coerces both to the same Timestamp
  category). The single test passed on immediate rerun and the next
  full run was 262 passed; it is a flaky strategy bug outside T010
  ownership, proposed as a FIX card.

## Screenshots (Q10 visual evidence)

`SCREENSHOTS_UNAVAILABLE`. Checks run in this environment:
`ls -d ~/.cache/ms-playwright` (absent), `which playwright chromium
chromium-browser google-chrome google-chrome-stable` (none found),
`find ~/.cache -maxdepth 4 -type f \( -name chrome -o -name chromium
-o -name headless_shell \)` (no binary; the `chromium-headless` /
`google-chrome-for-testing-headless` cache directories contain only
browser profile/cache data), and no `playwright`/`selenium` package
in the project venv. Per the task card no browser was installed and
no screenshots were faked from static HTML; `docs/screenshots/` was
not created. UI evidence for Q10 is therefore the T009 Streamlit
AppTest suite (`tests/integration/test_ui_apptest.py`, MM-B run state
asserted against preset truth, included in the 262-test full run).
Coordinator/T012 to decide whether to capture real screenshots in an
environment with a browser.
