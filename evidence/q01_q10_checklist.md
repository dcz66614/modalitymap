# P060 ModalityMap — Q01–Q10 gate checklist (T012 freeze, v1.0.0)

Spec: PROJECT_BOOK 1.0.0 §8 (Q01–Q10) + §8.1 interpretation
boundaries; IMPLEMENTATION_PLAN §8 test/oracle strategy, §11 release
checklist. Code base: HEAD `1a06759` (FIX-P060-09) plus the T012
freeze commit that contains this file (docs/packaging/evidence only;
no business-logic change). All data synthetic; seed `20261129`
throughout. Every number below is from an actual freeze run recorded
in the command log; nothing is carried over from earlier cards.

Environment: Linux-7.0.0-58-generic-x86_64-with-glibc2.39, 4 CPUs,
8,386,322,432 B RAM, CPython 3.12.3, pandas 3.1.2, modalitymap
1.0.0, `uv.lock` SHA-256
`a8cfad31a6280147a9bc6d18ddcf7659ccfb162fc3751bfd69d023ed7662a6ce`
(77 packages). Shared VM; benchmark loadavg ~2–3 noted at Q04.
`WINDOWS_NOT_TESTED`.

| Gate | Requirement (book §8) | Exact command | Freeze result |
|---|---|---|---|
| Q01 | 1,000 fixed-seed scenarios, identity classification 100% vs independent oracle | `uv run pytest tests/e2e/test_scenarios_1000.py -q -s` | PASS — 4 passed; 1,000/1,000 scenarios, identity index + pairing result + metadata audit exactly equal the oracle per scenario, counts/pairwise/patterns/diagnostics equal generator truth, aggregate digest `feb064a5e56f830ba6b3a151e749e4c1e5821ca85323295113809787b7f77019` (`evidence/scenarios_1000_summary.json`) |
| Q02 | duplicate / missing / mismatch detection precision = recall = 100% (synthetic scope, §8.1) | same run (`test_confusion_matrix_precision_recall_are_exact`) | PASS — duplicate rows TP 684/FP 0/FN 0/TN 13,331; missing rows TP 298/FP 0/FN 0/TN 13,717; identity type-family mismatch TP 40/FP 0/FN 0/TN 1,090; metadata value conflict TP 194/FP 0/FN 0/TN 2,806; metadata family drift TP 40/FP 0/FN 0/TN 2,960; precision = recall = 1.0 for all five |
| Q03 | row accounting 100%, `input_rows == classified_rows` | same scenario run + full suite `uv run pytest -q` | PASS — `unaccounted_rows == 0` in all 1,000 scenarios (14,015 raw rows), in the 10k benchmark (24,449 rows), and in every CLI demo/inspect report in the suite |
| Q04 | 10,000 union identities, 3 modalities, core P95 ≤ 3 s (20 repeats, I/O excluded) | `uv run python scripts/benchmark_pairing.py --cells 10000 --modalities 3 --repeat 20 --seed 20261129 --out evidence/benchmark_10k.json` | PASS — exit 0; median 0.704 s, P95 0.870 s, max 0.875 s (nearest-rank P95; union exactly 10,000, 24,449 raw rows, intersection 5,963, unaccounted 0; git_head 8decec3 recorded in evidence/benchmark_10k.json) |
| Q05 | `.h5ad` / `.h5mu` backed read-only fixtures pass | `uv run pytest tests/integration/test_io_backed.py tests/e2e/test_cli_e2e.py -q` (in full suite) | PASS — backed `read_h5ad`/`read_h5mu(backed="r")` fixtures, X not materialized (backed dataset checks), subprocess `inspect` exit 0 on written `.h5mu` and 3×`.h5ad`, counts match preset truth |
| Q06 | input SHA-256 unchanged | same tests (hash before/after every input file) | PASS — `.h5mu` and all `.h5ad` input hashes identical after inspect; handles closed (overwrite/delete after load) |
| Q07 | no outbound requests; default report has no raw IDs | `uv run pytest tests/integration/test_offline_privacy.py -q` (in full suite); FIX-R1: `scripts/check_ui_network.py` (Playwright, throwaway venv) | PASS within stated scope — socket-block/redaction tests plus FIX-R1 browser capture: 80 requests, all loopback, 0 external, 1 loopback websocket (`evidence/ui_network_requests.json`); see honest-scope note below |
| Q08 | core preflight + report rendering offline | same socket-block tests + `tests/unit/test_charts.py::test_ui_sources_are_offline`; FIX-R1: `scripts/check_ui_network.py` | PASS within stated scope — as Q07; the capture exercised page load, pre-run structure inspection, Run preflight (MM-B) and tabs B/D in a real browser with zero external requests; see honest-scope note below |
| Q09 | synthetic type/value conflicts all located | scenario run (metadata truth comparison) + MM-F demo/inspect E2E | PASS — per-field conflict/missingness/type-family counts equal truth in all 1,000 scenarios (286 value conflicts, 80 missingness differences); MM-F located exactly |
| Q10 | MM-A…MM-H runnable end-to-end from CLI/UI | `uv run pytest tests/e2e/test_cli_e2e.py tests/integration/test_ui_apptest.py -q` (in full suite); screenshots in `evidence/screenshots/` | PASS (CLI+UI tests) — all 8 presets exit 0 via subprocess demo + `validate-report`, counts/pairwise/patterns equal preset truth; UI AppTest MM-B run matches preset truth. FIX-R1: AppTest now runs all 8 presets MM-A…MM-H through the UI, headline counts (union/intersection/complete/partial/modality-only/duplicates/missing/raw) equal preset truth per preset. Screenshots: 3 real UI captures (below) |

## Honest scope: Q07 / Q08 (book wording vs what was tested)

Book §8 words Q07 as "运行无外发请求；默认报告无原始 ID" verified by
"网络监测 + 导出检查", and Q08 as "核心预检与报告渲染无外部请求"
verified by "网络隔离 smoke test". What was actually tested at
freeze, precisely:

- **In-process socket block, not OS-level network monitoring.** The
  tests monkeypatch `socket.socket` and `socket.create_connection`
  to record-and-raise, then run (a) the full core pipeline + export
  and (b) the CLI `demo` command in-process. Result: zero socket
  attempts, loopback included, and both complete successfully. This
  proves the core/CLI/export code paths attempt no socket creation;
  it is not a packet capture, does not observe subprocesses or native
  extensions below the Python socket API, and does not monitor a
  browser.
- **Default-bundle redaction check on a synthetic fixture.** The
  default demo bundle (no `--include-row-ids`) is grepped
  byte-for-byte for every fixture raw cell ID (`C001`–`C004`) and
  donor value (`d1`/`d2`/`d3`/`d9`, whole-token); none appears in any
  exported file and `observations.csv` does not exist. This checks
  the default aggregate bundle for that fixture; strata group labels
  are aggregate labels that appear by design when a strata key is
  declared (disclosed by `privacy.strata_labels_included`), and
  row-level output behind `--include-row-ids` contains IDs by
  explicit opt-in.
- **UI offline evidence at freeze was source-level + AppTest, not a
  monitored browser session.** `test_ui_sources_are_offline`
  AST-checks `ui/` for external URLs and network imports; the
  documented launch command binds `127.0.0.1` with usage stats off,
  and user-controlled names are markdown/HTML-escaped so a hostile
  modality name cannot trigger an external image/link request
  (regression-tested). Streamlit's own loopback server traffic is
  local by construction and was not packet-monitored.
- **FIX-R1 addendum (2026-12-22): monitored browser session added.**
  `scripts/check_ui_network.py` launches the real Streamlit UI on
  `127.0.0.1` (usage stats off, `.streamlit/config.toml` agrees) and
  drives it with Playwright 1.66.1 / Chromium headless shell
  161.0.8219.4 from a throwaway venv (not a project dependency),
  recording every `page.on("request")` and websocket. Exercised:
  page load with demo preset MM-B, pre-run structure inspection
  render, **Run preflight** click with overview render, tabs B and
  D. Result (`evidence/ui_network_requests.json`, full URL list,
  timestamp and git HEAD inside): 80 requests, all 80 loopback
  (Streamlit static assets including fonts are served from
  loopback), 0 external, 1 websocket to
  `ws://127.0.0.1:<port>/_stcore/stream`. Scope limits: one browser,
  one preset flow, demo data; local-file mode and download clicks
  were not exercised in the browser, and this is request-level
  capture, not OS packet monitoring. The socket-monkeypatch and AST
  evidence above remains the core/CLI/export proof.

Within that scope Q07/Q08 pass; no stronger network claim is made.

## Honest scope: Q10 screenshots (book §12)

Real screenshots were captured at freeze — no mock/static-HTML
substitute. Method: Playwright 1.66.1 in a throwaway venv (not a
project dependency; `uv.lock` unchanged) driving Chromium headless
shell 161.0.8219.4 against the actual Streamlit app on
`127.0.0.1:8765` (documented loopback flags), demo preset MM-B,
**Run preflight** clicked in the browser. The overview shows union 8,
intersection 2, raw 5/5/5, row accounting 15/15 — matching preset
truth. Captures (1440×1000 viewport):

- `evidence/screenshots/ui_mm_b_overview_pairwise.png` — overview +
  tab A pairwise matrix
- `evidence/screenshots/ui_mm_b_membership_patterns.png` — tab B
  membership patterns
- `evidence/screenshots/ui_mm_b_anomalies.png` — tab D anomalies

Install note, for reproducibility: `playwright install
chromium-headless-shell` failed 5 download attempts through this
VM's egress proxy (`Download failed: server closed connection` at
~90% of 131.6 MiB); the identical pinned zip was then fetched with
`curl -L -C -` from the same Playwright CDN URL (138,014,538 bytes,
zip integrity verified) and unpacked into the Playwright browser
cache, after which launch + capture worked without sudo or system
packages. The screenshots are synthetic-preset data only.

## Scenario manifest

`uv run python scripts/generate_scenarios.py --count 1000 --seed
20261129 --out <dir>` writes `scenario_manifest.json` (family counts
exactly the plan §8.1 split: fully_paired 150, mosaic 200,
modality_only 100, duplicate 120, missing_empty 100,
barcode_reused 100, dtype_drift 80, value_conflict 80,
trim_collision 40, mixed_adversarial 30). Its aggregate digest equals
the evidence summary digest above, and two runs at the same seed are
byte-identical (asserted in the suite).

## Interpretation boundaries (book §8.1, respected)

- Precision/recall 1.0 is within the synthetic definition scope only:
  exact/trim identity truth and injected faults. It is not a claim
  about biological identity matching on real data, and every report
  carries the not-model-registration limitation notice.
- 10,000 means union identities (24,449 raw rows in the benchmark
  tables, ≤ 30,000); generation and I/O are excluded from Q04
  timings; one untimed warm-up/verification run proves union size and
  row accounting first.
- Known typing boundaries are disclosed, not hidden:
  `np.longdouble`/`np.clongdouble` tokenize at float64 precision; a
  plain `date` differs from a datetime at midnight; CLI/UI mapping is
  same-name only (core API maps per modality); the UI has no
  `obs_columns` identity mode; demo `--seed` does not change the
  fixed presets. See `docs/USER_GUIDE.md` / `docs/RELEASE_NOTES.md`.

## Freeze command log (actual runs, exit codes)

```bash
export PATH="$HOME/.local/bin:$PATH" TMPDIR=~/workspace/p060-establishment/tmp
uv lock            # exit 0; only modalitymap 0.1.0 -> 1.0.0 changed
uv sync --frozen   # exit 0; modalitymap 1.0.0 installed
uv run modalitymap --version   # modalitymap 1.0.0
uv run python scripts/benchmark_pairing.py --cells 10000 --modalities 3 \
    --repeat 20 --seed 20261129 --out evidence/benchmark_10k.json
                   # exit 0; median 0.704 s, P95 0.870 s, max 0.875 s
uv run pytest tests/e2e/test_scenarios_1000.py -q -s
                   # 4 passed; EVIDENCE_SUMMARY_JSON captured verbatim
                   # (pretty-printed) into evidence/scenarios_1000_summary.json
uv run modalitymap demo --preset MM-A --out <tmp>/demo-MM-A   # exit 0, union 6/6
uv run modalitymap validate-report <tmp>/demo-MM-A/report.json
                   # exit 0; OK modalitymap.report/v1 run_id=MM-DEMO-MM-A
uv run ruff check .            # exit 0; All checks passed!
uv run mypy src/modalitymap    # exit 0; Success, 24 source files
uv run pytest -q               # exit 0; 391 passed (coordinator re-run at R1 fix-round freeze)
uv run python scripts/verify_release.py build    # exit 0 (see release/)
uv run python scripts/verify_release.py verify   # exit 0; PASS
sha256sum -c release/SHA256SUMS.txt                 # exit 0; all OK
```
