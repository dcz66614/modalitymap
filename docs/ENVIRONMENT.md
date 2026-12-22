# P060 ModalityMap — Environment inventory

Recorded by the T001 construction worker on 2026-12-21 (GMT), following
IMPLEMENTATION_PLAN.md §1.1 and PROJECT_BOOK.md §9, and refreshed at the
T012 v1.0.0 freeze (2026-12-22). This file is the reproducibility
record for the locked environment; later tasks must not upgrade major
versions without approval (book §9.2). Sections labelled T001 are the
historical inventory; the freeze state is summarised first.

## Freeze state (T012, v1.0.0)

- Package version `1.0.0` (`pyproject.toml` == `modalitymap.__version__`);
  report schema `modalitymap.report/v1`.
- `uv.lock`: 77 packages, 170,046 bytes, SHA-256
  `a8cfad31a6280147a9bc6d18ddcf7659ccfb162fc3751bfd69d023ed7662a6ce`
  (the only lock change since T001 is the project version
  0.1.0 → 1.0.0; every dependency version is unchanged).
- Python `>=3.12,<3.13`, proven on CPython 3.12.3, Ubuntu 24.04.5 LTS,
  Linux x86_64, 4 CPUs. `WINDOWS_NOT_TESTED`: no Windows run has been
  performed at any point; the Windows-only `colorama` lock entry is
  present for dependency completeness only.
- Dependency licenses are inventoried in `THIRD_PARTY_NOTICES.md`
  (not all MIT).
- Exact reproduction commands and expected outputs:
  `docs/HOW_TO_REPRODUCE.md`.

## Machine and operating system (T001 inventory)

| Item | Value |
|---|---|
| OS | Ubuntu 24.04.5 LTS (Noble Numbat), VERSION_ID 24.04 |
| Platform | Linux-7.0.0-58-generic-x86_64-with-glibc2.39 |
| Machine / arch | x86_64 |
| Kernel | Linux 7.0.0-58-generic x86_64 |
| CPU count | 4 (`os.cpu_count()` = 4) |
| RAM | 7.8 GiB total, 5.6 GiB available at inventory (`free -h`) |
| Disk free | 48,641,978,368 bytes (~45.3 GiB; `df` Avail 46G on the 150G volume) |
| Working directory | `/home/hatch/workspace/p060-establishment/P060-modalitymap` |

## Toolchain

| Tool | Version | Notes |
|---|---|---|
| Python | 3.12.3 (`/usr/bin/python3`) | `requires-python = ">=3.12,<3.13"` (VM-proven pin) |
| uv | 0.13.15 (x86_64-unknown-linux-gnu) | Binary at `/home/hatch/.local/bin/uv` |
| git | 2.43.0 | Branch `main` |

uv note: at T001 start `uv` was not on the default `PATH`. A
`python3 -m pip install --user uv` attempt was refused by PEP 668
(externally managed environment). The uv 0.13.15 binary was then verified
at `~/.local/bin/uv` and used via `export PATH="$HOME/.local/bin:$PATH"`.
No system packages were installed; nothing outside this repository was
modified except verifying that pre-existing `~/.local/bin` binary.

Browser version was not inventoried in T001: this card has no browser
acceptance step. UI/browser evidence belongs to T009/T010.

## Windows status

`WINDOWS_NOT_TESTED` — T001 ran only on this Linux VM. No Windows result
is claimed; static compatibility review is not a substitute for a Windows
run (plan §1.1, §11.1).

## Locked dependencies

Resolution: `uv lock` resolved 77 packages; `uv sync --frozen` installed
76 packages plus the editable `modalitymap` project (0.1.0 at T001,
1.0.0 at the T012 freeze; 77 total in
the environment listing).

- `uv.lock` SHA-256 at T001: `9ebbf68bb58211d52d86a336726bef9684abfb7dd070c95410749cb40675387f`
  (superseded at freeze by `a8cfad31…`, see Freeze state above)
- `uv.lock` size: 170,046 bytes

Runtime dependencies (declared ranges from book §9.2; resolved versions
from the lock):

| Package | Declared range | Resolved |
|---|---|---|
| anndata | `>=0.12,<0.14` | 0.13.5 |
| mudata | `>=0.3,<0.4` | 0.3.10 |
| pandas | `>=2.2,<4` | 3.1.2 |
| numpy | `>=1.26,<3` | 2.5.5 |
| typer | `>=0.12,<1` | 0.29.5 |
| streamlit | `>=1.40,<2` | 1.69.0 |
| plotly | `>=5.20,<7` | 6.9.0 |
| jsonschema | `>=4.0` | 4.26.0 |

Dev dependencies (dependency group `dev`):

| Package | Resolved |
|---|---|
| pytest | 9.2.0 |
| hypothesis | 6.177.1 |
| ruff | 0.17.8 |
| mypy | 2.5.0 |
| types-jsonschema | 4.26.0.20261220 |

All resolved versions sit inside the book §9.2 ranges; no range was
widened. pandas resolved to 3.1.2 (the `<4` bound allows it) and imports
cleanly alongside anndata 0.13.5 / mudata 0.3.10 in the T001 smoke check;
deeper compatibility is exercised by T002/T003 tests, and any problem
found there goes through an approved fix task, not a silent re-lock.

## Dependency decisions

- **dataclasses + JSON Schema, no pydantic.** Per the T001 task decision,
  `pydantic` is not a direct dependency. Data contracts (T002) use
  standard-library dataclasses, and `modalitymap.report/v1` validation
  uses `jsonschema` with the schema in `schemas/`. (pydantic 2.14.4 is
  present only as a transitive dependency of the Streamlit stack; no
  project code imports it.)
- **No scvi-tools, no PyTorch, no Scanpy, no GPU dependencies.** Verified
  absent from `uv.lock` (book §9.1, plan §4.1). ModalityMap reads only
  `obs_names` / `.obs` metadata and never runs a model.
- **Console script.** `modalitymap = modalitymap.cli:main` is declared
  in `pyproject.toml` (a stub at T001; the real CLI with
  inspect/demo/benchmark/validate-report landed in T008).
  `python -m modalitymap --help` works through `__main__.py`
  delegating to the same entry point.
- **Build backend:** hatchling, src layout (`src/modalitymap`).
- **Python pin:** `>=3.12,<3.13` matches the VM-proven 3.12.3; widening
  to 3.13 requires a re-lock and re-test, not an edit in passing.

## How to reproduce

```bash
export PATH="$HOME/.local/bin:$PATH"   # if uv lives in ~/.local/bin
cd /home/hatch/workspace/p060-establishment/P060-modalitymap
uv sync --frozen
uv run python -c "import anndata,mudata,pandas,numpy,streamlit,plotly,typer,jsonschema; print('imports ok')"
uv run ruff check .
uv run python -m modalitymap --help
```

`uv sync --frozen` installs exactly the locked versions into `.venv`
without re-resolving. Runtime is local and CPU-only: no GPU, no LLM, no
paid API, no telemetry (the Streamlit UI binds `127.0.0.1` with usage
stats off; see README "Local UI").

## T001 acceptance evidence (2026-12-21)

| Command | Exit code | Result |
|---|---:|---|
| `uv lock` | 0 | Resolved 77 packages |
| `uv sync --frozen` | 0 | Installed 76 packages + modalitymap (0.1.0 then) |
| import smoke (`anndata,mudata,pandas,numpy,streamlit,plotly,typer,jsonschema`) | 0 | `imports ok`, versions as tabled above |
| `uv run ruff check .` | 0 | All checks passed |
| `uv run python -m modalitymap --help` | 0 | Stub help printed |
| `uv run modalitymap --help` | 0 | Stub help printed (console script) |
| `uv run mypy src/modalitymap` (extra smoke) | 0 | No issues in 8 source files |
| `uv run pytest -q` | 5 | No tests collected — expected at T001 (tests arrive from T002 onward) |
