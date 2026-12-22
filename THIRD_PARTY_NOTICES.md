# Third-party notices — ModalityMap 1.0.0 (P060)

ModalityMap itself is MIT-licensed (see `LICENSE`). Its dependencies
are **not** all MIT: the locked set includes BSD, Apache-2.0,
MPL-2.0, PSF, ISC and composite licenses, listed per package below.
Each package remains under its own license; this file is an
inventory, not a relicensing.

## Method

Generated at the T012 freeze from `uv.lock` (77 packages, SHA-256
`a8cfad31a6280147a9bc6d18ddcf7659ccfb162fc3751bfd69d023ed7662a6ce`) joined with the installed
distribution metadata (`importlib.metadata`) of the frozen
environment (`uv sync --frozen`, CPython 3.12.3, Linux x86_64).
License name per package, in priority order: PEP 639
`License-Expression`; a short `License` field; the full license
text carried in the `License` field (mudata, scverse-misc, scipy);
otherwise the `License ::` trove classifier, in which case the BSD
variant is reported as not stated rather than guessed. `colorama`
is a Windows-only lock entry (`sys_platform == 'win32'`) and is not
installed in this Linux environment; its row comes from the pinned
0.4.6 wheel's metadata and bundled `LICENSE.txt` (BSD-3-Clause
text). Versions below are the lock versions and were asserted
equal to the installed versions for every installed package.
`scripts/verify_release.py verify` re-checks that every lock
package appears in this file.

## License summary

- MIT: 36 package(s)
- BSD-3-Clause: 17 package(s)
- Apache-2.0: 10 package(s)
- MPL-2.0: 5 package(s)
- BSD (variant not stated in metadata classifier): 2 package(s)
- BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0: 1 package(s)
- Apache-2.0 OR BSD-2-Clause: 1 package(s)
- MIT-CMU: 1 package(s)
- BSD-2-Clause: 1 package(s)
- BSD-3-Clause (composite; see bundled license text): 1 package(s)
- ISC: 1 package(s)
- PSF-2.0: 1 package(s)

## Packages (77, as locked)

| Package | Version | License | Role / metadata source |
|---|---|---|---|
| altair | 6.4.0 | BSD-3-Clause | transitive dependency; License-Expression |
| anndata | 0.13.5 | BSD-3-Clause | direct runtime dependency; License-Expression |
| annotated-doc | 0.0.7 | MIT | transitive dependency; License-Expression |
| annotated-types | 0.8.0 | MIT | transitive dependency; License-Expression |
| anyio | 4.16.0 | MIT | transitive dependency; License-Expression |
| array-api-compat | 1.16.0 | MIT | transitive dependency; License-Expression |
| ast-serialize | 0.13.1 | MIT | transitive dependency; License-Expression |
| attrs | 26.1.0 | MIT | transitive dependency; License-Expression |
| certifi | 2026.11.20 | MPL-2.0 | transitive dependency; License field |
| charset-normalizer | 3.5.3 | MIT | transitive dependency; License field |
| click | 8.5.1 | BSD-3-Clause | transitive dependency; License-Expression |
| colorama | 0.4.6 | BSD-3-Clause | transitive dependency; pinned wheel metadata (Windows-only lock entry) |
| donfig | 0.8.1.post1 | MIT | transitive dependency; License field |
| google-crc32c | 1.9.1 | Apache-2.0 | transitive dependency; License-Expression |
| h11 | 0.16.0 | MIT | transitive dependency; License field |
| h5py | 3.16.0 | BSD-3-Clause | transitive dependency; License-Expression |
| hypothesis | 6.177.1 | MPL-2.0 | direct dev dependency; License-Expression |
| idna | 3.22 | BSD-3-Clause | transitive dependency; License-Expression |
| iniconfig | 2.3.1 | MIT | transitive dependency; License-Expression |
| itsdangerous | 2.2.0 | BSD (variant not stated in metadata classifier) | transitive dependency; License classifier |
| jinja2 | 3.1.6 | BSD (variant not stated in metadata classifier) | transitive dependency; License classifier |
| jsonschema | 4.26.0 | MIT | direct runtime dependency; License-Expression |
| jsonschema-specifications | 2025.9.1 | MIT | transitive dependency; License-Expression |
| legacy-api-wrap | 1.5 | MPL-2.0 | transitive dependency; License-Expression |
| librt | 0.17.0 | MIT | transitive dependency; License-Expression |
| markdown-it-py | 4.4.0 | MIT | transitive dependency; License classifier |
| markupsafe | 3.0.4 | BSD-3-Clause | transitive dependency; License-Expression |
| mdurl | 0.1.2 | MIT | transitive dependency; License classifier |
| modalitymap | 1.0.0 | MIT | this project |
| msgspec | 0.23.0 | BSD-3-Clause | transitive dependency; License-Expression |
| mudata | 0.3.10 | BSD-3-Clause | direct runtime dependency; full license text in License field |
| mypy | 2.5.0 | MIT | direct dev dependency; License-Expression |
| mypy-extensions | 1.2.0 | MIT | transitive dependency; License-Expression |
| narwhals | 2.31.0 | MIT | transitive dependency; License-Expression |
| natsort | 8.4.0 | MIT | transitive dependency; License field |
| numcodecs | 0.17.1 | MIT | transitive dependency; License-Expression |
| numpy | 2.5.5 | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 | direct runtime dependency; License-Expression |
| packaging | 26.4 | Apache-2.0 OR BSD-2-Clause | transitive dependency; License-Expression |
| pandas | 3.1.2 | BSD-3-Clause | direct runtime dependency; License-Expression |
| pathspec | 1.1.1 | MPL-2.0 | transitive dependency; License classifier |
| pillow | 13.0.0 | MIT-CMU | transitive dependency; License-Expression |
| plotly | 6.9.0 | MIT | direct runtime dependency; License-Expression |
| pluggy | 1.7.0 | MIT | transitive dependency; License field |
| protobuf | 7.37.1 | BSD-3-Clause | transitive dependency; License field |
| pyarrow | 26.0.1 | Apache-2.0 | transitive dependency; License-Expression |
| pydantic | 2.14.4 | MIT | transitive dependency; License-Expression |
| pydantic-core | 2.50.5 | MIT | transitive dependency; License-Expression |
| pydantic-settings | 2.16.4 | MIT | transitive dependency; License-Expression |
| pydeck | 0.9.4 | Apache-2.0 | transitive dependency; License field |
| pygments | 2.21.0 | BSD-2-Clause | transitive dependency; License-Expression |
| pytest | 9.2.0 | MIT | direct dev dependency; License-Expression |
| python-dateutil | 4.0.0 | BSD-3-Clause | transitive dependency; License-Expression |
| python-dotenv | 1.2.4 | BSD-3-Clause | transitive dependency; License field |
| python-multipart | 0.0.37 | Apache-2.0 | transitive dependency; License-Expression |
| pyyaml | 6.0.5 | MIT | transitive dependency; License field |
| referencing | 0.37.0 | MIT | transitive dependency; License-Expression |
| requests | 2.34.2 | Apache-2.0 | transitive dependency; License field |
| rich | 15.0.0 | MIT | transitive dependency; License field |
| rpds-py | 2026.9.1 | MIT | transitive dependency; License-Expression |
| ruff | 0.17.8 | MIT | direct dev dependency; License-Expression |
| scipy | 1.18.1 | BSD-3-Clause (composite; see bundled license text) | transitive dependency; full license text in License field + BSD classifier |
| scverse-misc | 0.1.1 | BSD-3-Clause | transitive dependency; full license text in License field |
| session-info2 | 0.4.2 | MPL-2.0 | transitive dependency; License-Expression |
| shellingham | 1.5.4 | ISC | transitive dependency; License field |
| sortedcontainers | 2.4.0 | Apache-2.0 | transitive dependency; License field |
| starlette | 1.11.2 | BSD-3-Clause | transitive dependency; License-Expression |
| streamlit | 1.69.0 | Apache-2.0 | direct runtime dependency; License-Expression |
| typer | 0.29.5 | MIT | direct runtime dependency; License-Expression |
| types-jsonschema | 4.26.0.20261220 | Apache-2.0 | direct dev dependency; License-Expression |
| typing-extensions | 4.16.0 | PSF-2.0 | transitive dependency; License-Expression |
| typing-inspection | 0.4.5 | MIT | transitive dependency; License-Expression |
| tzdata | 2026.6 | Apache-2.0 | transitive dependency; License field |
| urllib3 | 2.8.1 | MIT | transitive dependency; License-Expression |
| uvicorn | 0.58.0 | BSD-3-Clause | transitive dependency; License-Expression |
| watchdog | 7.1.1 | Apache-2.0 | transitive dependency; License field |
| websockets | 17.4 | BSD-3-Clause | transitive dependency; License-Expression |
| zarr | 3.4.2 | MIT | transitive dependency; License-Expression |

Notes:

- `numpy` declares a composite expression
  (`BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0`) covering
  its bundled components; `packaging` is dual-licensed
  (`Apache-2.0 OR BSD-2-Clause`); `pillow` is `MIT-CMU`;
  `typing-extensions` is `PSF-2.0`; `shellingham` is `ISC`;
  MPL-2.0 packages are certifi, hypothesis, legacy-api-wrap,
  pathspec and session-info2.
- Dev-only packages (pytest, hypothesis, ruff, mypy,
  types-jsonschema and their transitive dependencies) are not
  needed at runtime but are part of the locked set and are listed
  for completeness.
- No scvi-tools, PyTorch, Scanpy or GPU runtime is in the lock
  (project book §9.1); ModalityMap reads observation metadata only
  and runs no model.
