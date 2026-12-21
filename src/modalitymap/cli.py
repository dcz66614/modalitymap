"""Command-line entry point (T001 stub).

This stub exists only so the console script and ``python -m modalitymap``
resolve during environment setup. It prints help text and exits 0.
The real CLI (inspect / demo / benchmark) is built in T008 and will
replace this module.
"""

from __future__ import annotations

import sys

_HELP = """\
Usage: modalitymap [OPTIONS] COMMAND [ARGS]...

ModalityMap (P060) — multi-omics cell identity pairing preflight checker.

Stub CLI from T001 (environment skeleton). The real commands
(inspect, demo, benchmark, validate-report) arrive in T008.

Options:
  --help  Show this message and exit.
  --version  Show the version and exit.
"""


def main(argv: list[str] | None = None) -> int:
    """Stub entry point: print help (or version) and exit 0."""
    args = list(sys.argv[1:] if argv is None else argv)
    if "--version" in args:
        print("modalitymap 0.1.0")
        return 0
    print(_HELP)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
