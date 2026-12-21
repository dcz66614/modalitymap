"""Allow ``python -m modalitymap``; delegates to the CLI stub (T001)."""

from modalitymap.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
