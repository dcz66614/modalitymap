"""Allow ``python -m modalitymap``; delegates to the CLI entry point."""

from modalitymap.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
