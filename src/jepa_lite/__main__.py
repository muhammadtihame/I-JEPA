"""Allow invocation via ``python -m jepa_lite``."""

from jepa_lite.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
