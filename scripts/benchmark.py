"""Thin CLI wrapper for benchmarking JEPA-Lite."""

from jepa_lite.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["benchmark", *__import__("sys").argv[1:]]))
