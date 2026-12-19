"""Thin CLI wrapper for visualizing multi-block masks."""

from jepa_lite.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["visualize-masks", *__import__("sys").argv[1:]]))
