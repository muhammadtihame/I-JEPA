"""Thin CLI wrapper for visualizing frozen embeddings."""

from jepa_lite.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["visualize-embeddings", *__import__("sys").argv[1:]]))
