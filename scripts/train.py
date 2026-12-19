"""Thin CLI wrapper for training JEPA-Lite."""

from jepa_lite.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["train", *__import__("sys").argv[1:]]))
