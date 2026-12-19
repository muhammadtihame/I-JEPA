"""Thin CLI wrapper for offline smoke testing."""

from jepa_lite.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["smoke", *__import__("sys").argv[1:]]))
