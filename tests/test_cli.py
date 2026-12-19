"""CLI parser and smoke invocation tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from jepa_lite.cli import build_parser, main


def test_cli_subcommands_present() -> None:
    parser = build_parser()
    for cmd in [
        "doctor",
        "inspect",
        "smoke",
        "prepare-data",
        "train",
        "evaluate",
        "visualize-masks",
        "visualize-embeddings",
        "extract",
        "predict",
        "report",
        "benchmark",
        "experiment",
        "dashboard",
    ]:
        with pytest.raises(SystemExit) as exc:
            parser.parse_args([cmd, "--help"])
        assert exc.value.code == 0


def test_cli_smoke_runs_offline(tmp_path: Path) -> None:
    code = main(["smoke", "--device", "cpu", "--output-dir", str(tmp_path)])
    assert code == 0
    assert (tmp_path / "smoke-offline" / "checkpoints" / "latest.pt").exists()
