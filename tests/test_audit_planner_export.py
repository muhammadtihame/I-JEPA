"""Tests for audit certificate, hardware planner, and safe export."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from jepa_lite.audit import run_audit
from jepa_lite.config import config_from_dict, load_config
from jepa_lite.models.jepa import JEPAModel
from jepa_lite.planner import plan, recommended_overrides
from jepa_lite.training.checkpoint import export_safe_model, sha256_file, verify_manifest

REPO = Path(__file__).resolve().parents[1]


def _tiny_cfg() -> object:
    return load_config(REPO / "configs" / "tiny.yaml")


def test_audit_certificate_passes_on_tiny() -> None:
    cert = run_audit(_tiny_cfg(), device="cpu")  # type: ignore[arg-type]
    assert cert["passed"], json.dumps(cert, indent=2)
    assert cert["num_passed"] == cert["num_checks"] == 8
    names = {c["name"] for c in cert["checks"]}
    assert "zero_target_leakage" in names
    assert "gradient_isolation" in names
    assert "checkpoint_integrity" in names


def test_planner_respects_ram_budget() -> None:
    cfg = _tiny_cfg()
    small = plan(cfg, ram_gb=2.0, device="cpu")  # type: ignore[arg-type]
    large = plan(cfg, ram_gb=64.0, device="cpu")  # type: ignore[arg-type]
    assert small["recommendation"]["fits_ram_budget"]
    assert large["recommendation"]["preset"] == "small"
    overrides = recommended_overrides(large)
    assert any(o.startswith("training.batch_size=") for o in overrides)
    # Overrides must produce a valid config.
    from jepa_lite.config import apply_overrides

    config_from_dict(apply_overrides(cfg.to_dict(), overrides))  # type: ignore[attr-defined]


def test_planner_rejects_bad_budget() -> None:
    with pytest.raises(ValueError):
        plan(_tiny_cfg(), ram_gb=0.0)  # type: ignore[arg-type]


def test_safe_export_manifest_roundtrip(tmp_path: Path) -> None:
    cfg = _tiny_cfg()
    model = JEPAModel.from_config(cfg)  # type: ignore[arg-type]
    result = export_safe_model(tmp_path / "export", model, cfg)  # type: ignore[arg-type]
    assert Path(result["weights"]).exists()
    assert Path(result["config"]).exists()
    manifest = verify_manifest(result["weights"])
    assert manifest["artifact_sha256"] == sha256_file(result["weights"])
    # Tampering must be detected.
    with Path(result["weights"]).open("ab") as f:
        f.write(b"x")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_manifest(result["weights"])
