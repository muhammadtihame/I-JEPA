"""Invariant audit certificate for JEPA-Lite (``jepa-lite audit``).

Turns the test suite's guarantees into a user-facing, machine-readable
certificate runnable on any config (and optionally a checkpoint):
zero target leakage, gradient isolation, exact EMA arithmetic/schedule,
padding invariance, mask disjointness across seeds/grids, determinism,
checkpoint integrity (SHA-256 + config hash), and a collapse-diagnostics
snapshot.  Each check reports pass/fail with measured evidence; the CLI
exits non-zero if any check fails.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from jepa_lite.config import JEPAConfig, config_from_dict
from jepa_lite.data.masking import build_mask_generator
from jepa_lite.evaluation.representation import compute_embedding_stats, detect_collapse_warnings
from jepa_lite.models.ema import EMAScheduler, update_ema
from jepa_lite.models.jepa import JEPAModel
from jepa_lite.training.checkpoint import (
    CHECKPOINT_FORMAT_VERSION,
    config_hash,
    export_safe_model,
    sha256_file,
    verify_manifest,
)
from jepa_lite.training.losses import JEPALoss
from jepa_lite.training.optimizer import build_optimizer
from jepa_lite.utils.seed import set_seed
from jepa_lite.version import __version__

TOL = 1e-6


def _check(name: str, passed: bool, **evidence: Any) -> dict[str, Any]:
    return {"name": name, "passed": bool(passed), "evidence": evidence}


def _synthetic_batch(cfg: JEPAConfig, batch: int, seed: int, device: torch.device) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    return torch.randn(
        batch, cfg.data.channels, cfg.data.image_size, cfg.data.image_size, generator=gen
    ).to(device)


def _perturb_target_patches(
    images: torch.Tensor,
    context_indices: torch.Tensor,
    context_valid: torch.Tensor,
    target_indices: torch.Tensor,
    target_valid: torch.Tensor,
    patch_size: int,
    grid_w: int,
) -> torch.Tensor:
    """Return images with only hidden (target, non-context) patches perturbed."""
    out = images.clone()
    b = images.shape[0]
    for i in range(b):
        ctx = set(context_indices[i][context_valid[i]].tolist())
        tgt = set(target_indices[i][target_valid[i]].tolist())
        hidden = sorted(tgt - ctx)
        for idx in hidden:
            r, c = divmod(int(idx), grid_w)
            out[
                i, :, r * patch_size : (r + 1) * patch_size, c * patch_size : (c + 1) * patch_size
            ] += 5.0
    return out


def check_no_leakage(cfg: JEPAConfig, device: torch.device) -> dict[str, Any]:
    set_seed(cfg.project.seed, deterministic=True)
    model = JEPAModel.from_config(cfg).to(device).eval()
    mask_gen = build_mask_generator(cfg.masking, model.grid_size, seed=cfg.project.seed)
    images = _synthetic_batch(cfg, 4, cfg.project.seed, device)
    masks = mask_gen.sample(4, seed=cfg.project.seed, device=device)
    perturbed = _perturb_target_patches(
        images,
        masks.context_indices,
        masks.context_valid_mask,
        masks.target_indices,
        masks.target_valid_mask,
        cfg.model.patch_size,
        model.grid_size[1],
    )
    with torch.no_grad():
        out_a = model(
            images,
            masks.context_indices,
            masks.target_indices,
            masks.context_valid_mask,
            masks.target_valid_mask,
        )
        out_b = model(
            perturbed,
            masks.context_indices,
            masks.target_indices,
            masks.context_valid_mask,
            masks.target_valid_mask,
        )
    ctx_diff = float((out_a.context_embeddings - out_b.context_embeddings).abs().max().item())
    pred_diff = float((out_a.predicted_embeddings - out_b.predicted_embeddings).abs().max().item())
    tgt_diff = float((out_a.target_embeddings - out_b.target_embeddings).abs().max().item())
    passed = ctx_diff <= TOL and pred_diff <= TOL and tgt_diff > 1e-3
    return _check(
        "zero_target_leakage",
        passed,
        max_context_embedding_diff=ctx_diff,
        max_predicted_embedding_diff=pred_diff,
        max_target_embedding_diff=tgt_diff,
        tolerance=TOL,
    )


def check_gradient_isolation(cfg: JEPAConfig, device: torch.device) -> dict[str, Any]:
    set_seed(cfg.project.seed, deterministic=True)
    model = JEPAModel.from_config(cfg).to(device)
    model.train()
    optimizer = build_optimizer(model, cfg.optimizer)
    opt_param_ids = {id(p) for group in optimizer.param_groups for p in group["params"]}
    target_ids = {id(p) for p in model.target_encoder.parameters()}
    mask_gen = build_mask_generator(cfg.masking, model.grid_size, seed=cfg.project.seed)
    images = _synthetic_batch(cfg, 4, cfg.project.seed + 1, device)
    masks = mask_gen.sample(4, seed=cfg.project.seed, device=device)
    out = model(
        images,
        masks.context_indices,
        masks.target_indices,
        masks.context_valid_mask,
        masks.target_valid_mask,
    )
    loss = JEPALoss.from_config(cfg.loss, cfg.regularization)(
        out.predicted_embeddings,
        out.target_embeddings,
        masks.target_valid_mask,
        context_embeddings=out.context_embeddings,
    ).total
    loss.backward()
    target_grads_none = all(p.grad is None for p in model.target_encoder.parameters())
    target_frozen = all(not p.requires_grad for p in model.target_encoder.parameters())
    context_has_grad = any(p.grad is not None for p in model.context_encoder.parameters())
    passed = (
        target_grads_none
        and target_frozen
        and context_has_grad
        and not model.target_encoder.training
        and opt_param_ids.isdisjoint(target_ids)
    )
    return _check(
        "gradient_isolation",
        passed,
        target_grads_all_none=target_grads_none,
        target_requires_grad_false=target_frozen,
        target_encoder_eval_mode=not model.target_encoder.training,
        optimizer_excludes_target=opt_param_ids.isdisjoint(target_ids),
        context_encoder_receives_grad=context_has_grad,
    )


def check_ema_exactness() -> dict[str, Any]:
    source = nn.Linear(2, 2, bias=False)
    target = nn.Linear(2, 2, bias=False)
    with torch.no_grad():
        source.weight.copy_(torch.tensor([[2.0, 2.0], [2.0, 2.0]]))
        target.weight.copy_(torch.tensor([[4.0, 4.0], [4.0, 4.0]]))
    for p in target.parameters():
        p.requires_grad_(False)
    update_ema(source, target, momentum=0.9, copy_buffers=False)
    # 0.9*4 + 0.1*2 = 3.8
    value = float(target.weight[0, 0].item())
    sched = EMAScheduler(start=0.996, end=1.0, total_steps=101, schedule="cosine")
    start_m = sched.get_momentum(0)
    end_m = sched.get_momentum(100)
    const = EMAScheduler(start=0.99, end=1.0, total_steps=10, schedule="constant")
    passed = (
        abs(value - 3.8) <= 1e-6
        and abs(start_m - 0.996) <= 1e-9
        and abs(end_m - 1.0) <= 1e-9
        and abs(const.get_momentum(5) - 0.99) <= 1e-12
    )
    return _check(
        "ema_exactness",
        passed,
        ema_value_at_momentum_0_9=value,
        expected=3.8,
        cosine_schedule_start=start_m,
        cosine_schedule_end=end_m,
    )


def check_padding_invariance(cfg: JEPAConfig, device: torch.device) -> dict[str, Any]:
    set_seed(cfg.project.seed, deterministic=True)
    model = JEPAModel.from_config(cfg).to(device).eval()
    mask_gen = build_mask_generator(cfg.masking, model.grid_size, seed=cfg.project.seed)
    images = _synthetic_batch(cfg, 2, cfg.project.seed + 2, device)
    masks = mask_gen.sample(2, seed=cfg.project.seed, device=device)
    with torch.no_grad():
        base = model.predict(
            images,
            masks.context_indices,
            masks.target_indices,
            masks.context_valid_mask,
            masks.target_valid_mask,
        )
        # Append one padded target token per block (index 0, valid=False).
        b, k, _nt = masks.target_indices.shape
        pad_idx = torch.zeros((b, k, 1), dtype=masks.target_indices.dtype, device=device)
        pad_valid = torch.zeros((b, k, 1), dtype=torch.bool, device=device)
        padded = model.predict(
            images,
            masks.context_indices,
            torch.cat([masks.target_indices, pad_idx], dim=2),
            masks.context_valid_mask,
            torch.cat([masks.target_valid_mask, pad_valid], dim=2),
        )
    diff = float((base - padded[:, :, :-1, :]).abs().max().item())
    # Loss padding invariance: extra padded token must not change loss.
    loss_fn = JEPALoss.from_config(cfg.loss, cfg.regularization)
    target = torch.randn_like(base)
    loss_a = loss_fn(base, target, masks.target_valid_mask).total
    loss_b = loss_fn(
        padded,
        torch.cat([target, torch.randn((b, k, 1, base.shape[-1]), device=device)], dim=2),
        torch.cat([masks.target_valid_mask, pad_valid], dim=2),
    ).total
    loss_diff = float(abs(loss_a.item() - loss_b.item()))
    return _check(
        "padding_invariance",
        diff <= 1e-5 and loss_diff <= 1e-6,
        max_predictor_output_diff=diff,
        loss_diff=loss_diff,
    )


def check_mask_disjointness(cfg: JEPAConfig, seeds: int = 8) -> dict[str, Any]:
    grids = [(8, 8), (14, 14)]
    checked = 0
    violations = 0
    for grid in grids:
        gen = build_mask_generator(cfg.masking, grid, seed=0)
        for seed in range(seeds):
            masks = gen.sample(4, seed=seed)
            for i in range(4):
                ctx = set(masks.context_indices[i][masks.context_valid_mask[i]].tolist())
                tgt = set(masks.target_indices[i][masks.target_valid_mask[i]].tolist())
                checked += 1
                if ctx & tgt:
                    violations += 1
                if len(ctx) < cfg.masking.min_context_tokens:
                    violations += 1
    return _check(
        "mask_disjointness",
        violations == 0,
        samples_checked=checked,
        violations=violations,
        grids=[list(g) for g in grids],
    )


def check_determinism(cfg: JEPAConfig, device: torch.device) -> dict[str, Any]:
    losses: list[float] = []
    mask_equal = True
    for _ in range(2):
        set_seed(cfg.project.seed, deterministic=True)
        model = JEPAModel.from_config(cfg).to(device).eval()
        mask_gen = build_mask_generator(cfg.masking, model.grid_size, seed=cfg.project.seed)
        images = _synthetic_batch(cfg, 2, 123, device)
        masks = mask_gen.sample(2, seed=cfg.project.seed, device=device)
        with torch.no_grad():
            out = model(
                images,
                masks.context_indices,
                masks.target_indices,
                masks.context_valid_mask,
                masks.target_valid_mask,
            )
            loss = JEPALoss.from_config(cfg.loss)(
                out.predicted_embeddings, out.target_embeddings, masks.target_valid_mask
            ).total
        losses.append(float(loss.item()))
    gen_a = build_mask_generator(cfg.masking, (8, 8), seed=7).sample(4, seed=7)
    gen_b = build_mask_generator(cfg.masking, (8, 8), seed=7).sample(4, seed=7)
    mask_equal = bool(
        torch.equal(gen_a.context_indices, gen_b.context_indices)
        and torch.equal(gen_a.target_indices, gen_b.target_indices)
    )
    return _check(
        "determinism",
        mask_equal and abs(losses[0] - losses[1]) <= TOL,
        first_step_losses=losses,
        masks_identical=mask_equal,
    )


def check_checkpoint_integrity(
    cfg: JEPAConfig, device: torch.device, checkpoint: str | Path | None
) -> dict[str, Any]:
    if checkpoint is not None:
        path = Path(checkpoint)
        if not path.exists():
            return _check("checkpoint_integrity", False, error=f"not found: {path}")
        digest = sha256_file(path)
        evidence: dict[str, Any] = {"checkpoint": str(path), "sha256": digest}
        manifest_ok: bool | None = None
        manifest_path = path.with_suffix(path.suffix + ".manifest.json")
        if manifest_path.exists():
            try:
                manifest = verify_manifest(path)
                manifest_ok = True
                evidence["manifest_config_sha256"] = manifest.get("config_sha256")
            except (ValueError, FileNotFoundError) as exc:
                manifest_ok = False
                evidence["manifest_error"] = str(exc)
        # Format/config inspection requires unpickling a torch checkpoint;
        # only done for a user-supplied local path, and recorded as such.
        try:
            ckpt = torch.load(path, map_location="cpu", weights_only=False)
            evidence["format_version"] = ckpt.get("format_version")
            ckpt_cfg = ckpt.get("config")
            if isinstance(ckpt_cfg, dict):
                evidence["checkpoint_config_sha256"] = config_hash(ckpt_cfg)
                config_from_dict(ckpt_cfg)  # validates
            format_ok = ckpt.get("format_version") == CHECKPOINT_FORMAT_VERSION
        except Exception as exc:  # noqa: BLE001 - audit must report, not crash
            evidence["load_error"] = str(exc)
            format_ok = False
        passed = format_ok and manifest_ok is not False
        return _check("checkpoint_integrity", passed, **evidence)

    # No checkpoint supplied: export a fresh model and verify the roundtrip.
    set_seed(cfg.project.seed, deterministic=True)
    model = JEPAModel.from_config(cfg).to(device).eval()
    with tempfile.TemporaryDirectory() as tmp:
        result = export_safe_model(Path(tmp) / "export", model, cfg)
        manifest = verify_manifest(result["weights"])
        passed = manifest["artifact_sha256"] == result["weights_sha256"] and manifest[
            "config_sha256"
        ] == config_hash(cfg)
        return _check(
            "checkpoint_integrity",
            passed,
            mode="fresh_export_roundtrip",
            export_format=result["format"],
            weights_sha256=result["weights_sha256"],
            config_sha256=result["config_sha256"],
        )


def check_collapse_snapshot(cfg: JEPAConfig, device: torch.device) -> dict[str, Any]:
    set_seed(cfg.project.seed, deterministic=True)
    model = JEPAModel.from_config(cfg).to(device).eval()
    images = _synthetic_batch(cfg, 64, cfg.project.seed + 3, device)
    with torch.no_grad():
        pooled = model.encode(images, pool=cfg.model.pool, source="target")
    stats = compute_embedding_stats(pooled)
    finite = all(torch.isfinite(torch.tensor(v)) for v in stats.values())
    warnings = detect_collapse_warnings(stats)
    return _check(
        "collapse_diagnostics_snapshot",
        bool(finite),
        note="Synthetic-input snapshot at init; warnings here are informational, not a failure.",
        stats=stats,
        warnings=warnings,
    )


def run_audit(
    cfg: JEPAConfig,
    device: str | torch.device = "cpu",
    checkpoint: str | Path | None = None,
) -> dict[str, Any]:
    """Run all invariant checks and return the audit certificate dict."""
    dev = torch.device(device)
    checks = [
        check_no_leakage(cfg, dev),
        check_gradient_isolation(cfg, dev),
        check_ema_exactness(),
        check_padding_invariance(cfg, dev),
        check_mask_disjointness(cfg),
        check_determinism(cfg, dev),
        check_checkpoint_integrity(cfg, dev, checkpoint),
        check_collapse_snapshot(cfg, dev),
    ]
    return {
        "audit": "jepa-lite-invariant-audit",
        "jepa_lite_version": __version__,
        "config_sha256": config_hash(cfg),
        "experiment_name": cfg.project.experiment_name,
        "device": str(dev),
        "checks": checks,
        "passed": all(c["passed"] for c in checks),
        "num_checks": len(checks),
        "num_passed": sum(1 for c in checks if c["passed"]),
    }
