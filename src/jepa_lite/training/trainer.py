"""Complete JEPA self-supervised training engine."""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from jepa_lite.config import JEPAConfig
from jepa_lite.data.dataloader import build_dataloaders
from jepa_lite.data.datasets import DatasetSplits, build_datasets
from jepa_lite.data.masking import build_mask_generator
from jepa_lite.models.ema import EMAScheduler, update_ema
from jepa_lite.models.jepa import JEPAModel
from jepa_lite.training.checkpoint import (
    export_model_weights,
    load_checkpoint,
    prune_old_checkpoints,
    save_checkpoint,
)
from jepa_lite.training.controller import CollapseAwareController
from jepa_lite.training.losses import JEPALoss
from jepa_lite.training.metrics import AverageMeterGroup
from jepa_lite.training.optimizer import build_optimizer
from jepa_lite.training.scheduler import LRScheduler
from jepa_lite.training.validation import run_validation
from jepa_lite.utils.device import (
    autocast_context,
    create_grad_scaler,
    select_device,
    synchronize_device,
)
from jepa_lite.utils.environment import save_environment_info
from jepa_lite.utils.logger import MetricLogger, get_logger
from jepa_lite.utils.memory import measure_memory_mb, reset_peak_memory, summarize_model_stats
from jepa_lite.utils.seed import set_seed


@dataclass
class TrainingResult:
    """Summary returned when Trainer.fit() finishes."""

    output_dir: Path
    best_checkpoint: Path
    latest_checkpoint: Path
    completed_epochs: int
    global_step: int
    best_val_loss: float
    summary: dict[str, Any]


def _compute_total_optimizer_steps(
    num_batches_per_epoch: int,
    epochs: int,
    accum_steps: int,
    max_steps: int | None,
) -> int:
    steps_per_epoch = max(1, math.ceil(num_batches_per_epoch / accum_steps))
    total = steps_per_epoch * epochs
    if max_steps is not None:
        total = min(total, max_steps)
    return max(1, total)


def _check_finite_loss(loss: torch.Tensor, epoch: int, batch_idx: int, step: int) -> None:
    if not torch.isfinite(loss):
        raise FloatingPointError(
            f"Non-finite loss ({loss.item()}) detected at epoch={epoch}, batch={batch_idx}, step={step}."
        )


def _gradients_finite(parameters: list[nn.Parameter]) -> bool:
    return all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in parameters)


def _check_finite_gradients(parameters: list[nn.Parameter], epoch: int, step: int) -> None:
    if not _gradients_finite(parameters):
        raise FloatingPointError(f"Non-finite gradient detected at epoch={epoch}, step={step}.")


class JEPATrainer:
    """Orchestrates reproducible self-supervised JEPA pretraining."""

    def __init__(
        self,
        config: JEPAConfig,
        splits: DatasetSplits | None = None,
        output_dir: str | Path | None = None,
    ) -> None:
        config.validate()
        self.config = config
        self.logger = get_logger("jepa_lite.trainer")

        set_seed(config.project.seed, deterministic=config.project.deterministic)
        self.device = select_device(config.device.accelerator)
        self.output_dir = (
            Path(output_dir)
            if output_dir is not None
            else Path(config.project.output_dir) / config.project.experiment_name
        )
        self.ckpt_dir = self.output_dir / "checkpoints"
        self.plots_dir = self.output_dir / "plots"
        self.masks_dir = self.output_dir / "masks"
        for d in (self.output_dir, self.ckpt_dir, self.plots_dir, self.masks_dir):
            d.mkdir(parents=True, exist_ok=True)

        self.splits = (
            splits if splits is not None else build_datasets(config.data, seed=config.project.seed)
        )
        self.loaders = build_dataloaders(
            self.splits,
            config.data,
            batch_size=config.training.batch_size,
            device=self.device,
            seed=config.project.seed,
            eval_batch_size=config.evaluation.feature_batch_size,
        )

        self.model = JEPAModel.from_config(config).to(self.device)
        self.loss_fn = JEPALoss.from_config(config.loss, config.regularization)
        self.mask_gen = build_mask_generator(
            config.masking,
            grid_size=self.model.grid_size,
            seed=config.project.seed,
        )
        self.optimizer = build_optimizer(self.model, config.optimizer)
        self.scaler = create_grad_scaler(self.device, config.device.precision)

        batches_per_epoch = len(self.loaders.train)
        if config.training.max_train_batches is not None:
            batches_per_epoch = min(batches_per_epoch, config.training.max_train_batches)
        batches_per_epoch = max(1, batches_per_epoch)
        accum = config.training.gradient_accumulation_steps
        steps_per_epoch = max(1, math.ceil(batches_per_epoch / accum))
        total_steps = _compute_total_optimizer_steps(
            batches_per_epoch,
            config.training.epochs,
            accum,
            config.training.max_steps,
        )
        warmup_steps = int(round(config.scheduler.warmup_epochs * steps_per_epoch))

        self.scheduler = LRScheduler(
            optimizer=self.optimizer,
            name=config.scheduler.name,
            base_lr=config.optimizer.learning_rate,
            min_lr=config.scheduler.min_learning_rate,
            warmup_steps=warmup_steps,
            total_steps=total_steps,
        )
        self.ema_scheduler = EMAScheduler(
            start=config.ema.start,
            end=config.ema.end,
            total_steps=total_steps,
            schedule=config.ema.schedule,
        )

        self.controller = CollapseAwareController(
            config.controller,
            base_variance_weight=config.regularization.variance_weight,
            base_covariance_weight=config.regularization.covariance_weight,
        )
        self.nan_incidents = 0
        self.incidents: list[dict[str, Any]] = []
        self.start_epoch = 0
        self.global_step = 0
        self.best_val_loss = float("inf")
        self.samples_processed = 0
        self.total_steps = total_steps

    def resume_from(self, checkpoint_path: str | Path) -> None:
        """Restore training state from an epoch-boundary checkpoint."""
        ckpt = load_checkpoint(
            checkpoint_path,
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            ema_scheduler=self.ema_scheduler,
            scaler=self.scaler,
            mask_generator=self.mask_gen,
            dataloader_generator=self.loaders.train_generator,
            map_location=self.device,
            restore_rng=True,
        )
        if ckpt.get("controller_state") is not None:
            self.controller.load_state_dict(ckpt["controller_state"])
            self.loss_fn.variance_weight = self.controller.state.variance_weight
            self.loss_fn.covariance_weight = self.controller.state.covariance_weight
        self.start_epoch = int(ckpt["epoch"]) + 1
        self.global_step = int(ckpt["global_step"])
        self.best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
        self.logger.info(
            "Resumed from %s at epoch=%d, global_step=%d, best_val_loss=%.6f",
            checkpoint_path,
            self.start_epoch,
            self.global_step,
            self.best_val_loss,
        )

    def _handle_nonfinite(self, kind: str, epoch: int, batch_idx: int) -> bool:
        """Record a NaN/Inf incident; rollback + LR cut. False => give up.

        Rollback restores model/optimizer/scheduler/EMA from the last
        epoch-boundary checkpoint (latest.pt) when one exists; the data
        order continues from the current position (documented limitation,
        exact mid-epoch resume is not claimed).  Returns True if training
        may continue within the configured incident budget.
        """
        self.nan_incidents += 1
        rolled_back = False
        latest = self.ckpt_dir / "latest.pt"
        if latest.exists():
            try:
                load_checkpoint(
                    latest,
                    model=self.model,
                    optimizer=self.optimizer,
                    scheduler=self.scheduler,
                    ema_scheduler=self.ema_scheduler,
                    scaler=self.scaler,
                    map_location=self.device,
                    restore_rng=False,
                )
                rolled_back = True
            except Exception as exc:  # noqa: BLE001 - incident path must not crash silently
                self.logger.warning("Rollback failed: %s", exc)
        self.scheduler.lr_scale *= self.config.training.nan_guard_lr_factor
        incident = {
            "kind": kind,
            "epoch": epoch,
            "batch_idx": batch_idx,
            "step": self.global_step,
            "incident": self.nan_incidents,
            "rolled_back_to_latest_checkpoint": rolled_back,
            "lr_scale_after": self.scheduler.lr_scale,
        }
        self.incidents.append(incident)
        with (self.output_dir / "incidents.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(incident) + "\n")
        self.logger.warning("Non-finite %s incident %d: %s", kind, self.nan_incidents, incident)
        return self.nan_incidents <= self.config.training.nan_guard_max_incidents

    def fit(self) -> TrainingResult:
        """Execute full training loop, validation, checkpointing, and summary output."""
        cfg = self.config
        cfg.save(self.output_dir / "config.yaml")
        env_info = save_environment_info(
            self.output_dir / "environment.json", cfg.device.accelerator
        )
        model_stats = summarize_model_stats(self.model)

        metric_logger = MetricLogger(
            output_dir=self.output_dir,
            csv_enabled=cfg.logging.csv,
            jsonl_enabled=cfg.logging.jsonl,
            tensorboard=cfg.logging.tensorboard,
            wandb=cfg.logging.wandb,
            experiment_name=cfg.project.experiment_name,
        )

        reset_peak_memory(self.device)
        t_start = time.perf_counter()
        accum = cfg.training.gradient_accumulation_steps
        trainable_params = self.model.trainable_parameters()

        # Optionally save a mask visualization from the first validation batch
        if cfg.training.save_mask_visualizations:
            self._save_initial_mask_viz()

        no_improve_epochs = 0
        completed_epochs = self.start_epoch
        last_train_metrics: dict[str, float] = {}
        last_val_metrics: dict[str, Any] = {}
        all_warnings: list[str] = []

        self.logger.info(
            "Starting training '%s' on device=%s, precision=%s, total_steps=%d, params=%s (trainable=%s)",
            cfg.project.experiment_name,
            self.device,
            cfg.device.precision,
            self.total_steps,
            f"{model_stats['total_parameters']:,}",
            f"{model_stats['trainable_parameters']:,}",
        )

        try:
            for epoch in range(self.start_epoch, cfg.training.epochs):
                if (
                    cfg.training.max_steps is not None
                    and self.global_step >= cfg.training.max_steps
                ):
                    break

                self.model.train()
                epoch_meters = AverageMeterGroup()
                self.optimizer.zero_grad(set_to_none=True)

                num_batches = len(self.loaders.train)
                if cfg.training.max_train_batches is not None:
                    num_batches = min(num_batches, cfg.training.max_train_batches)

                pending_microsteps = 0
                pending_window_size = min(accum, num_batches)

                for batch_idx, batch in enumerate(self.loaders.train):
                    if batch_idx >= num_batches:
                        break
                    if (
                        cfg.training.max_steps is not None
                        and self.global_step >= cfg.training.max_steps
                    ):
                        break

                    # Compute exact microstep count in the current accumulation window
                    if pending_microsteps == 0:
                        remaining = num_batches - batch_idx
                        pending_window_size = min(accum, remaining)

                    batch_t0 = time.perf_counter()
                    images = batch[0] if isinstance(batch, (tuple, list)) else batch
                    images = images.to(self.device)
                    bsz = images.shape[0]
                    masks = self.mask_gen.sample(bsz, device=self.device)

                    with autocast_context(self.device, cfg.device.precision):
                        out = self.model(
                            images,
                            context_indices=masks.context_indices,
                            target_indices=masks.target_indices,
                            context_valid_mask=masks.context_valid_mask,
                            target_valid_mask=masks.target_valid_mask,
                        )
                        loss_out = self.loss_fn(
                            out.predicted_embeddings,
                            out.target_embeddings,
                            valid_mask=masks.target_valid_mask,
                            context_embeddings=out.context_embeddings,
                        )
                        scaled_loss = loss_out.total / float(pending_window_size)

                    if not torch.isfinite(loss_out.total):
                        if not self._handle_nonfinite("loss", epoch, batch_idx):
                            raise FloatingPointError(
                                "Non-finite loss incident budget exceeded "
                                f"({self.nan_incidents} > "
                                f"{cfg.training.nan_guard_max_incidents})"
                            )
                        self.optimizer.zero_grad(set_to_none=True)
                        pending_microsteps = 0
                        continue

                    if self.controller.enabled:
                        valid = masks.context_valid_mask.unsqueeze(-1).to(
                            out.context_embeddings.dtype
                        )
                        pooled = (out.context_embeddings * valid).sum(dim=1) / valid.sum(
                            dim=1
                        ).clamp(min=1.0)
                        self.controller.observe(pooled)

                    if self.scaler is not None:
                        self.scaler.scale(scaled_loss).backward()
                    else:
                        scaled_loss.backward()

                    pending_microsteps += 1
                    self.samples_processed += bsz
                    ctx_tok = float(masks.context_valid_mask.sum(dim=1).float().mean().item())
                    tgt_tok = float(masks.target_valid_mask.sum(dim=(1, 2)).float().mean().item())

                    step_metrics: dict[str, float] = {
                        "train_loss": float(loss_out.total.item()),
                        "train_prediction_loss": float(loss_out.prediction.item()),
                        "train_cosine_similarity": float(loss_out.cosine_similarity.item()),
                        "context_tokens": ctx_tok,
                        "target_tokens": tgt_tok,
                    }
                    if cfg.regularization.variance_weight > 0.0:
                        step_metrics["train_variance_loss"] = float(loss_out.variance.item())
                    if cfg.regularization.covariance_weight > 0.0:
                        step_metrics["train_covariance_loss"] = float(loss_out.covariance.item())

                    should_step = (pending_microsteps >= pending_window_size) or (
                        batch_idx == num_batches - 1
                    )
                    if should_step:
                        lr = self.scheduler.step(self.global_step)
                        grad_norm_val = 0.0
                        optimizer_stepped = True

                        if self.scaler is not None:
                            self.scaler.unscale_(self.optimizer)
                            if not _gradients_finite(trainable_params):
                                if not self._handle_nonfinite("gradient", epoch, batch_idx):
                                    raise FloatingPointError(
                                        "Non-finite gradient incident budget exceeded"
                                    )
                                self.optimizer.zero_grad(set_to_none=True)
                                pending_microsteps = 0
                                continue
                            if cfg.training.gradient_clip_norm > 0:
                                grad_norm_val = float(
                                    torch.nn.utils.clip_grad_norm_(
                                        trainable_params, cfg.training.gradient_clip_norm
                                    ).item()
                                )
                            old_scale = self.scaler.get_scale()
                            self.scaler.step(self.optimizer)
                            self.scaler.update()
                            # Skip EMA & step advance if GradScaler detected overflow and skipped step
                            if self.scaler.get_scale() < old_scale:
                                optimizer_stepped = False
                        else:
                            if not _gradients_finite(trainable_params):
                                if not self._handle_nonfinite("gradient", epoch, batch_idx):
                                    raise FloatingPointError(
                                        "Non-finite gradient incident budget exceeded"
                                    )
                                self.optimizer.zero_grad(set_to_none=True)
                                pending_microsteps = 0
                                continue
                            if cfg.training.gradient_clip_norm > 0:
                                grad_norm_val = float(
                                    torch.nn.utils.clip_grad_norm_(
                                        trainable_params, cfg.training.gradient_clip_norm
                                    ).item()
                                )
                            self.optimizer.step()

                        self.optimizer.zero_grad(set_to_none=True)
                        pending_microsteps = 0

                        if optimizer_stepped:
                            momentum = self.ema_scheduler.get_momentum(self.global_step)
                            if self.controller.enabled:
                                momentum = min(
                                    1.0, max(0.0, momentum + self.controller.state.ema_offset)
                                )
                            update_ema(
                                self.model.context_encoder,
                                self.model.target_encoder,
                                momentum=momentum,
                                copy_buffers=True,
                            )
                            self.global_step += 1
                            if self.controller.enabled:
                                ctl_state = self.controller.maybe_update(self.global_step)
                                self.loss_fn.variance_weight = ctl_state.variance_weight
                                self.loss_fn.covariance_weight = ctl_state.covariance_weight
                                step_metrics["controller_risk"] = ctl_state.risk
                                step_metrics["controller_variance_weight"] = (
                                    ctl_state.variance_weight
                                )
                                step_metrics["controller_covariance_weight"] = (
                                    ctl_state.covariance_weight
                                )

                            synchronize_device(self.device)
                            batch_time = max(time.perf_counter() - batch_t0, 1e-9)
                            step_metrics.update(
                                {
                                    "learning_rate": lr,
                                    "ema_momentum": momentum,
                                    "grad_norm": grad_norm_val,
                                    "batch_time_s": batch_time,
                                    "samples_per_sec": bsz / batch_time,
                                }
                            )

                            if (
                                self.global_step % cfg.training.log_interval == 0
                                or self.global_step == 1
                            ):
                                mem = measure_memory_mb(self.device)
                                log_row: dict[str, Any] = {
                                    "epoch": epoch,
                                    "step": self.global_step,
                                    "samples_processed": self.samples_processed,
                                    **step_metrics,
                                    "process_max_rss_mb": mem["process_max_rss_mb"],
                                }
                                if mem["accelerator_allocated_mb"] is not None:
                                    log_row["accelerator_allocated_mb"] = mem[
                                        "accelerator_allocated_mb"
                                    ]
                                metric_logger.log(log_row, step=self.global_step)

                    epoch_meters.update(step_metrics, n=float(bsz))

                last_train_metrics = epoch_meters.averages()
                completed_epochs = epoch + 1

                # Validation
                val_loss_for_ckpt = last_train_metrics.get("train_loss", float("inf"))
                if (epoch + 1) % cfg.training.validate_every_n_epochs == 0 or (
                    cfg.training.max_steps is not None
                    and self.global_step >= cfg.training.max_steps
                ):
                    val_res = run_validation(
                        self.model, self.loaders.val, self.loss_fn, cfg, self.device
                    )
                    last_val_metrics = val_res["metrics"]
                    all_warnings = list(val_res["warnings"])
                    for w in all_warnings:
                        self.logger.warning("Collapse diagnostic warning: %s", w)

                    val_log_row: dict[str, Any] = {
                        "epoch": epoch,
                        "step": self.global_step,
                        "samples_processed": self.samples_processed,
                        **last_train_metrics,
                        **last_val_metrics,
                    }
                    metric_logger.log(val_log_row, step=self.global_step)
                    val_loss_for_ckpt = float(last_val_metrics.get("val_loss", val_loss_for_ckpt))

                # Checkpointing
                is_best = val_loss_for_ckpt < self.best_val_loss
                if is_best:
                    self.best_val_loss = val_loss_for_ckpt
                    no_improve_epochs = 0
                else:
                    no_improve_epochs += 1

                latest_path = self.ckpt_dir / "latest.pt"
                save_checkpoint(
                    latest_path,
                    self.model,
                    self.optimizer,
                    self.scheduler,
                    self.ema_scheduler,
                    epoch=epoch,
                    global_step=self.global_step,
                    best_val_loss=self.best_val_loss,
                    config=cfg,
                    scaler=self.scaler,
                    mask_generator=self.mask_gen,
                    dataloader_generator=self.loaders.train_generator,
                    controller=self.controller,
                )
                if is_best:
                    save_checkpoint(
                        self.ckpt_dir / "best.pt",
                        self.model,
                        self.optimizer,
                        self.scheduler,
                        self.ema_scheduler,
                        epoch=epoch,
                        global_step=self.global_step,
                        best_val_loss=self.best_val_loss,
                        config=cfg,
                        scaler=self.scaler,
                        mask_generator=self.mask_gen,
                        dataloader_generator=self.loaders.train_generator,
                        controller=self.controller,
                    )
                if (epoch + 1) % cfg.training.checkpoint_interval == 0:
                    save_checkpoint(
                        self.ckpt_dir / f"epoch_{epoch + 1:04d}.pt",
                        self.model,
                        self.optimizer,
                        self.scheduler,
                        self.ema_scheduler,
                        epoch=epoch,
                        global_step=self.global_step,
                        best_val_loss=self.best_val_loss,
                        config=cfg,
                        scaler=self.scaler,
                        mask_generator=self.mask_gen,
                        dataloader_generator=self.loaders.train_generator,
                        controller=self.controller,
                    )
                    prune_old_checkpoints(self.ckpt_dir, cfg.training.keep_last_n_checkpoints)

                self.logger.info(
                    "Epoch %d/%d | step=%d | train_loss=%.4f | val_loss=%s | lr=%.2e | ema=%.5f",
                    epoch + 1,
                    cfg.training.epochs,
                    self.global_step,
                    last_train_metrics.get("train_loss", float("nan")),
                    f"{last_val_metrics['val_loss']:.4f}"
                    if "val_loss" in last_val_metrics
                    else "n/a",
                    self.scheduler.last_lr,
                    self.ema_scheduler.last_momentum,
                )

                if (
                    cfg.training.early_stopping_patience is not None
                    and no_improve_epochs >= cfg.training.early_stopping_patience
                ):
                    self.logger.info(
                        "Early stopping triggered after %d epochs without val improvement.",
                        no_improve_epochs,
                    )
                    break

            # Export portable model-only weights
            export_model_weights(self.ckpt_dir / "model_only.pt", self.model, cfg)
        finally:
            metric_logger.close()

        # Generate plots from actually recorded metrics
        if cfg.training.save_plots and metric_logger.jsonl_path.exists():
            try:
                from jepa_lite.visualization.curves import plot_training_curves

                plot_training_curves(metric_logger.jsonl_path, self.plots_dir)
            except Exception as exc:
                self.logger.warning("Failed to generate training plots: %s", exc)

        if self.controller.enabled:
            self.controller.write_interventions(self.output_dir / "controller_interventions.jsonl")
        elapsed_s = time.perf_counter() - t_start
        mem_final = measure_memory_mb(self.device)
        summary: dict[str, Any] = {
            "experiment_name": cfg.project.experiment_name,
            "dataset": cfg.data.dataset,
            "split_info": self.splits.split_info,
            "device": str(self.device),
            "precision": cfg.device.precision,
            "completed_epochs": completed_epochs,
            "global_step": self.global_step,
            "samples_processed": self.samples_processed,
            "elapsed_seconds": round(elapsed_s, 3),
            "best_val_loss": None if math.isinf(self.best_val_loss) else self.best_val_loss,
            "final_train_metrics": last_train_metrics,
            "final_val_metrics": last_val_metrics,
            "collapse_warnings": all_warnings,
            "controller": self.controller.summary(),
            "nan_incidents": self.nan_incidents,
            "model_stats": model_stats,
            "memory": mem_final,
            "environment": env_info,
        }
        with (self.output_dir / "summary.json").open("w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

        best_ckpt = self.ckpt_dir / "best.pt"
        latest_ckpt = self.ckpt_dir / "latest.pt"
        return TrainingResult(
            output_dir=self.output_dir,
            best_checkpoint=best_ckpt if best_ckpt.exists() else latest_ckpt,
            latest_checkpoint=latest_ckpt,
            completed_epochs=completed_epochs,
            global_step=self.global_step,
            best_val_loss=self.best_val_loss,
            summary=summary,
        )

    def _save_initial_mask_viz(self) -> None:
        try:
            from jepa_lite.visualization.masks import save_mask_visualization

            batch = next(iter(self.loaders.val))
            images = batch[0] if isinstance(batch, (tuple, list)) else batch
            masks = self.mask_gen.sample(min(images.shape[0], 2), seed=self.config.project.seed)
            save_mask_visualization(
                images[0],
                masks,
                sample_idx=0,
                patch_size=self.config.model.patch_size,
                dataset=self.config.data.dataset,
                output_path=self.masks_dir / "sample_mask.png",
                custom_mean=self.config.data.normalize_mean,
                custom_std=self.config.data.normalize_std,
            )
        except Exception as exc:
            self.logger.warning("Could not save mask visualization: %s", exc)
