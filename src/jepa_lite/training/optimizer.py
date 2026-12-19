"""Optimizer construction with proper weight-decay exclusion and frozen target guarantee."""

from __future__ import annotations

import torch.nn as nn
from torch.optim import Adam, AdamW, Optimizer

from jepa_lite.config import OptimizerConfig
from jepa_lite.models.jepa import JEPAModel

NO_DECAY_KEYWORDS = ("bias", "norm", "pos_embed", "mask_token", "cls_token")


def _should_skip_decay(name: str, param: nn.Parameter) -> bool:
    if param.ndim <= 1:
        return True
    low = name.lower()
    return any(kw in low for kw in NO_DECAY_KEYWORDS)


def build_optimizer(model: JEPAModel, config: OptimizerConfig) -> Optimizer:
    """Create optimizer containing strictly context encoder and predictor parameters."""
    decay_params: list[nn.Parameter] = []
    no_decay_params: list[nn.Parameter] = []

    target_param_ids = {id(p) for p in model.target_encoder.parameters()}

    for branch_name, module in (
        ("context_encoder", model.context_encoder),
        ("predictor", model.predictor),
    ):
        for name, param in module.named_parameters():
            if not param.requires_grad:
                continue
            if id(param) in target_param_ids:
                raise RuntimeError("Target encoder parameter leaked into optimizer groups!")
            full_name = f"{branch_name}.{name}"
            if _should_skip_decay(full_name, param):
                no_decay_params.append(param)
            else:
                decay_params.append(param)

    param_groups = [
        {"params": decay_params, "weight_decay": config.weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]

    betas = (float(config.betas[0]), float(config.betas[1]))
    if config.name == "adamw":
        return AdamW(param_groups, lr=config.learning_rate, betas=betas, eps=config.eps)
    if config.name == "adam":
        return Adam(param_groups, lr=config.learning_rate, betas=betas, eps=config.eps)
    raise ValueError(f"Unsupported optimizer '{config.name}'")
