"""Frozen linear probe evaluation with validation-based hyperparameter selection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from jepa_lite.evaluation.feature_extraction import ExtractedFeatures, extract_features
from jepa_lite.models.jepa import JEPAModel


@dataclass
class LinearProbeResult:
    """Metrics from a frozen linear probe evaluation."""

    test_accuracy: float
    test_loss: float
    val_accuracy: float
    val_loss: float
    best_lr: float
    best_weight_decay: float
    num_classes: int
    per_class_accuracy: dict[str, float]
    confusion_matrix: list[list[int]]
    encoder_source: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "test_accuracy": self.test_accuracy,
            "test_loss": self.test_loss,
            "val_accuracy": self.val_accuracy,
            "val_loss": self.val_loss,
            "best_lr": self.best_lr,
            "best_weight_decay": self.best_weight_decay,
            "num_classes": self.num_classes,
            "per_class_accuracy": self.per_class_accuracy,
            "confusion_matrix": self.confusion_matrix,
            "encoder_source": self.encoder_source,
        }


def _compute_confusion_matrix(
    preds: torch.Tensor, targets: torch.Tensor, num_classes: int
) -> tuple[list[list[int]], dict[str, float]]:
    cm = torch.zeros((num_classes, num_classes), dtype=torch.long)
    for t, p in zip(targets.tolist(), preds.tolist(), strict=True):
        if 0 <= t < num_classes and 0 <= p < num_classes:
            cm[t, p] += 1
    per_class: dict[str, float] = {}
    for c in range(num_classes):
        total = int(cm[c].sum().item())
        per_class[str(c)] = float(cm[c, c].item()) / float(total) if total > 0 else 0.0
    return cm.tolist(), per_class


def _train_single_probe(
    train_feats: ExtractedFeatures,
    val_feats: ExtractedFeatures,
    num_classes: int,
    lr: float,
    weight_decay: float,
    epochs: int,
    batch_size: int,
    seed: int,
) -> tuple[nn.Linear, float, float]:
    g = torch.Generator().manual_seed(seed)
    feat_dim = train_feats.features.shape[1]
    head = nn.Linear(feat_dim, num_classes)
    nn.init.normal_(head.weight, mean=0.0, std=0.01)
    nn.init.zeros_(head.bias)

    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss()

    ds = TensorDataset(train_feats.features, train_feats.labels)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, generator=g)

    head.train()
    for _ in range(epochs):
        for x, y in loader:
            valid = y >= 0
            if not valid.any():
                continue
            opt.zero_grad(set_to_none=True)
            loss = criterion(head(x[valid]), y[valid])
            loss.backward()
            opt.step()

    head.eval()
    with torch.no_grad():
        vx = val_feats.features
        vy = val_feats.labels
        v_valid = vy >= 0
        if v_valid.any():
            logits = head(vx[v_valid])
            v_loss = float(criterion(logits, vy[v_valid]).item())
            v_acc = float((logits.argmax(dim=-1) == vy[v_valid]).float().mean().item())
        else:
            v_loss = float("nan")
            v_acc = 0.0
    return head, v_acc, v_loss


def evaluate_linear_probe(
    model: JEPAModel,
    train_loader: DataLoader[Any],
    val_loader: DataLoader[Any],
    test_loader: DataLoader[Any],
    num_classes: int,
    device: torch.device,
    encoder_source: str = "target",
    pool: str = "mean",
    epochs: int = 20,
    batch_size: int = 64,
    lr_candidates: list[float] | None = None,
    weight_decay_candidates: list[float] | None = None,
    seed: int = 42,
) -> LinearProbeResult:
    """Freeze encoder, extract features, tune linear head on val, report on test."""
    # Ensure encoder weights are strictly frozen
    encoder = model.get_encoder(encoder_source)
    orig_req_grad = {n: p.requires_grad for n, p in encoder.named_parameters()}
    for p in encoder.parameters():
        p.requires_grad_(False)
    encoder.eval()

    try:
        train_feats = extract_features(
            model, train_loader, device, encoder_source=encoder_source, pool=pool
        )
        val_feats = extract_features(
            model, val_loader, device, encoder_source=encoder_source, pool=pool
        )
        test_feats = extract_features(
            model, test_loader, device, encoder_source=encoder_source, pool=pool
        )
    finally:
        for n, p in encoder.named_parameters():
            p.requires_grad_(orig_req_grad[n])

    # Standardize features using training split statistics only
    mean = train_feats.features.mean(dim=0, keepdim=True)
    std = train_feats.features.std(dim=0, keepdim=True, unbiased=False).clamp(min=1e-6)
    train_std = ExtractedFeatures((train_feats.features - mean) / std, train_feats.labels)
    val_std = ExtractedFeatures((val_feats.features - mean) / std, val_feats.labels)
    test_std = ExtractedFeatures((test_feats.features - mean) / std, test_feats.labels)

    lrs = lr_candidates or [1e-3, 1e-2, 5e-2]
    wds = weight_decay_candidates or [0.0, 1e-4]

    best_head: nn.Linear | None = None
    best_val_acc = -1.0
    best_val_loss = float("inf")
    best_lr = lrs[0]
    best_wd = wds[0]

    for lr in lrs:
        for wd in wds:
            head, v_acc, v_loss = _train_single_probe(
                train_std, val_std, num_classes, lr, wd, epochs, batch_size, seed
            )
            if (v_acc > best_val_acc) or (v_acc == best_val_acc and v_loss < best_val_loss):
                best_head = head
                best_val_acc = v_acc
                best_val_loss = v_loss
                best_lr = lr
                best_wd = wd

    assert best_head is not None
    criterion = nn.CrossEntropyLoss()
    best_head.eval()
    with torch.no_grad():
        t_valid = test_std.labels >= 0
        t_logits = best_head(test_std.features[t_valid])
        t_targets = test_std.labels[t_valid]
        t_loss = float(criterion(t_logits, t_targets).item())
        t_preds = t_logits.argmax(dim=-1)
        t_acc = float((t_preds == t_targets).float().mean().item())
        cm, per_class = _compute_confusion_matrix(t_preds, t_targets, num_classes)

    return LinearProbeResult(
        test_accuracy=t_acc,
        test_loss=t_loss,
        val_accuracy=best_val_acc,
        val_loss=best_val_loss,
        best_lr=best_lr,
        best_weight_decay=best_wd,
        num_classes=num_classes,
        per_class_accuracy=per_class,
        confusion_matrix=cm,
        encoder_source=encoder_source,
    )
