"""Frozen full-image feature extraction utilities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from jepa_lite.models.jepa import JEPAModel


@dataclass
class ExtractedFeatures:
    """Features and labels extracted from a frozen encoder."""

    features: torch.Tensor  # [M, D]
    labels: torch.Tensor  # [M]


@torch.no_grad()
def extract_features(
    model: JEPAModel,
    dataloader: DataLoader[Any],
    device: torch.device,
    encoder_source: str = "target",
    pool: str = "mean",
    l2_normalize: bool = False,
    max_samples: int | None = None,
) -> ExtractedFeatures:
    """Extract frozen embeddings from a dataloader in bounded batches."""
    was_training = model.training
    encoder = model.get_encoder(encoder_source)
    encoder.eval()

    feat_chunks: list[torch.Tensor] = []
    label_chunks: list[torch.Tensor] = []
    seen = 0

    for batch in dataloader:
        if isinstance(batch, (tuple, list)):
            images, labels = batch[0], batch[1]
        else:
            images = batch
            labels = torch.full((images.shape[0],), -1, dtype=torch.long)

        images = images.to(device)
        feats = encoder.encode_pooled(images, pool=pool)
        if l2_normalize:
            feats = F.normalize(feats, p=2, dim=-1)
        feat_chunks.append(feats.detach().cpu())
        label_chunks.append(torch.as_tensor(labels, dtype=torch.long).cpu())
        seen += images.shape[0]
        if max_samples is not None and seen >= max_samples:
            break

    if was_training:
        model.train()

    if not feat_chunks:
        raise ValueError("Cannot extract features from an empty DataLoader.")

    features = torch.cat(feat_chunks, dim=0)
    labels = torch.cat(label_chunks, dim=0)
    if max_samples is not None:
        features = features[:max_samples]
        labels = labels[:max_samples]
    return ExtractedFeatures(features=features, labels=labels)
