"""Chunked cosine k-nearest-neighbor evaluation over frozen embeddings."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from jepa_lite.evaluation.feature_extraction import extract_features
from jepa_lite.models.jepa import JEPAModel


@dataclass
class KNNResult:
    """Results from cosine-similarity k-NN classification."""

    accuracy: float
    k: int
    temperature: float
    num_reference: int
    num_query: int
    encoder_source: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "accuracy": self.accuracy,
            "k": self.k,
            "temperature": self.temperature,
            "num_reference": self.num_reference,
            "num_query": self.num_query,
            "encoder_source": self.encoder_source,
        }


def knn_classify(
    ref_features: torch.Tensor,
    ref_labels: torch.Tensor,
    query_features: torch.Tensor,
    query_labels: torch.Tensor,
    k: int = 20,
    temperature: float = 0.07,
    chunk_size: int = 256,
    exclude_self: bool = False,
) -> float:
    """Run chunked cosine-similarity weighted k-NN classification."""
    if ref_features.ndim != 2 or query_features.ndim != 2:
        raise ValueError("ref_features and query_features must be 2D tensors")
    if ref_features.shape[0] == 0 or query_features.shape[0] == 0:
        raise ValueError("Reference and query sets must be non-empty")

    ref_valid = ref_labels >= 0
    query_valid = query_labels >= 0
    ref_f = F.normalize(ref_features[ref_valid].float(), p=2, dim=-1)
    ref_y = ref_labels[ref_valid].long()
    qry_f = F.normalize(query_features[query_valid].float(), p=2, dim=-1)
    qry_y = query_labels[query_valid].long()

    num_ref = ref_f.shape[0]
    num_qry = qry_f.shape[0]
    if num_ref == 0 or num_qry == 0:
        raise ValueError("No labeled samples available for k-NN evaluation")

    eff_k = min(k, num_ref - 1 if exclude_self and num_ref > 1 else num_ref)
    num_classes = int(max(ref_y.max().item(), qry_y.max().item()) + 1)

    correct = 0
    for start in range(0, num_qry, chunk_size):
        end = min(start + chunk_size, num_qry)
        q_chunk = qry_f[start:end]
        sim = q_chunk @ ref_f.T  # [chunk, num_ref]

        if exclude_self and num_ref == num_qry:
            diag_rows = torch.arange(end - start)
            diag_cols = torch.arange(start, end)
            sim[diag_rows, diag_cols] = -float("inf")

        top_sim, top_idx = sim.topk(k=eff_k, dim=-1, largest=True, sorted=True)
        weights = torch.exp(top_sim / max(temperature, 1e-6))
        nn_labels = ref_y[top_idx]  # [chunk, eff_k]

        one_hot = F.one_hot(nn_labels, num_classes=num_classes).float()
        scores = (one_hot * weights.unsqueeze(-1)).sum(dim=1)
        preds = scores.argmax(dim=-1)
        correct += int((preds == qry_y[start:end]).sum().item())

    return float(correct) / float(num_qry)


def evaluate_knn(
    model: JEPAModel,
    train_loader: DataLoader[Any],
    query_loader: DataLoader[Any],
    device: torch.device,
    k: int = 20,
    temperature: float = 0.07,
    encoder_source: str = "target",
    pool: str = "mean",
    chunk_size: int = 256,
    exclude_self: bool = False,
) -> KNNResult:
    """Extract reference and query embeddings and compute k-NN accuracy."""
    ref = extract_features(model, train_loader, device, encoder_source=encoder_source, pool=pool)
    qry = extract_features(model, query_loader, device, encoder_source=encoder_source, pool=pool)
    acc = knn_classify(
        ref.features,
        ref.labels,
        qry.features,
        qry.labels,
        k=k,
        temperature=temperature,
        chunk_size=chunk_size,
        exclude_self=exclude_self,
    )
    return KNNResult(
        accuracy=acc,
        k=k,
        temperature=temperature,
        num_reference=int(ref.features.shape[0]),
        num_query=int(qry.features.shape[0]),
        encoder_source=encoder_source,
    )
