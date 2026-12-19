"""Cosine-similarity nearest-neighbor image retrieval utilities."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def retrieve_nearest_neighbors(
    reference_embeddings: torch.Tensor,
    query_embeddings: torch.Tensor,
    top_k: int = 5,
    exclude_indices: list[int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (top_k_indices, top_k_similarities) for each query embedding."""
    ref = F.normalize(reference_embeddings.float(), p=2, dim=-1)
    qry = F.normalize(query_embeddings.float(), p=2, dim=-1)
    sim = qry @ ref.T
    if exclude_indices is not None:
        for row, col in enumerate(exclude_indices):
            if 0 <= row < sim.shape[0] and 0 <= col < sim.shape[1]:
                sim[row, col] = -float("inf")
    k = min(top_k, ref.shape[0])
    values, indices = sim.topk(k=k, dim=-1, largest=True, sorted=True)
    return indices, values
