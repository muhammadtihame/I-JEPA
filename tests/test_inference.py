"""Inference API tests (encode, predict, file extraction)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image

from jepa_lite.config import JEPAConfig
from jepa_lite.inference.extract import extract_path_embeddings
from jepa_lite.inference.predict import predict_image_latents
from jepa_lite.training.trainer import JEPATrainer


def test_inference_extract_and_predict_from_checkpoint(
    smoke_config: JEPAConfig, tmp_path: Path
) -> None:
    smoke_config.training.save_plots = False
    smoke_config.training.save_mask_visualizations = False
    res = JEPATrainer(smoke_config).fit()

    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    for i in range(3):
        arr = np.random.default_rng(i).integers(0, 255, size=(32, 32, 3), dtype=np.uint8)
        Image.fromarray(arr).save(img_dir / f"sample_{i}.png")

    out_npy = tmp_path / "emb.npy"
    feats, paths = extract_path_embeddings(
        res.latest_checkpoint, img_dir, device="cpu", output_path=out_npy
    )
    assert feats.shape == (3, smoke_config.model.embed_dim)
    assert len(paths) == 3
    assert out_npy.exists()

    pred = predict_image_latents(
        res.latest_checkpoint, img_dir / "sample_0.png", device="cpu", compare_target=True
    )
    assert "predicted_embeddings" in pred
    assert "mean_cosine_similarity" in pred
    assert torch.isfinite(pred["predicted_embeddings"]).all()
