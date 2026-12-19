"""Inference module exports."""

from jepa_lite.inference.extract import extract_path_embeddings, load_image_tensor
from jepa_lite.inference.predict import predict_image_latents

__all__ = [
    "extract_path_embeddings",
    "load_image_tensor",
    "predict_image_latents",
]
