# Changelog

All notable changes to JEPA-Lite are documented here.

## [0.1.0] - 2026-12-19

### Added
- Native PyTorch `ViTEncoder` with non-overlapping `Conv2d` patch embedding, 2D sine-cosine and learned positional embeddings (with bicubic interpolation), Pre-LN Transformer blocks, optional stochastic depth, and activation checkpointing.
- Leakage-free masked context encoding (visible patch tokens gathered before self-attention).
- Frozen EMA `target_encoder` kept permanently in `eval()` mode and excluded from optimizer parameter groups.
- Lightweight `JEPAPredictor` supporting both sequential (low-memory) and vectorized target-block prediction with key-padding masks.
- Spatial `MultiBlockMaskGenerator` and `RandomMaskGenerator` baseline with strict context-target disjointness and bounded retry loops.
- `JEPALoss` supporting Smooth L1, cosine distance, and MSE over valid tokens with optional disabled-by-default VICReg-inspired regularizers.
- Complete `JEPATrainer` with gradient accumulation, AMP/GradScaler safety, cosine LR/EMA schedules, NaN/Inf detection, atomic checkpointing, epoch-boundary resuming, and validation.
- Evaluation suite: frozen linear probe, chunked cosine k-NN, random-initialization baseline, nearest-neighbor retrieval, and collapse diagnostics (variance, pairwise cosine, off-diagonal covariance, SVD effective rank).
- Matplotlib visualization suite (mask panels, training curves, PCA/t-SNE embeddings, confusion matrix, latent prediction heatmaps).
- Full installable CLI (`doctor`, `inspect`, `smoke`, `prepare-data`, `train`, `evaluate`, `visualize-masks`, `visualize-embeddings`, `extract`, `predict`, `report`, `benchmark`, `experiment`, `dashboard`).
- Optional Streamlit dashboard reading real experiment artifacts.
- Unit, gradient-isolation, information-leakage, EMA, checkpoint/resume, and end-to-end tests.
- Apple Silicon 8 GB memory-conscious configurations (`mac_8gb.yaml`, `mac_8gb_low_memory.yaml`).
