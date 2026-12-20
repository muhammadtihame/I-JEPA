# Changelog

All notable changes to JEPA-Lite are documented here.

## [0.2.0] - Unreleased

### Added
- `jepa-lite audit`: invariant audit certificate (zero target leakage, gradient isolation, exact EMA, padding invariance, mask disjointness, determinism, checkpoint SHA-256/config-hash integrity, collapse snapshot) as JSON with non-zero exit on failure.
- Collapse-Aware Adaptive Controller (CAAC): rolling variance/effective-rank/cosine monitoring, hysteresis risk levels, bounded adaptation of variance/covariance regularization weights and EMA offset, intervention logging (`controller_interventions.jsonl`); disabled by default (`controller.enabled`), with `configs/caac.yaml` and collapse-prone `configs/stress.yaml`.
- `jepa-lite plan`: hardware-budget autoconfiguration (RAM/time budget -> preset, micro-batch, accumulation, precision) with optional measured verification.
- `jepa-lite export`: safe model-only export (safetensors when installed) with SHA-256 manifest and JSON config.
- NaN/Inf guard: incident log (`incidents.jsonl`), rollback to last epoch checkpoint, LR-scale reduction, configurable incident budget.

### Fixed
- Project URLs in `pyproject.toml` now point to github.com/muhammadtihame/I-JEPA.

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
