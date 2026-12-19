# JEPA-Lite — Learning to Predict the World

*"Learn representations by predicting what cannot be seen."*

An independent, lightweight, modular, and hardware-efficient PyTorch implementation of the **Joint Embedding Predictive Architecture (JEPA)** for self-supervised visual representation learning.

> **Disclaimer:** JEPA-Lite is an independent educational and research-oriented framework inspired by Yann LeCun's JEPA research and I-JEPA. It is not affiliated with, endorsed by, or reproducing official results of Meta, FAIR, or any external research organization.

## What JEPA Is (and Is Not)

- **What it is:** A non-generative, self-supervised architecture that encodes visible context patches and predicts the **latent representations** of masked target blocks produced by a slowly updated Exponential Moving Average (EMA) target encoder.
- **What it is not:**
  - Not a pixel-reconstruction autoencoder (no decoder predicting RGB pixels, unlike MAE).
  - Not a contrastive method requiring negative pairs or heavy view-invariance augmentations.
  - Not a generative image model.
  - Not a supervised classifier — labels are strictly excluded from pretraining and used only for downstream evaluation (`linear probe`, `k-NN`).

## System Architecture

```mermaid
flowchart TB
    IMG["Input Image [B, C, H, W]"] --> TF["Shared Spatial Transform"]
    TF --> CTX_PE["Patch Embedding (Non-Overlapping Conv2d)"]
    TF --> TGT_PE["Patch Embedding (Full Image)"]

    CTX_PE --> GATHER_C["Gather Visible Context Patches (Before Attention)"]
    GATHER_C --> CTX_ENC["Context Encoder (ViT, Trainable)"]
    CTX_ENC --> Z_C["Context Tokens z_C [B, Nc, D]"]

    TGT_PE --> TGT_ENC["Target Encoder (ViT, EMA, No Gradients, Eval Mode)"]
    TGT_ENC --> GATHER_T["Gather Target Blocks + Stop-Grad + Normalize"]
    GATHER_T --> Z_T["Target Latents z_Tk [B, K, Nt, D]"]

    Z_C --> PRED["Predictor Transformer (D → Dp → D)"]
    MASK["Learned Mask Tokens + Target Pos Embeds"] --> PRED
    PRED --> Z_HAT["Predicted Latents z_hat_Tk [B, K, Nt, D]"]

    Z_HAT --> LOSS["Representation Loss (Smooth L1 / Cosine / MSE)"]
    Z_T --> LOSS
    LOSS --> OPT["Backprop: Context Encoder + Predictor Only"]
    OPT --> EMA["EMA Update: phi ← m·phi + (1−m)·theta"]
    EMA -.-> TGT_ENC
```

## Mathematical Formulation

Given an image $x$, visible context indices $C$, and $K$ target patch blocks $\{T_k\}_{k=1}^K$ with $C \cap T_k = \emptyset$:

$$z_C = f_\theta(x_C, P_C)$$

$$z_{T_k} = \mathrm{stop\_grad}\big(\mathrm{norm}(\mathrm{gather}(f_\phi(x), T_k))\big)$$

$$\hat{z}_{T_k} = g_\psi(z_C, P_C, P_{T_k})$$

$$\mathcal{L} = \frac{1}{K} \sum_{k=1}^{K} D(\hat{z}_{T_k}, z_{T_k}), \qquad \phi_t = m_t \phi_{t-1} + (1 - m_t)\theta_t$$

Default objective: Smooth L1 loss (`beta=1.0`) with parameter-free `layer_norm` target normalization and cosine EMA schedule (`0.996 → 1.0`). Cosine distance (`1 - cos`) and MSE are also supported.

## Key Features

- **Leakage-free Context Encoder:** Visible patch tokens are gathered *before* any self-attention layer. Verified by unit tests proving target pixel perturbations do not affect context or predicted embeddings.
- **Stop-Grad EMA Target Encoder:** Permanently frozen from autograd, kept in `eval()` mode even when `model.train()` is called, excluded from optimizer parameter groups, updated strictly after real optimizer updates.
- **Asymmetric Predictor:** Supports both sequential (low-memory) and vectorized target-block prediction with verified equivalence.
- **Spatial Multi-Block Masking:** Configurable rectangular target and context blocks, non-square grids, bounded retries, strict context-target disjointness, validity masks, and a random-masking ablation baseline.
- **Collapse Detection:** Tracks image-level and token-level mean variance, near-constant dimension fraction, pairwise cosine similarity, off-diagonal covariance norm, and SVD effective rank.
- **Full Reproducibility & Checkpointing:** Atomic checkpoint saving (`latest.pt`, `best.pt`, periodic, `model_only.pt`), RNG state capture (Python/NumPy/PyTorch/mask/DataLoader), epoch-boundary resuming.
- **Downstream Evaluation:** Frozen linear probe (val-tuned hyperparameters), chunked cosine k-NN, random-initialization baseline, nearest-neighbor retrieval, and confusion matrices.
- **Hardware Portable:** Automatic CUDA → MPS → CPU selection with explicit Apple Silicon 8 GB configs.

## Installation

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e .
```

Full development, evaluation, dashboard, and notebook extras:

```bash
pip install -e ".[dev,eval,dashboard,notebooks]"
```

### Windows (PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev,eval]"
```

## Quickstart

```bash
# 1. Inspect hardware & compatibility
jepa-lite doctor

# 2. Inspect model parameters & static memory
jepa-lite inspect --config configs/tiny.yaml

# 3. Run offline synthetic smoke test (no network required)
jepa-lite smoke --device cpu

# 4. Train on a real CIFAR-10 subset
jepa-lite train \
  --config configs/tiny.yaml \
  --set training.epochs=1 \
  --set data.train_subset=1024 \
  --set data.validation_subset=256

# 5. Evaluate checkpoint (linear probe + k-NN + collapse diagnostics)
jepa-lite evaluate \
  --checkpoint runs/cifar10-tiny/checkpoints/latest.pt \
  --method all

# 6. Visualize embeddings (PCA) and masks
jepa-lite visualize-embeddings \
  --checkpoint runs/cifar10-tiny/checkpoints/latest.pt \
  --method pca

jepa-lite visualize-masks --config configs/tiny.yaml
```

## Apple Silicon (8 GB Unified Memory)

Use the dedicated memory-conscious configurations:

```bash
jepa-lite train --config configs/mac_8gb.yaml --device mps
# Or lower-memory fallback:
jepa-lite train --config configs/mac_8gb_low_memory.yaml --device cpu
```

See [docs/apple_silicon.md](docs/apple_silicon.md) for troubleshooting MPS operators and memory pressure.

## Python API

```python
import torch
from jepa_lite import JEPAModel, load_config
from jepa_lite.data.masking import MultiBlockMaskGenerator

config = load_config("configs/tiny.yaml")
model = JEPAModel.from_config(config)
model.eval()

images = torch.randn(2, 3, 32, 32)
with torch.no_grad():
    features = model.encode(images, pool="mean")  # [2, 128]

mask_gen = MultiBlockMaskGenerator(model.grid_size, num_target_blocks=2)
masks = mask_gen.sample(2, seed=42)
with torch.no_grad():
    pred = model.predict(
        images,
        context_indices=masks.context_indices,
        target_indices=masks.target_indices,
        context_valid_mask=masks.context_valid_mask,
        target_valid_mask=masks.target_valid_mask,
    )
```

## CLI Reference

| Command | Purpose |
| --- | --- |
| `jepa-lite doctor` | Probe Python, PyTorch, hardware, precision, and forward/backward compatibility |
| `jepa-lite inspect --config <cfg>` | Report parameter counts, patch grid, and static memory estimates |
| `jepa-lite smoke --device cpu` | Run offline synthetic smoke training |
| `jepa-lite prepare-data --dataset cifar10` | Download and verify dataset splits |
| `jepa-lite train --config <cfg> [--set k=v] [--resume ckpt]` | Self-supervised JEPA pretraining |
| `jepa-lite evaluate --checkpoint <ckpt> --method all` | Linear probe, k-NN, diagnostics, optional baseline |
| `jepa-lite visualize-masks --config <cfg>` | Render multi-block masking panels |
| `jepa-lite visualize-embeddings --checkpoint <ckpt> --method pca` | Render 2D PCA / t-SNE embedding projection |
| `jepa-lite extract --checkpoint <ckpt> --input <path> --output out.npy` | Export image embeddings |
| `jepa-lite predict --checkpoint <ckpt> --image <img>` | Predict target-region latent tensors |
| `jepa-lite report --run <dir>` | Print JSON summary and evaluation results |
| `jepa-lite benchmark --config <cfg>` | Synchronized forward/backward/step latency benchmark |
| `jepa-lite experiment --suite experiments/ablation.yaml` | Run multi-config/multi-seed ablation suite |
| `jepa-lite dashboard --run <dir>` | Launch optional local Streamlit research dashboard |

## Documentation

- [Architecture Guide](docs/architecture.md)
- [Mathematical Specification](docs/mathematics.md)
- [Installation Guide](docs/installation.md)
- [Training Guide](docs/training.md)
- [Evaluation Guide](docs/evaluation.md)
- [Masking Strategy](docs/masking.md)
- [Apple Silicon Guide](docs/apple_silicon.md)
- [Reproducibility](docs/reproducibility.md)
- [Experiments & Ablations](docs/experiments.md)
- [Research Notes & Bibliography](docs/research_notes.md)
- [Troubleshooting](docs/troubleshooting.md)
- [Limitations](docs/limitations.md)
- [Research Roadmap](docs/roadmap.md)
- [Model Card](MODEL_CARD.md)

## Research References

1. LeCun, Y. (2022). *A Path Towards Autonomous Machine Intelligence*. OpenReview. https://openreview.net/forum?id=BZ5a1r-kVsf
2. Assran, M., Duval, Q., Misra, I., Bojanowski, P., Vincent, P., Rabbat, M., LeCun, Y., & Ballas, N. (2023). *Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture* (I-JEPA). CVPR 2023 / arXiv:2301.08243. https://arxiv.org/abs/2301.08243
3. Dosovitskiy, A., et al. (2020). *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale* (ViT). arXiv:2010.11929. https://arxiv.org/abs/2010.11929
4. Grill, J.-B., et al. (2020). *Bootstrap Your Own Latent: A New Approach to Self-Supervised Learning* (BYOL). arXiv:2006.07733. https://arxiv.org/abs/2006.07733
5. Caron, M., et al. (2021). *Emerging Properties in Self-Supervised Vision Transformers* (DINO). arXiv:2104.14294. https://arxiv.org/abs/2104.14294
6. Bardes, A., Ponce, J., & LeCun, Y. (2021). *VICReg: Variance-Invariance-Covariance Regularization for Self-Supervised Learning*. arXiv:2105.04906. https://arxiv.org/abs/2105.04906
7. He, K., et al. (2021). *Masked Autoencoders Are Scalable Vision Learners* (MAE). arXiv:2111.06377. https://arxiv.org/abs/2111.06377
8. Bardes, A., et al. (2024). *Revisiting Feature Prediction for Learning Visual Representations from Video* (V-JEPA). arXiv:2404.08471. https://arxiv.org/abs/2404.08471

## License & Citation

Released under the [Apache-2.0 License](LICENSE). See [CITATION.cff](CITATION.cff) for citation metadata and [CONTRIBUTING.md](CONTRIBUTING.md) for contribution guidelines.
