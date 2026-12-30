# JEPA-Lite

Lightweight PyTorch implementation of an **image-based Joint Embedding Predictive Architecture (I-JEPA)** for self-supervised representation learning.

The model masks rectangular target blocks out of an image, encodes only the visible context patches, and predicts the **latent embeddings** of the missing blocks produced by a frozen exponential moving average (EMA) target encoder. There is no pixel decoder, no contrastive negative bank, and no use of class labels during pretraining.

> **Scope:** v0.2 (in development) adds verified invariants, collapse-aware adaptive training, and hardware-budget planning on top of the v0.1 I-JEPA implementation (2D images). **I-JEPA** (2D images). Video/temporal prediction (V-JEPA) is documented in [docs/roadmap.md](docs/roadmap.md) only and is not implemented yet. This is an independent project licensed under [Apache-2.0](LICENSE), with no affiliation to Meta, FAIR, or Yann LeCun.

![JEPA-Lite (I-JEPA) Architecture](docs/assets/architecture.png)

---

## Install

Requires Python 3.10+ (3.12 recommended on Apple Silicon) and PyTorch 2.1+.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e .
```

Optional extras:

```bash
pip install -e ".[eval]"       # scikit-learn, scipy
pip install -e ".[dashboard]"  # streamlit, pandas
pip install -e ".[dev]"        # pytest, pytest-cov, ruff, mypy, build, pre-commit
pip install -e ".[notebooks]"  # jupyter, ipykernel
pip install -e ".[export]"     # safetensors safe model export
```

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev,eval]"
```

## Quickstart

```bash
# Check Python, PyTorch, available accelerators (CUDA -> MPS -> CPU), and fwd/bwd compatibility
jepa-lite doctor

# Print exact parameter counts, patch grid, and static memory estimates
jepa-lite inspect --config configs/tiny.yaml

# Run the offline synthetic smoke test (no network required)
jepa-lite smoke --device cpu
```

Train on a CIFAR-10 subset, evaluate with frozen linear probe + k-NN + random baseline, and project embeddings with PCA:

```bash
jepa-lite train \
  --config configs/tiny.yaml \
  --set training.epochs=1 \
  --set data.train_subset=1024 \
  --set data.validation_subset=256

jepa-lite evaluate \
  --checkpoint runs/cifar10-tiny/checkpoints/latest.pt \
  --method all \
  --include-baseline

jepa-lite visualize-embeddings \
  --checkpoint runs/cifar10-tiny/checkpoints/latest.pt \
  --method pca
```

Resume training from an epoch-boundary checkpoint:

```bash
jepa-lite train \
  --config configs/tiny.yaml \
  --resume runs/cifar10-tiny/checkpoints/latest.pt
```

Apple Silicon (8 GB unified memory):

```bash
jepa-lite train --config configs/mac_8gb.yaml --device mps
# Lower-memory / CPU fallback (activation checkpointing, batch_size=2, accum=8):
jepa-lite train --config configs/mac_8gb_low_memory.yaml --device cpu
```

## Masking & Latent Prediction

### Multi-Block Spatial Masking

Default masking samples `K` rectangular target blocks and a larger context rectangle on the patch grid, then subtracts all target indices from the context (`C ∩ T_k = ∅`). Variable-length batches use explicit boolean validity masks so padding never enters self-attention or the loss.

![Multi-block masking example on an 8x8 patch grid](docs/assets/sample_mask.png)

A random patch masking baseline (`--set masking.strategy=random`) is included for ablation comparisons.

### Latent-Space Prediction

The predictor receives projected visible context tokens, their original 2D positions, learned mask tokens, and target positions. It outputs vectors in the target encoder's embedding space — not RGB pixels. Below is actual output from a 5-step MPS smoke run (`jepa-lite predict --checkpoint runs/mps_check/smoke-offline/checkpoints/latest.pt --image examples/images/sample.png`), illustrating early un-converged training (`mean cosine = 0.158`):

![Predicted vs stop-grad target latent embeddings](docs/assets/prediction_comparison.png)

## Measured Performance (Apple M1, 8 GB)

Measured directly with `jepa-lite benchmark --config configs/tiny.yaml --warmup 2 --iterations 5` (macOS 27.0.1 arm64, Python 3.12.16, PyTorch 2.16.0, `batch_size=8`, FP32, `1,715,968` total / `916,352` trainable / `799,616` frozen target params):

![Apple M1 CPU vs MPS benchmark](docs/assets/benchmark_m1.png)

| Device | Forward | Backward | Optimizer | Total Step | Throughput | Process Max RSS | MPS Alloc |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU (`arm64`) | 12.88 ms | 14.70 ms | 5.60 ms | 33.18 ms | 241.13 img/s | 376.89 MiB | — |
| MPS (`Apple M1`) | 19.12 ms | 11.25 ms | 3.97 ms | 34.33 ms | 233.01 img/s | 531.58 MiB | 17.66 MiB |

Static estimates for `configs/tiny.yaml` (`jepa-lite inspect`): `6.624 MiB` parameters + `6.991 MiB` AdamW moments. CUDA has not been benchmarked (unavailable on this host). Real CIFAR-10 accuracy is **not yet measured** because the upstream mirror throttled to ~16–38 kB/s during validation.

## How It Works

Given image $x \in \mathbb{R}^{B \times C \times H \times W}$, visible context patch indices $C$, and $K$ target blocks $\{T_k\}_{k=1}^K$ with $C \cap T_k = \emptyset$:

$$z_C = f_\theta(x_C, P_C)$$

$$z_{T_k} = \mathrm{stop\_grad}\big(\mathrm{norm}(\mathrm{gather}(f_\phi(x), T_k))\big)$$

$$\hat{z}_{T_k} = g_\psi(z_C, P_C, P_{T_k})$$

$$\mathcal{L} = \frac{1}{K}\sum_{k=1}^{K} D(\hat{z}_{T_k}, z_{T_k}), \qquad \phi_t = m_t \phi_{t-1} + (1 - m_t)\theta_t$$

| Tensor | Shape | Notes |
| --- | --- | --- |
| Input images | `[B, C, H, W]` | Single shared spatial transform across both branches |
| Full patch tokens | `[B, N, D]` | `N = (H / P) * (W / P)`, non-overlapping `Conv2d` |
| Context indices / embeddings | `[B, Nc]` / `[B, Nc, D]` | Gathered *before* Transformer self-attention |
| Target indices | `[B, K, Nt]` | Padded with `target_valid_mask` when sizes vary |
| Predicted / target latents | `[B, K, Nt, D]` | Equal weight per block (`block_mean`) or per valid token (`token_mean`) |

Defaults: `smooth_l1` (`beta=1.0`), parameter-free `layer_norm` target normalization, cosine EMA schedule (`0.996 → 1.0`), AdamW with weight decay excluded from biases, norms, positional embeddings, and mask/CLS tokens. `cosine` (`1 - cos`) and `mse` losses, `l2`/`none` target normalization, and optional VICReg-inspired variance/covariance regularizers (disabled by default) are configurable.

## Model Configurations

| Config | Image / Patch | Encoder (`D`, depth, heads) | Predictor (`Dp`, depth, heads) | Batch × Accum | Purpose |
| --- | --- | --- | --- | --- | --- |
| `configs/smoke.yaml` | `32 / 4` | `64`, 2L, 4H | `32`, 1L, 4H | `2 × 1` | Offline CI & synthetic smoke test |
| `configs/tiny.yaml` | `32 / 4` | `128`, 4L, 4H | `64`, 2L, 4H | `8 × 4` | CIFAR-10 / small local runs |
| `configs/mac_8gb.yaml` | `32 / 4` | `128`, 4L, 4H | `64`, 2L, 4H | `8 × 4` | Apple Silicon 8 GB target |
| `configs/mac_8gb_low_memory.yaml` | `32 / 4` | `64`, 3L, 4H | `32`, 1L, 4H | `2 × 8` | Low-memory fallback (ckpt on) |
| `configs/small.yaml` | `64 / 8` | `256`, 6L, 8H | `128`, 3L, 4H | `16 × 2` | Mid-size local research |
| `configs/ijepa.yaml` | `224 / 16` | `384`, 12L, 6H | `192`, 6L, 6H | `32 × 1` | Larger GPU training |

All configs inherit from `configs/base.yaml`, reject unknown keys, validate cross-field constraints (patch divisibility, head dimensions, masking feasibility), and accept `--set section.key=value` overrides. Additional presets: `cifar10.yaml`, `cifar100.yaml`, `custom.yaml` (unlabeled image directory).

## Python API

```python
import torch
from jepa_lite import JEPAModel, load_config
from jepa_lite.data.masking import MultiBlockMaskGenerator

cfg = load_config("configs/tiny.yaml")
model = JEPAModel.from_config(cfg).eval()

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
    )  # [2, 2, Nt, 128] — does not run target_encoder
```

Load a saved checkpoint:

```python
model = JEPAModel.from_checkpoint("runs/cifar10-tiny/checkpoints/latest.pt", device="cpu").eval()
```

## CLI Commands

| Command | Description |
| --- | --- |
| `jepa-lite doctor [--device auto]` | Check Python/PyTorch/OS, devices, precisions, and fwd/bwd pass |
| `jepa-lite inspect --config <cfg>` | Report parameter counts, grid size, and static memory estimates |
| `jepa-lite smoke --device cpu` | Run offline synthetic smoke training (5 optimizer steps) |
| `jepa-lite prepare-data --dataset cifar10 --root ./data` | Download and verify dataset splits |
| `jepa-lite train --config <cfg> [--device d] [--resume ckpt] [--set k=v]` | Self-supervised pretraining |
| `jepa-lite evaluate --checkpoint <ckpt> --method linear\|knn\|diagnostics\|all [--include-baseline]` | Frozen linear probe, chunked cosine k-NN, collapse stats, random baseline |
| `jepa-lite visualize-masks --config <cfg> [--num-samples 2]` | Render 5-panel masking images |
| `jepa-lite visualize-embeddings --checkpoint <ckpt> --method pca\|tsne` | Project frozen embeddings to 2D |
| `jepa-lite extract --checkpoint <ckpt> --input <path> --output out.npy` | Export image embeddings to NumPy |
| `jepa-lite predict --checkpoint <ckpt> --image <img> [--output-plot p.png]` | Predict target-region latent vectors |
| `jepa-lite report --run <dir>` | Print JSON summary and evaluation results |
| `jepa-lite benchmark --config <cfg> [--device d]` | Synchronized forward/backward/step timing & throughput |
| `jepa-lite experiment --suite experiments/ablation.yaml` | Multi-config, multi-seed suite runner with CSV/JSON aggregation |
| `jepa-lite dashboard --run <dir>` | Optional Streamlit UI over recorded run outputs |
| `jepa-lite audit --config <cfg> [--checkpoint <ckpt>] [--output cert.json]` | Invariant audit certificate (leakage, gradient isolation, EMA, padding, masks, determinism, checkpoint integrity); non-zero exit on failure |
| `jepa-lite plan --config <cfg> --ram-gb 8 [--verify]` | Hardware-budget autoconfiguration with predicted epoch time/memory |
| `jepa-lite export --checkpoint <ckpt> --output-dir <dir>` | Safe model-only export (safetensors if installed) + SHA-256 manifest |

## Guarantees & Testing

Run the full quality gate locally:

```bash
ruff check .
ruff format --check .
mypy src/jepa_lite
pytest -q
pytest --cov=jepa_lite --cov-report=term-missing
python -m build
```

What the test suite (`tests/`, 54 tests) specifically verifies:
- **Zero target leakage (`test_no_leakage.py`):** Perturbing hidden target pixels leaves both `context_embeddings` and `predicted_embeddings` unchanged (`atol=1e-6`) while changing `target_embeddings`.
- **Gradient isolation (`test_gradient_flow.py`):** Context encoder and predictor receive gradients; `target_encoder` stays in `eval()` mode, is absent from optimizer parameter groups, has `requires_grad=False`, and receives `grad=None`.
- **EMA math & scheduling (`test_ema.py`):** Exact numeric check (`2.0`/`4.0` at `m=0.9` → `2.2`), boundary momenta `0.0`/`1.0`, cosine/constant schedules, name/shape mismatch errors.
- **Masking (`test_masking.py`):** Bounds, minimum token counts, strict context-target disjointness, non-square grids, determinism, impossible-config rejection.
- **Padding invariance (`test_predictor.py`, `test_losses.py`):** Padded tokens do not alter valid predictor outputs or contribute to loss.
- **Sequential vs. vectorized predictor (`test_predictor.py`):** Matches within `atol=1e-5` in eval mode.
- **Loss & accumulation (`test_training.py`):** Fixed-batch optimization lowers loss; EMA advances only after real optimizer updates.
- **Checkpoints & resume (`test_checkpoint.py`, `test_resume.py`):** Roundtrip output equivalence, format-version checks, model-only export, epoch-boundary resume.
- **Evaluation & collapse (`test_evaluation.py`, `test_collapse.py`):** Linear probe does not mutate encoder weights; k-NN separates clusters with `exclude_self=True`; effective rank and variance distinguish constant, low-rank, and diverse embeddings.

## Run Output Layout

```text
runs/<experiment_name>/
├── config.yaml          # Resolved config snapshot
├── environment.json     # OS, Python, PyTorch, device, memory, git commit
├── metrics.csv          # Tabular metrics
├── metrics.jsonl        # Append-only structured metrics
├── summary.json         # Final run summary and collapse warnings
├── checkpoints/         # latest.pt, best.pt, epoch_XXXX.pt, model_only.pt
├── plots/               # training_loss, validation_loss, lr, ema, variance, erank
├── masks/               # sample_mask.png
├── embeddings/          # embeddings_pca.png
└── evaluation/          # results.json, results.csv, confusion_matrix.png
```

Note on checkpoint safety: full training checkpoints include pickled Python/NumPy/optimizer RNG state and are loaded with `weights_only=False`. Load training checkpoints only from trusted sources; use `model_only.pt` when sharing weights.

## v0.2: Verified, Collapse-Aware Tiny JEPA

- **Audit certificate** — `jepa-lite audit --config configs/tiny.yaml` emits a JSON certificate proving zero target leakage, gradient isolation, exact EMA arithmetic/schedule, padding invariance, mask disjointness across seeds/grids, determinism, and checkpoint SHA-256/config-hash integrity, plus a collapse-diagnostics snapshot. Exit code is non-zero on any failure.
- **Collapse-Aware Adaptive Controller (CAAC)** — opt-in closed-loop training (`configs/caac.yaml`, or `--set controller.enabled=true`): rolling variance / effective-rank / pairwise-cosine monitoring, hysteresis risk levels (normal/watch/intervene), bounded adaptation of variance/covariance regularization weights and EMA offset, and an intervention log (`controller_interventions.jsonl`) recording when it fired and why. `configs/stress.yaml` is a deliberately collapse-prone recipe (no target normalization, high LR, random masking) for testing static vs adaptive training under identical budgets.
- **Hardware planner** — `jepa-lite plan --config configs/tiny.yaml --ram-gb 8 --verify` recommends preset/micro-batch/accumulation/precision for a RAM (and optional time) budget and verifies predictions against a measured benchmark.
- **Hardening** — NaN/Inf guard with incident log, rollback to the last epoch checkpoint and LR reduction; safe model-only export with SHA-256 manifest (`jepa-lite export`).

Measured CIFAR-10 results (journal experiment matrix, pre-registered protocol, 2026-12-21, 4-core CPU VM; 29 logged runs):

| Run | Budget | Linear probe (mean +/- std) |
| --- | --- | ---: |
| Tiny baseline (v0.1, seed 42) | 45k split x 4 epochs | 42.79% (random init 32.15%), k-NN 37.47% |
| Normal static (3 seeds) | 5k subset x 4 epochs | 29.75% +/- 0.04 |
| Stress static (3 seeds) | identical | 29.52% +/- 1.54 |
| Normal + fixed VICReg reg (3 seeds) | identical | 36.94% +/- 1.05 |
| Stress + fixed VICReg reg (3 seeds) | identical | **45.25% +/- 0.42** (worst seed 44.96%) |
| Stress + CAAC default thresholds (3 seeds) | identical | 29.52% (0 interventions, negative result) |
| Stress + CAAC calibrated (3 seeds) | identical | 36.59% +/- 1.02 |
| MAE-lite matched baseline (2 seeds) | identical | 41.70% +/- 0.21 |
| Normal static (3 seeds) | 45k split x 4 epochs | 40.92% +/- 1.31 |
| Normal + fixed VICReg reg (3 seeds) | identical | **47.00% +/- 0.98** |
| Stress + fixed VICReg reg (3 seeds) | identical | 46.93% +/- 0.59 |

Findings, reported as measured including negative results:

- Always-on joint variance/covariance regularization dominates at tiny scale: +15.73 points paired under stress, +7.19 normal, and +6.07 at 9x budget. Neither term works alone; variance-only is harmful under stress (24.33%).
- Ingredient isolation: learning rate alone is the sufficient stress ingredient (high LR + regularization = 45.78% +/- 0.93). Masking style, target normalization and micro-batch size do nothing. Joint regularization unlocks high learning rates by fixing anisotropy; effective-rank ratio tracks accuracy across all conditions (0.12 to 0.51 at small budget, 0.36 to 0.79 at full budget).
- The stress advantage closes at larger budget (paired -0.07), so the effect is early-training acceleration of isotropization, not an asymptotic gap.
- Transfer: CIFAR-100 linear probe 21.96% (stress + regularization) vs about 9.2% static and 9.80% random init. Low-label ordering holds at 1/5/10% labels. Blur and occlusion robustness hold.
- Noise robustness is falsified: under Gaussian noise (sigma 0.1) the regularized model drops 45.51% to 23.50%, below random init (28.21%), while static drops only 30.69% to 27.41%. This caveat is part of the result.
- The adaptive controller only helps once its risk thresholds are calibrated to actually fire, and even then trails fixed regularization.

### How small can it go? Few labels and 1-bit weights (2026-12-30)

Post-hoc test on the full-budget normal + VICReg checkpoint (seed 7,
45k x 4 epochs, no labels in pretraining). Frozen target encoder,
799,616 parameters. Probe is scikit-learn logistic regression on
standardised embeddings, CIFAR-10 test set, 5 label draws for few-shot.

Few labels, total labelled images for the probe:

| Labels per class | Total labels | Test accuracy |
| ---: | ---: | ---: |
| 1 | 10 | 20.93% +/- 1.90 |
| 5 | 50 | 25.27% +/- 1.33 |
| 10 | 100 | 27.96% +/- 0.65 (random encoder 21.57% +/- 1.12) |
| 25 | 250 | 32.62% +/- 0.78 |
| 100 | 1,000 | 36.40% +/- 0.79 (random encoder 30.05% +/- 0.41) |
| 500 | 5,000 | 46.51% +/- 0.32 |
| all | 50,000 | 50.17% |

Weight compression, per-tensor symmetric fake quantization of matrices,
biases and norms kept in fp16, probe trained on 10,000 images.
FP32 encoder is 3,198,464 bytes and probes at 48.68% on this protocol.

| Weights | Encoder size | Probe accuracy |
| --- | ---: | ---: |
| FP32 | 3,198,464 bytes | 48.68% |
| 8-bit | 814,920 bytes | 48.65% |
| 4-bit | 414,536 bytes | 49.19% |
| 2-bit | 214,344 bytes | 40.79% |
| 1-bit sign | 114,248 bytes | 45.30% |

So a 114 KB sign-weight encoder keeps 45.30% against 48.68% FP32, and
4-bit is lossless within probe noise. Honest limits: one checkpoint,
one seed, fake quantization with no packed inference kernel, probe
retrained after quantization, and 2-bit per-tensor is worse than 1-bit
sign here, which says the quantization scheme matters more than bit
count at this scale. Script: `scripts/fewshot_compression.py`.

I-JEPA itself is due to Assran et al. (2023); JEPA-Lite's contribution is verification, collapse-aware adaptation, hardware-budget planning, and robustness evidence at tiny scale. See [RESEARCH.md](RESEARCH.md) for provenance and an honest comparison with related implementations.

Prior work: combining I-JEPA with VICReg is not new. Mo and Tong's C-JEPA (NeurIPS 2024) did that at ImageNet scale, with an invariance term and a projector. JEPA-Lite studies the variance and covariance terms alone at tiny scale and how they interact with learning rate. It is not a reproduction of the full C-JEPA objective. See [RESEARCH.md](RESEARCH.md).

## Limitations

- Decreasing prediction loss alone does not prove useful representations; inspect variance, pairwise cosine similarity, effective rank, and linear probe / k-NN against the random-init baseline.
- Stop-grad, EMA, asymmetric predictor, and target normalization reduce collapse risk empirically but do not guarantee collapse cannot occur.
- Checkpoint resuming is exact at epoch boundaries only (not mid-epoch sampler/accumulation state).
- Running `deterministic: true` on MPS warns on `index_put_with_accumulate_mps` (runs with `warn_only=True`).

## Documentation

- [Architecture](docs/architecture.md) · [Mathematics](docs/mathematics.md) · [Masking](docs/masking.md)
- [Installation](docs/installation.md) · [Training](docs/training.md) · [Evaluation](docs/evaluation.md)
- [Apple Silicon (8 GB)](docs/apple_silicon.md) · [Reproducibility](docs/reproducibility.md) · [Experiments](docs/experiments.md)
- [Research Grounding & Provenance](RESEARCH.md) · [Model Card](MODEL_CARD.md) · [Limitations](docs/limitations.md) · [Troubleshooting](docs/troubleshooting.md) · [Roadmap](docs/roadmap.md)

## References

1. LeCun, Y. (2022). *A Path Towards Autonomous Machine Intelligence*. OpenReview. https://openreview.net/forum?id=BZ5a1r-kVsf
2. Assran, M., Duval, Q., Misra, I., Bojanowski, P., Vincent, P., Rabbat, M., LeCun, Y., & Ballas, N. (2023). *Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture* (I-JEPA). CVPR 2023 / [arXiv:2301.08243](https://arxiv.org/abs/2301.08243).
3. Dosovitskiy, A., et al. (2020). *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale* (ViT). [arXiv:2010.11929](https://arxiv.org/abs/2010.11929).
4. Grill, J.-B., et al. (2020). *Bootstrap Your Own Latent: A New Approach to Self-Supervised Learning* (BYOL). [arXiv:2006.07733](https://arxiv.org/abs/2006.07733).
5. Caron, M., et al. (2021). *Emerging Properties in Self-Supervised Vision Transformers* (DINO). [arXiv:2104.14294](https://arxiv.org/abs/2104.14294).
6. Bardes, A., Ponce, J., & LeCun, Y. (2021). *VICReg: Variance-Invariance-Covariance Regularization for Self-Supervised Learning*. [arXiv:2105.04906](https://arxiv.org/abs/2105.04906).
7. He, K., et al. (2021). *Masked Autoencoders Are Scalable Vision Learners* (MAE). [arXiv:2111.06377](https://arxiv.org/abs/2111.06377).
8. Bardes, A., Garrido, Q., Ponce, J., Chen, X., Rabbat, M., LeCun, Y., Assran, M., & Ballas, N. (2024). *Revisiting Feature Prediction for Learning Visual Representations from Video* (V-JEPA). [arXiv:2404.08471](https://arxiv.org/abs/2404.08471).

9. Mo, S., & Tong, S. (2024). *Connecting Joint-Embedding Predictive Architecture with Contrastive Self-supervised Learning* (C-JEPA). NeurIPS 2024 / [arXiv:2410.19560](https://arxiv.org/abs/2410.19560).

## License & Citation

Licensed under the [Apache License, Version 2.0](LICENSE). See [CITATION.cff](CITATION.cff) and [CONTRIBUTING.md](CONTRIBUTING.md).
