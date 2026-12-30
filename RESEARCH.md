# Research Grounding — JEPA-Lite

## Provenance Classification

| Component | Classification | Notes |
| --- | --- | --- |
| Multi-block spatial masking (large context, rectangular target blocks) | Inspired by I-JEPA | Adapted with configurable scales/min-tokens for small grids (e.g., 8×8 on CIFAR-10). |
| Stop-grad EMA target encoder + asymmetric predictor | Inspired by I-JEPA / BYOL | Exact copy init, permanent `eval()` mode, cosine EMA schedule `0.996 → 1.0`. |
| Parameter-free LayerNorm target normalization | Inspired by I-JEPA | Configurable (`layer_norm`, `l2`, `none`). |
| Smooth L1 default loss (`beta=1.0`) | Lightweight adaptation | Original I-JEPA uses L2 loss on normalized target features; `mse` and `cosine` are also implemented. |
| Sequential target-block prediction | Engineering optimization | Reduces peak memory on 8 GB devices; verified equivalent to vectorized mode. |
| Random patch masking baseline | Ablation baseline | Provided strictly to compare against spatial multi-block masking. |
| VICReg-inspired variance/covariance regularization | Optional experimental hybrid | Disabled by default (`0.0`); enabling diverges from faithful I-JEPA. |
| SVD effective rank & collapse warnings | Independent diagnostic | Monitors representation diversity beyond prediction loss. |
| Invariant audit certificate (`jepa-lite audit`) | **Ours (v0.2)** | Machine-readable proof checks: leakage, gradient isolation, EMA exactness, padding invariance, mask disjointness, determinism, checkpoint integrity. |
| Collapse-Aware Adaptive Controller (CAAC) | **Ours (v0.2)** | Closed-loop adaptation of regularization weights + EMA offset from rolling collapse-risk statistics with hysteresis and intervention logging. |
| Hardware-budget planner (`jepa-lite plan`) | **Ours (v0.2)** | RAM/time-budget autoconfiguration with measured verification. |
| NaN/Inf guard with rollback + incident log | **Ours (v0.2)** | Training hardening; rollback to last epoch checkpoint, LR-scale reduction. |
| Safe export + SHA-256 manifest | **Ours (v0.2)** | Safetensors model-only export bound to config hash. |

## Verified Bibliography

**Prior work:** Mo and Tong, *Connecting Joint-Embedding Predictive Architecture with Contrastive Self-supervised Learning* (C-JEPA, NeurIPS 2024), already combines I-JEPA with VICReg. [Conference paper](https://papers.neurips.cc/paper_files/paper/2024/file/04a80267ad46fc730011f8760f265054-Paper-Conference.pdf). The JEPA-Lite experiment proposed here isolates variance and covariance penalties at tiny scale and measures their interaction with learning rate. This is a narrower investigation, not a claim to have invented the combination. The implementation is not a reproduction of the full C-JEPA objective.

1. **LeCun, Y. (2022).** *A Path Towards Autonomous Machine Intelligence.* OpenReview. https://openreview.net/forum?id=BZ5a1r-kVsf
2. **Assran, M., Duval, Q., Misra, I., Bojanowski, P., Vincent, P., Rabbat, M., LeCun, Y., & Ballas, N. (2023).** *Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture.* CVPR 2023 / arXiv:2301.08243. https://arxiv.org/abs/2301.08243
3. **Dosovitskiy, A., et al. (2020).** *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale.* arXiv:2010.11929. https://arxiv.org/abs/2010.11929
4. **Grill, J.-B., et al. (2020).** *Bootstrap Your Own Latent: A New Approach to Self-Supervised Learning.* arXiv:2006.07733. https://arxiv.org/abs/2006.07733
5. **Caron, M., et al. (2021).** *Emerging Properties in Self-Supervised Vision Transformers.* arXiv:2104.14294. https://arxiv.org/abs/2104.14294
6. **Bardes, A., Ponce, J., & LeCun, Y. (2021).** *VICReg: Variance-Invariance-Covariance Regularization for Self-Supervised Learning.* arXiv:2105.04906. https://arxiv.org/abs/2105.04906
7. **He, K., et al. (2021).** *Masked Autoencoders Are Scalable Vision Learners.* arXiv:2111.06377. https://arxiv.org/abs/2111.06377
8. **Bardes, A., Garrido, Q., Ponce, J., Chen, X., Rabbat, M., LeCun, Y., Assran, M., & Ballas, N. (2024).** *Revisiting Feature Prediction for Learning Visual Representations from Video.* arXiv:2404.08471. https://arxiv.org/abs/2404.08471

## Comparison Against Related Paradigms

- **Pixel-space reconstruction (MAE):** Reconstructs raw RGB patches, spending capacity on unpredictable high-frequency texture. JEPA-Lite predicts abstract latent vectors instead.
- **Generative modeling:** Models explicit data likelihood/distribution in pixel space. JEPA-Lite is non-generative and deterministic at inference time.
- **Contrastive SSL:** Pulls augmented views together and pushes negatives apart. JEPA-Lite uses no negative pairs and relies on spatial prediction instead.
- **Non-contrastive view invariance (BYOL/DINO/VICReg):** Matches two full transformed views of the same image. JEPA-Lite predicts missing *spatial regions* from a single shared transformed image, preserving spatial coordinates.

## Comparison With Related Implementations (checked 2026-12-20)

Hedged, dated snapshot; "to our knowledge" applies to every uniqueness
statement. JEPA-Lite does **not** claim to invent I-JEPA or to be the only
lightweight JEPA.

| Project | Focus / scale | Hardware | Guarantees / collapse handling |
| --- | --- | --- | --- |
| facebookresearch/ijepa (Meta, official, archived) | I-JEPA ViT-H/G, ImageNet | GPU clusters (16xA100 to reproduce) | Reference implementation; no audit certificate |
| facebookresearch/eb_jepa (Meta, 2026) | Lightweight JEPA library: image/video/action, CIFAR-10 probing ~91% (view-invariance + SIGReg/VICReg) | Single GPU, hours | Regularization ablations; no invariant audit / adaptive controller |
| LeJEPA (Balestriero & LeCun, 2025) | SIGReg objective, provably non-collapsing, no EMA/stop-gradient | Up to ViT-H ImageNet | Theory-first collapse prevention by objective design |
| keon/jepa | Minimal single-file educational I-JEPA, ~52.7% CIFAR-10 linear (100 epochs) | CPU/MPS/CUDA | Teaching code; faithfulness notes |
| Tetif/ijepa-cifar10 | Tiny I-JEPA + registers/multi-layer targets/multi-hypothesis, 56-60% linear, 3 seeds | Single GPU | Architecture ablations with paired stats |
| **JEPA-Lite (this repo)** | Tiny I-JEPA (1.7M params) for consumer hardware, Apple M1 8 GB first-class | CPU/MPS/CUDA | **Audit certificate + CAAC adaptive controller + hardware planner + robustness/seed evidence (v0.2)** |

To our knowledge, no other open-source JEPA implementation combines a
machine-readable invariant audit certificate, closed-loop collapse-aware
adaptation with intervention logging, and hardware-budget
autoconfiguration at tiny scale. Accuracy comparisons across these
projects are not like-for-like (different objectives, backbones, epochs,
and evaluation protocols) and are not claimed here.

## Journal Experiment Matrix (2026-12-21)

Pre-registered protocol, 29 logged runs, all numbers measured on a 4-core
CPU VM with config, seed, commit and wall-clock recorded per run.

- Confirmatory (3 seeds, 20k-image budget): stress + fixed VICReg-style
  regularization 45.25% +/- 0.42 linear probe vs stress static
  29.52% +/- 1.54 (paired +15.73 points); normal + regularization
  36.94% +/- 1.05 vs normal static 29.75% +/- 0.04 (paired +7.19).
  CAAC with default thresholds made 0 interventions in all 6 runs and
  matched static exactly (negative result); calibrated CAAC reached
  36.59% +/- 1.02 and still trailed always-on regularization.
- Ingredient isolation (2 seeds): learning rate alone reproduces the
  full stress effect (45.78% +/- 0.93). Random masking, no target
  normalization and micro-batch changes do nothing. Neither regularizer
  term works alone: variance-only 24.33% under stress with effective-rank
  ratio 0.082, covariance-only 30.49%; jointly the ratio rises 0.12 to
  0.51. Effective-rank ratio tracks accuracy across conditions, which
  supports the anisotropy account of the tiny-scale failure mode.
- Transfer and robustness (single-seed checkpoints): CIFAR-100 probe
  21.96% vs about 9.2% static and 9.80% random init; low-label ordering
  holds at 1/5/10%; blur and occlusion hold. Gaussian noise falsifies
  the robustness sub-claim: 45.51% to 23.50% at sigma 0.1, below random
  init, while static falls only 30.69% to 27.41%.
- Matched MAE-lite baseline (911,152 vs 916,352 trainable parameters,
  same budget, 2 seeds, exploratory, no LR sweep): 41.70% +/- 0.21.
  It beats static JEPA and normal-budget regularized JEPA and trails
  high-LR regularized JEPA.
- Full budget (45k x 4 epochs, 3 seeds): normal + regularization
  47.00% +/- 0.98 vs normal static 40.92% +/- 1.31 (paired +6.07);
  stress + regularization 46.93% +/- 0.59, so the stress advantage
  closes at scale (paired -0.07). Interpretation: joint regularization
  accelerates early isotropization and unlocks high learning rates; it
  is not an asymptotic accuracy gap.

Limitations: single-seed transfer/robustness checkpoints, no 20-epoch
runs yet, no STL-10, no invariance (BYOL/DINO) baseline, noise
sensitivity not yet mitigated. A TMLR-directed manuscript based on these
results is in preparation; nothing here claims journal acceptance.

## Few-shot and weight compression (2026-12-30, exploratory)

Post-hoc, single checkpoint (full-budget normal + VICReg, seed 7),
frozen target encoder with 799,616 parameters, scikit-learn logistic
probe on standardised embeddings, CIFAR-10 test set. Few-shot means
are 5 label draws: 1 label per class 20.93% +/- 1.90, 5 per class
25.27% +/- 1.33, 10 per class 27.96% +/- 0.65 against a random
encoder at 21.57% +/- 1.12, 25 per class 32.62% +/- 0.78, 100 per
class 36.40% +/- 0.79 against random 30.05% +/- 0.41, 500 per class
46.51% +/- 0.32, full 50k probe 50.17%. Note this probe protocol
differs from the torch linear probe in the matrix above, so 50.17%
is not comparable to 47.00%.

Per-tensor symmetric fake quantization of matrices, biases and norms
in fp16, probe trained on 10,000 images: FP32 3,198,464 bytes at
48.68%, 8-bit 814,920 bytes at 48.65%, 4-bit 414,536 bytes at
49.19%, 2-bit 214,344 bytes at 40.79%, 1-bit sign weights with
per-tensor mean absolute scale 114,248 bytes at 45.30%, with a
10-labels-per-class probe of 23.63%. Limits: one seed, no packed
kernel, probe retrained after quantization, no quantization-aware
training. The 2-bit result below 1-bit sign is a scheme effect, not
evidence that fewer bits are generally better.
