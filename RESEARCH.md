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

## Verified Bibliography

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
