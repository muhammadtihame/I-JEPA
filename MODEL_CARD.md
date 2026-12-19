# Model Card — JEPA-Lite (v0.1.0)

## Intended Use
- Educational exploration and lightweight research into Joint Embedding Predictive Architectures (JEPA) and self-supervised visual representation learning.
- Controlled ablations on masking, prediction objectives, EMA schedules, and predictor capacity on small-to-medium image datasets.

## Out-of-Scope Use
- Safety-critical, medical, surveillance, or high-stakes production decision-making.
- Claims of general physical world understanding, reasoning, consciousness, or reproduction of large-scale I-JEPA ImageNet benchmarks.

## Architecture & Objective
- **Context Encoder:** Lightweight ViT (non-overlapping Conv2d patches, 2D sincos or learned positional embeddings, Pre-LN Transformer blocks). Processes *only* visible context patch tokens.
- **Target Encoder:** Identical ViT initialized as a deep copy of the context encoder, permanently frozen from autograd, updated via EMA after real optimizer updates. Processes full image in `eval()` mode.
- **Predictor:** Narrower ViT mapping context embeddings + learned mask tokens + target positional embeddings to predicted target latent vectors.
- **Objective:** Smooth L1 loss (default), cosine distance, or MSE in normalized latent space. No pixel reconstruction and no class labels during pretraining.

## Evaluation Methodology
- Frozen linear probe with validation-split hyperparameter tuning and separate test evaluation.
- Chunked cosine-similarity k-NN classification.
- Random-initialization baseline evaluated under identical splits and preprocessing.
- Representation health diagnostics: mean variance, near-constant dimension fraction, pairwise cosine similarity, off-diagonal covariance norm, and SVD effective rank.

## Limitations & Biases
- Small-scale models and short training runs produce modest downstream accuracy compared to large pretrained foundation models.
- Representations reflect the distribution and biases of whichever dataset is supplied.
- Decreasing prediction loss alone does not rule out representation collapse.
- Hardware memory profiles (`mac_8gb.yaml`) are engineering targets that depend on PyTorch version, OS, and image resolution.
