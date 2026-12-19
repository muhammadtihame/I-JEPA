# Evaluation Guide

Run full evaluation on a checkpoint:

```bash
jepa-lite evaluate \
  --checkpoint runs/cifar10-tiny/checkpoints/latest.pt \
  --method all \
  --include-baseline
```

- **Linear Probe:** Freezes the encoder in `eval()` mode, extracts full-image pooled features, standardizes using training-split stats, selects `(lr, weight_decay)` on `val`, and reports accuracy, loss, per-class accuracy, and confusion matrix on `test`.
- **k-NN:** Chunked cosine-similarity weighted voting over L2-normalized features.
- **Random Baseline:** Evaluates an untrained encoder with identical architecture and splits.
- **Collapse Diagnostics:** Reports image-level and token-level mean norm, std, variance, near-constant fraction, pairwise cosine similarity, off-diagonal covariance norm, and SVD effective rank.
