# Experiments & Ablation Suites

Implemented experiment suites live in `experiments/`:
- `experiments/quick_comparison.yaml`: offline synthetic comparison (multi-block vs random vs random-init).
- `experiments/baseline.yaml`: single-seed CIFAR-10 tiny baseline.
- `experiments/ablation.yaml`: full 8-arm ablation protocol (A–H): Smooth L1 baseline, Cosine prediction, Random masking, Constant EMA, Larger predictor, Tighter context, VICReg hybrid, Random-init baseline.

Run a suite:
```bash
jepa-lite experiment --suite experiments/quick_comparison.yaml
```

Completed runs are skipped automatically unless `--force` is passed. Aggregate metrics (mean/std across seeds) are written to `aggregate.json` and `aggregate.csv`.
