# Training Guide

## Basic Training
```bash
jepa-lite train --config configs/tiny.yaml
```

## CLI Overrides
```bash
jepa-lite train --config configs/tiny.yaml \
  --set training.epochs=5 \
  --set training.batch_size=4 \
  --set data.train_subset=1024 \
  --set data.validation_subset=256
```

## Resuming from Checkpoint
```bash
jepa-lite train --config configs/tiny.yaml \
  --resume runs/cifar10-tiny/checkpoints/latest.pt
```

Resuming restores context/target/predictor weights, optimizer state, LR scheduler, EMA scheduler, GradScaler state (if CUDA FP16), mask generator RNG, DataLoader generator, and global RNG states at epoch boundaries.

## Key Optimization Invariants
- Optimizer contains strictly `context_encoder` and `predictor` parameters.
- Bias, normalization, positional embedding, mask token, and CLS token parameters are excluded from weight decay.
- EMA and LR schedules advance only after real optimizer updates (never on accumulation-only microsteps or skipped AMP overflow steps).
- NaN/Inf losses or gradients halt immediately with diagnostic coordinates.
