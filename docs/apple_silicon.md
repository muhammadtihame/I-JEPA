# Apple Silicon (8 GB Unified Memory) Guide

Recommended configs:
- `configs/mac_8gb.yaml`: image size 32, patch size 4, `embed_dim=128`, `depth=4`, batch size 8, gradient accumulation 4, `sequential_blocks=true`, `num_workers=0`, FP32.
- `configs/mac_8gb_low_memory.yaml`: smaller fallback (`embed_dim=64`, `depth=3`, batch size 2, gradient accumulation 8, activation checkpointing enabled).

```bash
jepa-lite doctor
jepa-lite train --config configs/mac_8gb.yaml --device mps
# CPU fallback if MPS hits an unsupported operator or memory pressure:
jepa-lite train --config configs/mac_8gb_low_memory.yaml --device cpu
```

## Troubleshooting
- **MPS unavailable:** Verify macOS arm64 PyTorch wheel and run `jepa-lite doctor`.
- **Unsupported MPS op:** Set `PYTORCH_ENABLE_MPS_FALLBACK=1` or use `--device cpu`.
- **Unified memory pressure:** Switch to `mac_8gb_low_memory.yaml`, reduce `evaluation.collapse_num_samples`, and keep `predictor.sequential_blocks=true`.
- **Multiprocessing slowdown:** Keep `data.num_workers=0` on 8 GB macOS laptops.
