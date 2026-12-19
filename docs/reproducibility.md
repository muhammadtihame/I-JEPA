# Reproducibility

`jepa-lite` seeds Python `random`, NumPy, PyTorch, CUDA, MPS (when available), dataset splitting, DataLoader shuffling, and mask generation. Each run stores:
- `config.yaml` (full resolved configuration snapshot)
- `environment.json` (OS, Python, PyTorch, Torchvision, device, memory, Git commit)
- `metrics.csv` and `metrics.jsonl`
- `summary.json`

Two deterministic CPU runs with identical environment, config, and seed match within floating-point tolerance. Exact reproducibility across different accelerators (CPU vs MPS vs CUDA) or PyTorch versions is not guaranteed.
