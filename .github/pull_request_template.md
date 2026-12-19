## Summary

Describe the changes and motivation.

## Verification Checklist

- [ ] `ruff check .` passes
- [ ] `ruff format --check .` passes
- [ ] `mypy src/jepa_lite` passes
- [ ] `pytest -q` passes
- [ ] `jepa-lite smoke --device cpu` passes
- [ ] No target leakage or target-encoder gradient regressions
- [ ] No datasets, checkpoints, or fabricated results committed
