# Contributing to JEPA-Lite

Thank you for contributing to JEPA-Lite!

## Development Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,eval]"
```

## Verification Before Submitting a PR

```bash
ruff check .
ruff format --check .
mypy src/jepa_lite
pytest -q
jepa-lite smoke --device cpu
```

## Standards

- Keep core JEPA invariants intact: no target leakage into context/predictor, no gradients into the target encoder, no labels used during pretraining.
- Do not commit datasets, checkpoints, run directories, or fabricated metrics.
- Include unit tests for every new component or bug fix.
- Update relevant documentation and `CHANGELOG.md` for user-facing changes.
