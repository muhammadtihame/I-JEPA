# Troubleshooting

- **Module import errors / broken conda PyTorch:** Use a clean virtual environment (`python3.12 -m venv .venv`) and install `pip install -e ".[dev,eval]"`.
- **Mask sampling RuntimeError:** Increase `masking.max_attempts`, lower `min_context_tokens`/`min_target_tokens`, or enable `allow_target_overlap: true`.
- **NaN/Inf loss:** Lower `optimizer.learning_rate`, use FP32 (`device.precision: fp32`), and verify `gradient_clip_norm: 1.0`.
- **Dashboard missing dependencies:** Install `pip install -e ".[dashboard]"`.
