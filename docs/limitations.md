# Limitations

- **Scale:** Designed for lightweight educational and local research hardware; does not target ImageNet-scale reproduction of official I-JEPA results.
- **Collapse risk:** Stop-grad, EMA, asymmetric predictor, and target normalization reduce collapse risk empirically but do not mathematically guarantee collapse cannot occur.
- **Mid-epoch resume:** Checkpointing guarantees exact epoch-boundary resuming, not mid-epoch sampler/gradient-accumulation restoration.
- **Synthetic data:** Synthetic pattern runs verify mechanics only and must never be cited as evidence of real visual representation quality.
- **Memory profiles:** Static memory estimates exclude activation buffers and allocator overhead; always verify peak runtime memory via `jepa-lite benchmark`.
