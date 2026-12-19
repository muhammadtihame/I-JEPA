# Masking Strategy

JEPA-Lite uses **multi-block spatial masking** (`MultiBlockMaskGenerator`) by default:

1. Sample `K` rectangular target blocks with scale in `target_scale` and aspect ratio in `target_aspect_ratio`.
2. Sample a large rectangular context block with scale in `context_scale`.
3. Remove every target patch index from the context block so `context ∩ target = ∅` is always enforced.
4. Resample up to `max_attempts` if `min_context_tokens` or `min_target_tokens` is violated.
5. Pad variable-length batches with explicit boolean validity masks (`context_valid_mask`, `target_valid_mask`) so padding never affects self-attention or loss.

A `RandomMaskGenerator` baseline is available via `--set masking.strategy=random` for ablation comparisons.

Visualize masks on your config:
```bash
jepa-lite visualize-masks --config configs/tiny.yaml --num-samples 4
```
