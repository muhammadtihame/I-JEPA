# Architecture Guide

## Why Each Branch Exists

1. **Context Encoder ($f_\theta$):** Uses non-overlapping `Conv2d` patch projection, gathers **only** visible context patch indices, adds original 2D positional embeddings, and processes only visible tokens through Transformer blocks. Target patches never enter self-attention.
2. **Target Encoder ($f_\phi$):** Deep copy of $f_\theta$ kept permanently in `eval()` mode with `requires_grad=False`. Encodes the **full** transformed image under `torch.no_grad()`, providing semantically grounded latent targets.
3. **Predictor ($g_\psi$):** Narrower Transformer receiving projected context tokens, context positional embeddings, learned mask tokens, and target positional embeddings. Outputs predicted target embeddings in encoder dimension $D$.

## Preventing Information Leakage

- `PatchEmbedding` uses `kernel_size == stride == patch_size` and `padding == 0`, so every patch token depends exclusively on disjoint pixels.
- `ViTEncoder.forward()` gathers visible indices *before* running any Transformer block.
- `JEPAPredictor` never receives target pixels or target encoder embeddings.
- Key-padding masks prevent padded tokens from affecting valid tokens during self-attention.
- Verified automatically by `tests/test_no_leakage.py`.

## EMA Update Mechanism

```mermaid
flowchart LR
    T["Optimizer Step t\n(After Accumulation)"] --> U["Update Context + Predictor\nvia Backprop"]
    U --> M["Compute m_t = EMAScheduler(t)"]
    M --> E["phi_t = m_t * phi_(t-1) + (1 - m_t) * theta_t"]
    E --> B["Copy Buffers (e.g. sincos pos_embed)"]
```

## Evaluation Pipeline

```mermaid
flowchart LR
    CKPT["Checkpoint (EMA Target Encoder)"] --> F["Frozen eval() Feature Extraction"]
    F --> LIN["Linear Probe (val-tuned, test-evaluated)"]
    F --> KNN["Chunked Cosine k-NN"]
    F --> DIAG["Collapse Diagnostics\n(Var, Cos, Cov, Effective Rank)"]
    RAND["Random Init Encoder"] --> BASE["Identical Eval Protocol Baseline"]
```

## Future Research Architecture

```mermaid
flowchart TB
    P1["Phase 1: I-JEPA-Lite (Implemented)"] --> P2["Phase 2: Video JEPA\n(Tubelets + Spatiotemporal Masking)"]
    P2 --> P3["Phase 3: Temporal World Models\n(Multi-Step Latent Rollouts)"]
    P3 --> P4["Phase 4: Action-Conditioned JEPA\n(State + Action -> Future Latent)"]
    P4 --> P5["Phase 5: Hierarchical Predictive Intelligence"]
```
