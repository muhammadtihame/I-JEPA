# Mathematical Specification

## Notation

- Input image: $x \in \mathbb{R}^{B \times C \times H \times W}$
- Patch size: $P$, grid: $(H/P) \times (W/P)$, total patches: $N = (H/P)(W/P)$
- Encoder embedding dim: $D$, predictor embedding dim: $D_p$
- Visible context patch indices: $C$ (length $N_c$)
- Target block $k \in \{1, \dots, K\}$ patch indices: $T_k$ (length $N_t$) with $C \cap T_k = \emptyset$

## Forward Pass

1. **Patch Embedding:** Non-overlapping linear projection of each $P \times P \times C$ patch into $\mathbb{R}^D$.
2. **2D Sine-Cosine Positional Encoding:** Half of $D$ encodes row coordinate $y$, half encodes column coordinate $x$, each using frequencies $\omega_j = 10000^{-2j/(D/2)}$.
3. **Context Representation:** $z_C = f_\theta(x_C, P_C) \in \mathbb{R}^{B \times N_c \times D}$
4. **Target Representation:** $z_{T_k} = \mathrm{stop\_grad}(\mathrm{norm}(\mathrm{gather}(f_\phi(x), T_k))) \in \mathbb{R}^{B \times N_t \times D}$
5. **Prediction:** $\hat{z}_{T_k} = g_\psi(z_C, P_C, P_{T_k}) \in \mathbb{R}^{B \times N_t \times D}$

## Loss Functions

Default reduction weights each target block equally (`reduction_mode: block_mean`), masking out padded tokens (`target_valid_mask`). `token_mean` weights every valid target token equally.

- **Smooth L1 (default, $\beta=1.0$):** standard Huber-style transition between quadratic ($|e| < \beta$) and linear ($|e| \ge \beta$) error, averaged over embedding dimension $D$.
- **Cosine Distance:** $D(a, b) = 1 - \frac{a^\top b}{\|a\|_2 \|b\|_2 + \epsilon}$
- **MSE:** $D(a, b) = \frac{1}{D} \|a - b\|_2^2$

## Target Normalization

- `layer_norm` (default): parameter-free per-token LayerNorm over dimension $D$.
- `l2`: unit L2 normalization per token.
- `none`: raw target encoder output.

## EMA Update

$$\phi_t = m_t \phi_{t-1} + (1 - m_t)\theta_t$$

With cosine schedule over total optimizer updates $T$:

$$m_t = m_{\mathrm{end}} - (m_{\mathrm{end}} - m_{\mathrm{start}}) \cdot \frac{1 + \cos(\pi t / (T - 1))}{2}$$

## Effective Rank

Given centered embeddings $X \in \mathbb{R}^{N \times D}$ with singular values $\sigma_1, \dots, \sigma_r$:

$$p_i = \frac{\sigma_i}{\sum_j \sigma_j}, \qquad \mathrm{erank}(X) = \exp\!\left(-\sum_i p_i \log p_i\right)$$
