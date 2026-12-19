"""Spatial multi-block and random patch masking generators for JEPA."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any

import torch

from jepa_lite.config import MaskingConfig


@dataclass
class MaskBatch:
    """Structured batch of spatial context and target masks.

    Shapes:
        context_indices: [B, Nc] int64 patch indices in [0, H_p * W_p).
        target_indices: [B, K, Nt] int64 patch indices in [0, H_p * W_p).
        context_valid_mask: [B, Nc] bool (True=valid, False=padding).
        target_valid_mask: [B, K, Nt] bool (True=valid, False=padding).
        context_coordinates: List of length B of (row, col) pairs for valid context tokens.
        target_coordinates: List of length B of K lists of (row, col) pairs for valid target tokens.
        grid_height: Number of patch rows H_p.
        grid_width: Number of patch cols W_p.
    """

    context_indices: torch.Tensor
    target_indices: torch.Tensor
    context_valid_mask: torch.Tensor
    target_valid_mask: torch.Tensor
    context_coordinates: list[list[tuple[int, int]]]
    target_coordinates: list[list[list[tuple[int, int]]]]
    grid_height: int
    grid_width: int

    def to(self, device: torch.device | str) -> MaskBatch:
        """Move mask tensors to the target device."""
        return MaskBatch(
            context_indices=self.context_indices.to(device),
            target_indices=self.target_indices.to(device),
            context_valid_mask=self.context_valid_mask.to(device),
            target_valid_mask=self.target_valid_mask.to(device),
            context_coordinates=self.context_coordinates,
            target_coordinates=self.target_coordinates,
            grid_height=self.grid_height,
            grid_width=self.grid_width,
        )


def _indices_to_coords(indices: list[int], grid_w: int) -> list[tuple[int, int]]:
    return [(idx // grid_w, idx % grid_w) for idx in indices]


def _sample_rect_size(
    grid_h: int,
    grid_w: int,
    scale_range: tuple[float, float],
    aspect_ratio_range: tuple[float, float],
    rng: random.Random,
    min_tokens: int,
) -> tuple[int, int]:
    """Sample a valid rectangle height and width (h, w) inside (grid_h, grid_w)."""
    total = grid_h * grid_w
    scale = rng.uniform(scale_range[0], scale_range[1])
    area = max(float(min_tokens), total * scale)
    log_ar_min = math.log(aspect_ratio_range[0])
    log_ar_max = math.log(aspect_ratio_range[1])
    ar = math.exp(rng.uniform(log_ar_min, log_ar_max))

    h = int(round(math.sqrt(area * ar)))
    w = int(round(math.sqrt(area / ar)))
    h = max(1, min(h, grid_h))
    w = max(1, min(w, grid_w))
    return h, w


def _rect_indices(top: int, left: int, h: int, w: int, grid_w: int) -> list[int]:
    indices: list[int] = []
    for r in range(top, top + h):
        base = r * grid_w
        for c in range(left, left + w):
            indices.append(base + c)
    return indices


class MultiBlockMaskGenerator:
    """I-JEPA-style spatial multi-block mask generator.

    For each sample in a batch:
    1. Sample K rectangular target blocks using configured scale and aspect ratio.
    2. Sample a large rectangular context block.
    3. Subtract all target patch indices from the context block.
    4. Validate minimum context and target token constraints, resampling up to
       ``max_attempts`` times.
    5. Pad shorter sequences with validity masks so no targets are truncated
       and padding is strictly excluded from attention and losses.
    """

    def __init__(
        self,
        grid_size: tuple[int, int],
        num_target_blocks: int = 4,
        target_scale: tuple[float, float] = (0.15, 0.20),
        target_aspect_ratio: tuple[float, float] = (0.75, 1.50),
        context_scale: tuple[float, float] = (0.85, 1.0),
        context_aspect_ratio: tuple[float, float] = (0.75, 1.50),
        allow_target_overlap: bool = True,
        min_context_tokens: int = 8,
        min_target_tokens: int = 4,
        max_attempts: int = 100,
        seed: int = 42,
    ) -> None:
        grid_h, grid_w = grid_size
        if grid_h <= 0 or grid_w <= 0:
            raise ValueError(f"grid_size must be positive, got {grid_size}")
        if num_target_blocks <= 0:
            raise ValueError("num_target_blocks must be positive")
        if min_context_tokens <= 0 or min_target_tokens <= 0:
            raise ValueError("min_context_tokens and min_target_tokens must be positive")
        total = grid_h * grid_w
        if min_context_tokens + min_target_tokens > total:
            raise ValueError(
                f"Impossible masking constraints for grid {grid_size} (N={total}): "
                f"min_context_tokens ({min_context_tokens}) + min_target_tokens "
                f"({min_target_tokens}) > {total}"
            )
        if not allow_target_overlap and (
            min_context_tokens + num_target_blocks * min_target_tokens > total
        ):
            raise ValueError(
                f"Impossible non-overlapping constraints for grid {grid_size} (N={total}): "
                f"min_context_tokens ({min_context_tokens}) + "
                f"{num_target_blocks} * min_target_tokens ({min_target_tokens}) > {total}"
            )
        if max_attempts <= 0:
            raise ValueError("max_attempts must be positive")

        self.grid_height = grid_h
        self.grid_width = grid_w
        self.num_patches = total
        self.num_target_blocks = num_target_blocks
        self.target_scale = target_scale
        self.target_aspect_ratio = target_aspect_ratio
        self.context_scale = context_scale
        self.context_aspect_ratio = context_aspect_ratio
        self.allow_target_overlap = allow_target_overlap
        self.min_context_tokens = min_context_tokens
        self.min_target_tokens = min_target_tokens
        self.max_attempts = max_attempts
        self.seed = seed
        self._rng = random.Random(seed)

    def state_dict(self) -> dict[str, Any]:
        """Serialize RNG state for reproducible checkpoint resuming."""
        return {"seed": self.seed, "rng_state": self._rng.getstate()}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore RNG state."""
        self.seed = int(state["seed"])
        self._rng.setstate(state["rng_state"])

    def _sample_one(self, rng: random.Random) -> tuple[list[int], list[list[int]]]:
        gh, gw = self.grid_height, self.grid_width
        for _ in range(self.max_attempts):
            target_blocks: list[list[int]] = []
            used_target: set[int] = set()
            targets_ok = True

            for _k in range(self.num_target_blocks):
                block_found = False
                for _sub in range(self.max_attempts):
                    th, tw = _sample_rect_size(
                        gh,
                        gw,
                        self.target_scale,
                        self.target_aspect_ratio,
                        rng,
                        self.min_target_tokens,
                    )
                    if th * tw < self.min_target_tokens:
                        continue
                    top = rng.randint(0, gh - th)
                    left = rng.randint(0, gw - tw)
                    rect = _rect_indices(top, left, th, tw, gw)
                    if not self.allow_target_overlap and (used_target.intersection(rect)):
                        continue
                    target_blocks.append(sorted(rect))
                    used_target.update(rect)
                    block_found = True
                    break
                if not block_found:
                    targets_ok = False
                    break

            if not targets_ok:
                continue

            ch, cw = _sample_rect_size(
                gh, gw, self.context_scale, self.context_aspect_ratio, rng, self.min_context_tokens
            )
            c_top = rng.randint(0, gh - ch)
            c_left = rng.randint(0, gw - cw)
            ctx_rect = _rect_indices(c_top, c_left, ch, cw, gw)
            context = sorted(idx for idx in ctx_rect if idx not in used_target)

            if len(context) >= self.min_context_tokens:
                return context, target_blocks

        raise RuntimeError(
            f"Failed to sample valid multi-block masks after {self.max_attempts} attempts "
            f"for grid=({gh}, {gw}), K={self.num_target_blocks}, "
            f"target_scale={self.target_scale}, context_scale={self.context_scale}, "
            f"min_context={self.min_context_tokens}, min_target={self.min_target_tokens}, "
            f"allow_target_overlap={self.allow_target_overlap}."
        )

    def sample(
        self,
        batch_size: int,
        seed: int | None = None,
        device: torch.device | str | None = None,
    ) -> MaskBatch:
        """Sample a batch of spatial multi-block masks."""
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        rng = random.Random(seed) if seed is not None else self._rng

        contexts: list[list[int]] = []
        targets: list[list[list[int]]] = []
        for _ in range(batch_size):
            c, t_list = self._sample_one(rng)
            contexts.append(c)
            targets.append(t_list)

        return _pack_mask_batch(contexts, targets, self.grid_height, self.grid_width, device)


class RandomMaskGenerator:
    """Random patch masking baseline for ablation comparisons against multi-block masking."""

    def __init__(
        self,
        grid_size: tuple[int, int],
        num_target_blocks: int = 1,
        mask_ratio: float = 0.5,
        min_context_tokens: int = 4,
        min_target_tokens: int = 4,
        seed: int = 42,
    ) -> None:
        grid_h, grid_w = grid_size
        total = grid_h * grid_w
        if not (0.0 < mask_ratio < 1.0):
            raise ValueError(f"mask_ratio must be in (0, 1), got {mask_ratio}")
        if num_target_blocks <= 0:
            raise ValueError("num_target_blocks must be positive")
        if min_context_tokens + min_target_tokens > total:
            raise ValueError("Impossible random masking constraints for grid size")

        self.grid_height = grid_h
        self.grid_width = grid_w
        self.num_patches = total
        self.num_target_blocks = num_target_blocks
        self.mask_ratio = mask_ratio
        self.min_context_tokens = min_context_tokens
        self.min_target_tokens = min_target_tokens
        self.seed = seed
        self._rng = random.Random(seed)

    def state_dict(self) -> dict[str, Any]:
        return {"seed": self.seed, "rng_state": self._rng.getstate()}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.seed = int(state["seed"])
        self._rng.setstate(state["rng_state"])

    def sample(
        self,
        batch_size: int,
        seed: int | None = None,
        device: torch.device | str | None = None,
    ) -> MaskBatch:
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        rng = random.Random(seed) if seed is not None else self._rng

        n_target_total = max(
            self.min_target_tokens,
            min(
                self.num_patches - self.min_context_tokens,
                int(round(self.num_patches * self.mask_ratio)),
            ),
        )
        per_block = max(1, n_target_total // self.num_target_blocks)
        if per_block < self.min_target_tokens:
            per_block = self.min_target_tokens

        contexts: list[list[int]] = []
        targets: list[list[list[int]]] = []
        all_indices = list(range(self.num_patches))

        for _ in range(batch_size):
            perm = all_indices.copy()
            rng.shuffle(perm)
            total_needed = min(
                self.num_patches - self.min_context_tokens, per_block * self.num_target_blocks
            )
            tgt_pool = perm[:total_needed]
            ctx = sorted(perm[total_needed:])
            blocks: list[list[int]] = []
            for k in range(self.num_target_blocks):
                start = (k * len(tgt_pool)) // self.num_target_blocks
                end = ((k + 1) * len(tgt_pool)) // self.num_target_blocks
                blk = sorted(tgt_pool[start:end])
                if not blk:
                    blk = [tgt_pool[k % len(tgt_pool)]]
                blocks.append(blk)
            contexts.append(ctx)
            targets.append(blocks)

        return _pack_mask_batch(contexts, targets, self.grid_height, self.grid_width, device)


def _pack_mask_batch(
    contexts: list[list[int]],
    targets: list[list[list[int]]],
    grid_h: int,
    grid_w: int,
    device: torch.device | str | None,
) -> MaskBatch:
    b = len(contexts)
    k = len(targets[0])
    max_nc = max(len(c) for c in contexts)
    max_nt = max(len(blk) for sample in targets for blk in sample)

    ctx_idx = torch.zeros((b, max_nc), dtype=torch.long)
    ctx_valid = torch.zeros((b, max_nc), dtype=torch.bool)
    tgt_idx = torch.zeros((b, k, max_nt), dtype=torch.long)
    tgt_valid = torch.zeros((b, k, max_nt), dtype=torch.bool)

    ctx_coords: list[list[tuple[int, int]]] = []
    tgt_coords: list[list[list[tuple[int, int]]]] = []

    for i in range(b):
        c = contexts[i]
        ctx_idx[i, : len(c)] = torch.tensor(c, dtype=torch.long)
        ctx_valid[i, : len(c)] = True
        ctx_coords.append(_indices_to_coords(c, grid_w))

        sample_coords: list[list[tuple[int, int]]] = []
        for j in range(k):
            t = targets[i][j]
            tgt_idx[i, j, : len(t)] = torch.tensor(t, dtype=torch.long)
            tgt_valid[i, j, : len(t)] = True
            sample_coords.append(_indices_to_coords(t, grid_w))
        tgt_coords.append(sample_coords)

    batch = MaskBatch(
        context_indices=ctx_idx,
        target_indices=tgt_idx,
        context_valid_mask=ctx_valid,
        target_valid_mask=tgt_valid,
        context_coordinates=ctx_coords,
        target_coordinates=tgt_coords,
        grid_height=grid_h,
        grid_width=grid_w,
    )
    if device is not None:
        batch = batch.to(device)
    return batch


def build_mask_generator(
    config: MaskingConfig,
    grid_size: tuple[int, int],
    seed: int = 42,
) -> MultiBlockMaskGenerator | RandomMaskGenerator:
    """Instantiate the configured mask generator."""
    if config.strategy == "multiblock":
        return MultiBlockMaskGenerator(
            grid_size=grid_size,
            num_target_blocks=config.num_target_blocks,
            target_scale=(config.target_scale[0], config.target_scale[1]),
            target_aspect_ratio=(config.target_aspect_ratio[0], config.target_aspect_ratio[1]),
            context_scale=(config.context_scale[0], config.context_scale[1]),
            context_aspect_ratio=(config.context_aspect_ratio[0], config.context_aspect_ratio[1]),
            allow_target_overlap=config.allow_target_overlap,
            min_context_tokens=config.min_context_tokens,
            min_target_tokens=config.min_target_tokens,
            max_attempts=config.max_attempts,
            seed=seed,
        )
    if config.strategy == "random":
        return RandomMaskGenerator(
            grid_size=grid_size,
            num_target_blocks=config.num_target_blocks,
            mask_ratio=config.random_mask_ratio,
            min_context_tokens=config.min_context_tokens,
            min_target_tokens=config.min_target_tokens,
            seed=seed,
        )
    raise ValueError(f"Unsupported masking strategy '{config.strategy}'")
