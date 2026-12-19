"""Image transforms and normalization presets for JEPA pretraining and evaluation."""

from __future__ import annotations

import torch
from torchvision import transforms

DATASET_NORM_STATS: dict[str, tuple[tuple[float, ...], tuple[float, ...]]] = {
    "cifar10": ((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    "cifar100": ((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)),
    "stl10": ((0.4467, 0.4398, 0.4066), (0.2603, 0.2566, 0.2713)),
    "imagenet": ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    "synthetic": ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
}


def get_norm_stats(
    dataset: str,
    channels: int = 3,
    custom_mean: list[float] | None = None,
    custom_std: list[float] | None = None,
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Resolve channel normalization mean and std."""
    if custom_mean is not None and custom_std is not None:
        return tuple(float(m) for m in custom_mean), tuple(float(s) for s in custom_std)
    mean, std = DATASET_NORM_STATS.get(dataset, DATASET_NORM_STATS["imagenet"])
    if channels == len(mean):
        return mean, std
    if channels == 1:
        return (sum(mean) / len(mean),), (sum(std) / len(std),)
    return tuple([0.5] * channels), tuple([0.5] * channels)


def build_train_transform(
    image_size: int,
    dataset: str,
    channels: int = 3,
    horizontal_flip: bool = True,
    crop_scale: tuple[float, float] = (0.8, 1.0),
    color_jitter: float = 0.0,
    custom_mean: list[float] | None = None,
    custom_std: list[float] | None = None,
) -> transforms.Compose:
    """Build a single shared spatial transform applied identically to context and target."""
    mean, std = get_norm_stats(dataset, channels, custom_mean, custom_std)
    ops: list[object] = []
    if dataset == "synthetic":
        ops.append(transforms.Resize((image_size, image_size), antialias=True))
        if horizontal_flip:
            ops.append(transforms.RandomHorizontalFlip())
        ops.append(transforms.Normalize(mean=mean, std=std))
        return transforms.Compose(ops)

    ops.append(transforms.RandomResizedCrop(image_size, scale=crop_scale, antialias=True))
    if horizontal_flip:
        ops.append(transforms.RandomHorizontalFlip())
    if color_jitter > 0.0:
        ops.append(
            transforms.ColorJitter(
                brightness=color_jitter,
                contrast=color_jitter,
                saturation=color_jitter,
                hue=min(0.1, color_jitter * 0.25),
            )
        )
    ops.append(transforms.ToTensor())
    ops.append(transforms.Normalize(mean=mean, std=std))
    return transforms.Compose(ops)


def build_eval_transform(
    image_size: int,
    dataset: str,
    channels: int = 3,
    custom_mean: list[float] | None = None,
    custom_std: list[float] | None = None,
) -> transforms.Compose:
    """Build deterministic preprocessing transform for validation, eval, and inference."""
    mean, std = get_norm_stats(dataset, channels, custom_mean, custom_std)
    if dataset == "synthetic":
        return transforms.Compose(
            [
                transforms.Resize((image_size, image_size), antialias=True),
                transforms.Normalize(mean=mean, std=std),
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size), antialias=True),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )


def denormalize_image(
    tensor: torch.Tensor,
    dataset: str = "cifar10",
    channels: int = 3,
    custom_mean: list[float] | None = None,
    custom_std: list[float] | None = None,
) -> torch.Tensor:
    """Undo channel normalization for visualization, clamping to [0, 1]."""
    mean, std = get_norm_stats(dataset, channels, custom_mean, custom_std)
    m = torch.tensor(mean, device=tensor.device, dtype=tensor.dtype)
    s = torch.tensor(std, device=tensor.device, dtype=tensor.dtype)
    if tensor.ndim == 3:
        m = m.view(-1, 1, 1)
        s = s.view(-1, 1, 1)
    elif tensor.ndim == 4:
        m = m.view(1, -1, 1, 1)
        s = s.view(1, -1, 1, 1)
    return (tensor * s + m).clamp(0.0, 1.0)
