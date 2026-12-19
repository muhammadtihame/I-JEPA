"""Dataset abstractions supporting CIFAR-10/100, STL-10, ImageFolder, unlabeled folders, and synthetic data."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from PIL import Image, UnidentifiedImageError
from torch.utils.data import Dataset, Subset
from torchvision import datasets

from jepa_lite.config import DataConfig
from jepa_lite.data.synthetic import SyntheticPatternDataset
from jepa_lite.data.transforms import build_eval_transform, build_train_transform
from jepa_lite.utils.logger import get_logger

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


@dataclass
class DatasetSplits:
    """Container for train, validation, and test datasets plus metadata."""

    train: Dataset[Any]
    val: Dataset[Any]
    test: Dataset[Any]
    num_classes: int | None
    train_eval: Dataset[Any] | None = None
    corrupt_files: list[str] | None = None
    split_info: dict[str, Any] | None = None


class UnlabeledImageFolder(Dataset[tuple[torch.Tensor, int]]):
    """Dataset loading all images recursively from a directory without class folders."""

    def __init__(
        self,
        root: str | Path,
        transform: object | None = None,
        validate_images: bool = True,
    ) -> None:
        super().__init__()
        self.root = Path(root)
        if not self.root.exists():
            raise FileNotFoundError(f"Unlabeled image directory not found: {self.root}")
        self.transform = transform
        self.corrupt_files: list[str] = []
        self.paths: list[Path] = []

        candidates = sorted(
            p for p in self.root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        logger = get_logger()
        for p in candidates:
            if validate_images:
                try:
                    with Image.open(p) as im:
                        im.verify()
                except (UnidentifiedImageError, OSError) as exc:
                    self.corrupt_files.append(str(p))
                    logger.warning("Skipping corrupt image %s: %s", p, exc)
                    continue
            self.paths.append(p)

        if not self.paths:
            raise RuntimeError(f"No valid image files found under {self.root}")

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        path = self.paths[index]
        with Image.open(path) as im:
            rgb = im.convert("RGB")
        if self.transform is not None and callable(self.transform):
            tensor: torch.Tensor = self.transform(rgb)
        else:
            from torchvision.transforms.functional import to_tensor

            tensor = to_tensor(rgb)
        return tensor, -1


def _deterministic_split_indices(
    total: int,
    val_fraction: float,
    seed: int,
) -> tuple[list[int], list[int]]:
    gen = torch.Generator()
    gen.manual_seed(seed)
    perm = torch.randperm(total, generator=gen).tolist()
    val_size = int(round(total * val_fraction))
    if val_fraction > 0 and val_size == 0 and total > 1:
        val_size = 1
    val_indices = sorted(perm[:val_size])
    train_indices = sorted(perm[val_size:])
    return train_indices, val_indices


def _apply_subset(indices: list[int], max_size: int | None) -> list[int]:
    if max_size is None or max_size >= len(indices):
        return indices
    return indices[:max_size]


def build_datasets(config: DataConfig, seed: int = 42) -> DatasetSplits:
    """Construct train, validation, test, and train-eval datasets from DataConfig."""
    train_tf = build_train_transform(
        image_size=config.image_size,
        dataset=config.dataset,
        channels=config.channels,
        horizontal_flip=config.horizontal_flip,
        crop_scale=(config.crop_scale_min, config.crop_scale_max),
        color_jitter=config.color_jitter,
        custom_mean=config.normalize_mean,
        custom_std=config.normalize_std,
    )
    eval_tf = build_eval_transform(
        image_size=config.image_size,
        dataset=config.dataset,
        channels=config.channels,
        custom_mean=config.normalize_mean,
        custom_std=config.normalize_std,
    )

    name = config.dataset
    root = Path(config.root)
    corrupt: list[str] = []

    if name == "synthetic":
        train_full = SyntheticPatternDataset(
            num_samples=config.synthetic_train_size,
            image_size=config.image_size,
            channels=config.channels,
            num_classes=config.synthetic_num_classes,
            seed=seed,
            transform=train_tf,
        )
        train_eval_full = SyntheticPatternDataset(
            num_samples=config.synthetic_train_size,
            image_size=config.image_size,
            channels=config.channels,
            num_classes=config.synthetic_num_classes,
            seed=seed,
            transform=eval_tf,
        )
        val_full = SyntheticPatternDataset(
            num_samples=config.synthetic_val_size,
            image_size=config.image_size,
            channels=config.channels,
            num_classes=config.synthetic_num_classes,
            seed=seed + 10_000,
            transform=eval_tf,
        )
        test_full = SyntheticPatternDataset(
            num_samples=config.synthetic_test_size,
            image_size=config.image_size,
            channels=config.channels,
            num_classes=config.synthetic_num_classes,
            seed=seed + 20_000,
            transform=eval_tf,
        )
        tr_idx = _apply_subset(list(range(len(train_full))), config.train_subset)
        va_idx = _apply_subset(list(range(len(val_full))), config.validation_subset)
        te_idx = _apply_subset(list(range(len(test_full))), config.test_subset)
        return DatasetSplits(
            train=Subset(train_full, tr_idx),
            train_eval=Subset(train_eval_full, tr_idx),
            val=Subset(val_full, va_idx),
            test=Subset(test_full, te_idx),
            num_classes=config.synthetic_num_classes,
            corrupt_files=corrupt,
            split_info={
                "dataset": "synthetic",
                "train_size": len(tr_idx),
                "val_size": len(va_idx),
                "test_size": len(te_idx),
                "seed": seed,
            },
        )

    if name in ("cifar10", "cifar100"):
        cls = datasets.CIFAR10 if name == "cifar10" else datasets.CIFAR100
        num_classes = 10 if name == "cifar10" else 100
        train_aug = cls(root=str(root), train=True, download=config.download, transform=train_tf)
        train_det = cls(root=str(root), train=True, download=False, transform=eval_tf)
        test_ds = cls(root=str(root), train=False, download=config.download, transform=eval_tf)

        tr_idx, va_idx = _deterministic_split_indices(
            len(train_aug), config.validation_fraction, seed
        )
        tr_idx = _apply_subset(tr_idx, config.train_subset)
        va_idx = _apply_subset(va_idx, config.validation_subset)
        te_idx = _apply_subset(list(range(len(test_ds))), config.test_subset)
        return DatasetSplits(
            train=Subset(train_aug, tr_idx),
            train_eval=Subset(train_det, tr_idx),
            val=Subset(train_det, va_idx),
            test=Subset(test_ds, te_idx),
            num_classes=num_classes,
            corrupt_files=corrupt,
            split_info={
                "dataset": name,
                "train_size": len(tr_idx),
                "val_size": len(va_idx),
                "test_size": len(te_idx),
                "seed": seed,
            },
        )

    if name == "stl10":
        train_aug = datasets.STL10(
            root=str(root), split="train+unlabeled", download=config.download, transform=train_tf
        )
        train_det = datasets.STL10(root=str(root), split="train", download=False, transform=eval_tf)
        test_ds = datasets.STL10(
            root=str(root), split="test", download=config.download, transform=eval_tf
        )
        tr_idx, va_idx = _deterministic_split_indices(
            len(train_aug), config.validation_fraction, seed
        )
        tr_idx = _apply_subset(tr_idx, config.train_subset)
        va_idx = _apply_subset(va_idx, config.validation_subset)
        te_idx = _apply_subset(list(range(len(test_ds))), config.test_subset)
        return DatasetSplits(
            train=Subset(train_aug, tr_idx),
            train_eval=Subset(
                train_det, _apply_subset(list(range(len(train_det))), config.train_subset)
            ),
            val=Subset(train_aug, va_idx),
            test=Subset(test_ds, te_idx),
            num_classes=10,
            corrupt_files=corrupt,
            split_info={
                "dataset": "stl10",
                "train_size": len(tr_idx),
                "val_size": len(va_idx),
                "test_size": len(te_idx),
                "seed": seed,
            },
        )

    if name == "imagefolder":
        train_dir = root / "train" if (root / "train").is_dir() else root
        val_dir = root / "val" if (root / "val").is_dir() else None
        train_aug = datasets.ImageFolder(str(train_dir), transform=train_tf)
        train_det = datasets.ImageFolder(str(train_dir), transform=eval_tf)
        num_classes = len(train_aug.classes)
        if val_dir is not None:
            val_ds = datasets.ImageFolder(str(val_dir), transform=eval_tf)
            tr_idx = _apply_subset(list(range(len(train_aug))), config.train_subset)
            va_idx = _apply_subset(list(range(len(val_ds))), config.validation_subset)
            test_ds = (
                datasets.ImageFolder(str(root / "test"), transform=eval_tf)
                if (root / "test").is_dir()
                else val_ds
            )
            te_idx = _apply_subset(list(range(len(test_ds))), config.test_subset)
            return DatasetSplits(
                train=Subset(train_aug, tr_idx),
                train_eval=Subset(train_det, tr_idx),
                val=Subset(val_ds, va_idx),
                test=Subset(test_ds, te_idx),
                num_classes=num_classes,
                corrupt_files=corrupt,
                split_info={
                    "dataset": "imagefolder",
                    "train_size": len(tr_idx),
                    "val_size": len(va_idx),
                    "test_size": len(te_idx),
                    "seed": seed,
                },
            )
        tr_idx, va_idx = _deterministic_split_indices(
            len(train_aug), config.validation_fraction, seed
        )
        tr_idx = _apply_subset(tr_idx, config.train_subset)
        va_idx = _apply_subset(va_idx, config.validation_subset)
        return DatasetSplits(
            train=Subset(train_aug, tr_idx),
            train_eval=Subset(train_det, tr_idx),
            val=Subset(train_det, va_idx),
            test=Subset(train_det, va_idx),
            num_classes=num_classes,
            corrupt_files=corrupt,
            split_info={
                "dataset": "imagefolder",
                "train_size": len(tr_idx),
                "val_size": len(va_idx),
                "test_size": len(va_idx),
                "seed": seed,
            },
        )

    if name == "unlabeled":
        ds_aug = UnlabeledImageFolder(root, transform=train_tf)
        ds_det = UnlabeledImageFolder(root, transform=eval_tf, validate_images=False)
        corrupt = list(ds_aug.corrupt_files)
        tr_idx, va_idx = _deterministic_split_indices(len(ds_aug), config.validation_fraction, seed)
        tr_idx = _apply_subset(tr_idx, config.train_subset)
        va_idx = _apply_subset(va_idx, config.validation_subset)
        return DatasetSplits(
            train=Subset(ds_aug, tr_idx),
            train_eval=Subset(ds_det, tr_idx),
            val=Subset(ds_det, va_idx),
            test=Subset(ds_det, va_idx),
            num_classes=None,
            corrupt_files=corrupt,
            split_info={
                "dataset": "unlabeled",
                "train_size": len(tr_idx),
                "val_size": len(va_idx),
                "test_size": len(va_idx),
                "corrupt_count": len(corrupt),
                "seed": seed,
            },
        )

    raise ValueError(f"Unsupported dataset '{name}'")
