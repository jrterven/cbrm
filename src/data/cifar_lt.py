"""CIFAR-10-LT and CIFAR-100-LT: long-tailed versions generated from torchvision."""
import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision.datasets import CIFAR10, CIFAR100

from src.data.transforms import get_transform


def make_long_tail_indices(
    targets: np.ndarray,
    num_classes: int,
    imbalance_factor: int,
    seed: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate long-tailed class distribution via exponential decay.

    The most frequent class keeps all samples; the least frequent class
    has (max_count / imbalance_factor) samples. Intermediate classes
    follow an exponential decay schedule.

    Args:
        targets: Original label array (N,).
        num_classes: Total number of classes.
        imbalance_factor: Ratio of max to min class count.
        seed: Random seed for reproducibility.

    Returns:
        selected_indices: Indices into original dataset.
        class_counts: (num_classes,) count per class.
    """
    rng = np.random.RandomState(seed)
    targets = np.array(targets)

    # Compute per-class sample counts
    class_indices = [np.where(targets == c)[0] for c in range(num_classes)]
    max_count = len(class_indices[0])  # Assuming roughly balanced original dataset

    # Exponential decay: count_c = max_count * (1/IF)^(c/(C-1))
    counts = []
    for c in range(num_classes):
        ratio = (1.0 / imbalance_factor) ** (c / max(num_classes - 1, 1))
        count_c = max(int(max_count * ratio), 1)
        counts.append(count_c)

    class_counts = np.array(counts, dtype=np.int64)

    # Select indices
    selected = []
    for c in range(num_classes):
        idx = class_indices[c].copy()
        rng.shuffle(idx)
        selected.append(idx[:class_counts[c]])

    selected_indices = np.concatenate(selected)
    return selected_indices, class_counts


class CIFARLT(Dataset):
    """Long-tailed CIFAR dataset.

    Wraps torchvision CIFAR-10/100 and subsamples to create long-tail distribution.

    Args:
        root: Data root directory.
        dataset: 'cifar10' or 'cifar100'.
        imbalance_factor: Imbalance ratio (e.g. 100).
        train: Whether to use training set (LT) or test set (balanced).
        transform: Image transform.
        seed: Seed for LT generation.
        download: Whether to download CIFAR if missing.
    """

    def __init__(
        self,
        root: str,
        dataset: str = "cifar100",
        imbalance_factor: int = 100,
        train: bool = True,
        transform=None,
        seed: int = 0,
        download: bool = True,
    ):
        self.dataset_name = dataset
        self.imbalance_factor = imbalance_factor
        self.train = train
        self.transform = transform

        # Load base dataset
        CIFARClass = CIFAR100 if dataset == "cifar100" else CIFAR10
        self.num_classes = 100 if dataset == "cifar100" else 10
        base = CIFARClass(root=root, train=train, download=download)

        self.data = base.data  # (N, 32, 32, 3) numpy
        self.targets = np.array(base.targets)

        if train:
            # Apply long-tail subsampling
            self.indices, self.class_counts = make_long_tail_indices(
                self.targets, self.num_classes, imbalance_factor, seed=seed
            )
            self.targets_lt = self.targets[self.indices]
        else:
            # Test set: use all data
            self.indices = np.arange(len(self.targets))
            self.class_counts = np.bincount(self.targets, minlength=self.num_classes)
            self.targets_lt = self.targets

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        real_idx = self.indices[idx]
        img = self.data[real_idx]
        target = int(self.targets[real_idx])

        # Convert numpy HWC to PIL for torchvision transforms
        from PIL import Image
        img = Image.fromarray(img)

        if self.transform is not None:
            img = self.transform(img)

        return img, target

    def get_class_counts(self) -> np.ndarray:
        """Return per-class sample counts (for loss computations)."""
        if self.train:
            return self.class_counts.copy()
        return np.bincount(self.targets, minlength=self.num_classes)

    def save_metadata(self, save_dir: str) -> None:
        """Save class counts and split info for reproducibility."""
        os.makedirs(save_dir, exist_ok=True)
        metadata = {
            "dataset": self.dataset_name,
            "imbalance_factor": self.imbalance_factor,
            "train": self.train,
            "num_classes": self.num_classes,
            "total_samples": len(self.indices),
            "class_counts": self.class_counts.tolist(),
        }
        path = os.path.join(save_dir, f"{self.dataset_name}_lt_if{self.imbalance_factor}_metadata.json")
        with open(path, "w") as f:
            json.dump(metadata, f, indent=2)


def build_cifar_lt(
    root: str,
    dataset: str = "cifar100",
    imbalance_factor: int = 100,
    seed: int = 0,
    supcon: bool = False,
    download: bool = True,
) -> Tuple[CIFARLT, CIFARLT]:
    """Build train and test CIFAR-LT datasets.

    Returns:
        (train_dataset, test_dataset)
    """
    train_transform = get_transform(dataset, "train", supcon=supcon)
    test_transform = get_transform(dataset, "test", supcon=False)

    train_ds = CIFARLT(
        root=root, dataset=dataset, imbalance_factor=imbalance_factor,
        train=True, transform=train_transform, seed=seed, download=download,
    )
    test_ds = CIFARLT(
        root=root, dataset=dataset, imbalance_factor=imbalance_factor,
        train=False, transform=test_transform, seed=seed, download=download,
    )
    return train_ds, test_ds
