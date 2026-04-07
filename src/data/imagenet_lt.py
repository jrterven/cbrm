"""ImageNet-LT dataset loader.

Expected folder structure:
    data/ImageNet_LT/
        train/
            n01440764/
                n01440764_10026.JPEG
                ...
            ...
        val/
            n01440764/
                ILSVRC2012_val_00000293.JPEG
                ...
            ...
        ImageNet_LT_train.txt   (format: path label)
        ImageNet_LT_test.txt
"""
import os
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image
from torch.utils.data import Dataset

from src.data.transforms import get_transform


class ImageNetLT(Dataset):
    """ImageNet-LT dataset.

    Args:
        root: Path to ImageNet_LT directory.
        split: 'train' or 'test'.
        transform: Image transform.
    """

    def __init__(self, root: str, split: str = "train", transform=None):
        self.root = Path(root)
        self.split = split
        self.transform = transform

        txt_file = self.root / f"ImageNet_LT_{split}.txt"
        if not txt_file.exists():
            raise FileNotFoundError(
                f"ImageNet-LT split file not found: {txt_file}\n"
                f"Expected directory structure:\n"
                f"  {self.root}/\n"
                f"    ImageNet_LT_train.txt\n"
                f"    ImageNet_LT_test.txt\n"
                f"    train/  (ImageFolder format)\n"
                f"    val/    (ImageFolder format)\n"
                f"\nDownload from: https://github.com/zhmiao/OpenLongTailRecognition-OLTR"
            )

        self.samples: List[Tuple[str, int]] = []
        with open(txt_file, "r") as f:
            for line in f:
                parts = line.strip().split()
                path = parts[0]
                label = int(parts[1])
                self.samples.append((path, label))

        self.targets = np.array([s[1] for s in self.samples])
        self.num_classes = len(set(self.targets))
        self.class_counts = np.bincount(self.targets, minlength=self.num_classes)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, target = self.samples[idx]
        full_path = self.root / path
        img = Image.open(full_path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, target

    def get_class_counts(self) -> np.ndarray:
        return self.class_counts.copy()


def build_imagenet_lt(root: str, supcon: bool = False):
    """Build ImageNet-LT train and test datasets."""
    train_transform = get_transform("imagenet_lt", "train", supcon=supcon)
    test_transform = get_transform("imagenet_lt", "test")
    train_ds = ImageNetLT(root, split="train", transform=train_transform)
    test_ds = ImageNetLT(root, split="test", transform=test_transform)
    return train_ds, test_ds
