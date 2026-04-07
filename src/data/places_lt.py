"""Places-LT dataset loader.

Expected folder structure:
    data/Places_LT/
        train/
            airfield/
                00000001.jpg
                ...
            ...
        val/
            airfield/
                00000001.jpg
                ...
        Places_LT_train.txt
        Places_LT_test.txt
"""
import os
from pathlib import Path
from typing import List, Tuple

import numpy as np
from PIL import Image
from torch.utils.data import Dataset

from src.data.transforms import get_transform


class PlacesLT(Dataset):
    """Places-LT dataset.

    Args:
        root: Path to Places_LT directory.
        split: 'train' or 'test'.
        transform: Image transform.
    """

    def __init__(self, root: str, split: str = "train", transform=None):
        self.root = Path(root)
        self.split = split
        self.transform = transform

        txt_file = self.root / f"Places_LT_{split}.txt"
        if not txt_file.exists():
            raise FileNotFoundError(
                f"Places-LT split file not found: {txt_file}\n"
                f"Expected directory structure:\n"
                f"  {self.root}/\n"
                f"    Places_LT_train.txt\n"
                f"    Places_LT_test.txt\n"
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


def build_places_lt(root: str, supcon: bool = False):
    """Build Places-LT train and test datasets."""
    train_transform = get_transform("places_lt", "train", supcon=supcon)
    test_transform = get_transform("places_lt", "test")
    train_ds = PlacesLT(root, split="train", transform=train_transform)
    test_ds = PlacesLT(root, split="test", transform=test_transform)
    return train_ds, test_ds
