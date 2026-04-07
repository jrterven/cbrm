"""iNaturalist 2018 dataset loader.

Expected folder structure:
    data/iNaturalist/
        train_val2018/
            Plantae/
                ...
        categories.json
        train2018.json
        val2018.json
"""
import json
import os
from pathlib import Path
from typing import List, Tuple

import numpy as np
from PIL import Image
from torch.utils.data import Dataset

from src.data.transforms import get_transform


class INaturalist(Dataset):
    """iNaturalist 2018 dataset.

    Args:
        root: Path to iNaturalist directory.
        split: 'train' or 'val'.
        transform: Image transform.
    """

    def __init__(self, root: str, split: str = "train", transform=None):
        self.root = Path(root)
        self.split = split
        self.transform = transform

        anno_file = self.root / f"{split}2018.json"
        if not anno_file.exists():
            raise FileNotFoundError(
                f"iNaturalist annotation file not found: {anno_file}\n"
                f"Expected directory structure:\n"
                f"  {self.root}/\n"
                f"    train2018.json\n"
                f"    val2018.json\n"
                f"    train_val2018/  (images)\n"
                f"\nDownload from: https://github.com/visipedia/inat_comp/tree/master/2018"
            )

        with open(anno_file, "r") as f:
            data = json.load(f)

        images = {img["id"]: img["file_name"] for img in data["images"]}
        self.samples: List[Tuple[str, int]] = []
        for anno in data["annotations"]:
            img_path = images[anno["image_id"]]
            label = anno["category_id"]
            self.samples.append((img_path, label))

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


def build_inat(root: str, supcon: bool = False):
    """Build iNaturalist train and val datasets."""
    train_transform = get_transform("inat", "train", supcon=supcon)
    test_transform = get_transform("inat", "test")
    train_ds = INaturalist(root, split="train", transform=train_transform)
    test_ds = INaturalist(root, split="val", transform=test_transform)
    return train_ds, test_ds
