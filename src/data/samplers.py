"""Samplers: instance-balanced, class-balanced, episodic P×K, weighted."""
import math
from typing import Iterator, List, Optional

import numpy as np
import torch
from torch.utils.data import Sampler


class InstanceBalancedSampler(Sampler):
    """Standard instance-balanced sampler (just shuffled indices).

    Each sample is equally likely to be drawn regardless of class.
    """

    def __init__(self, dataset, seed: int = 0):
        self.num_samples = len(dataset)
        self.seed = seed
        self.epoch = 0

    def __iter__(self) -> Iterator[int]:
        g = torch.Generator()
        g.manual_seed(self.seed + self.epoch)
        indices = torch.randperm(self.num_samples, generator=g).tolist()
        return iter(indices)

    def __len__(self) -> int:
        return self.num_samples

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch


class ClassBalancedSampler(Sampler):
    """Class-balanced sampler: each class is equally likely to be sampled.

    First uniformly sample a class, then uniformly sample an instance from that class.

    Args:
        dataset: Dataset with .targets_lt or similar label array.
        num_samples: Total samples per epoch. Defaults to len(dataset).
        seed: Random seed.
    """

    def __init__(self, dataset, num_samples: Optional[int] = None, seed: int = 0):
        if hasattr(dataset, "targets_lt"):
            labels = np.array(dataset.targets_lt)
        elif hasattr(dataset, "targets"):
            labels = np.array(dataset.targets)
        else:
            raise ValueError("Dataset must have 'targets_lt' or 'targets' attribute.")

        self.labels = labels
        self.num_classes = len(set(labels))
        self.class_indices = [np.where(labels == c)[0] for c in range(self.num_classes)]
        self.num_samples = num_samples or len(labels)
        self.seed = seed
        self.epoch = 0

    def __iter__(self) -> Iterator[int]:
        rng = np.random.RandomState(self.seed + self.epoch)
        indices = []
        for _ in range(self.num_samples):
            c = rng.randint(0, self.num_classes)
            idx = rng.choice(self.class_indices[c])
            indices.append(int(idx))
        return iter(indices)

    def __len__(self) -> int:
        return self.num_samples

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch


class EpisodicPKSampler(Sampler):
    """Episodic P×K sampler for class-balanced batches.

    Each batch contains P classes with K samples each.
    Small classes are handled by sampling with replacement.

    Args:
        dataset: Dataset with labels.
        p_classes: Number of classes per batch.
        k_samples: Number of samples per class per batch.
        num_batches: Number of batches per epoch.
        seed: Random seed.
    """

    def __init__(
        self,
        dataset,
        p_classes: int = 16,
        k_samples: int = 8,
        num_batches: int = 200,
        seed: int = 0,
    ):
        if hasattr(dataset, "targets_lt"):
            labels = np.array(dataset.targets_lt)
        elif hasattr(dataset, "targets"):
            labels = np.array(dataset.targets)
        else:
            raise ValueError("Dataset must have 'targets_lt' or 'targets' attribute.")

        self.labels = labels
        self.num_classes = len(set(labels))
        self.class_indices = [np.where(labels == c)[0] for c in range(self.num_classes)]
        self.p = min(p_classes, self.num_classes)
        self.k = k_samples
        self.num_batches = num_batches
        self.seed = seed
        self.epoch = 0
        self.batch_size = self.p * self.k

    def __iter__(self) -> Iterator[int]:
        rng = np.random.RandomState(self.seed + self.epoch)
        indices = []
        for _ in range(self.num_batches):
            # Sample P classes
            classes = rng.choice(self.num_classes, size=self.p, replace=False)
            for c in classes:
                cls_idx = self.class_indices[c]
                if len(cls_idx) >= self.k:
                    chosen = rng.choice(cls_idx, size=self.k, replace=False)
                else:
                    # Small class: sample with replacement
                    chosen = rng.choice(cls_idx, size=self.k, replace=True)
                indices.extend(chosen.tolist())
        return iter(indices)

    def __len__(self) -> int:
        return self.num_batches * self.batch_size

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch


class WeightedSampler(Sampler):
    """Weighted random sampler based on inverse class frequency.

    Args:
        dataset: Dataset with labels.
        num_samples: Samples per epoch.
        seed: Random seed.
    """

    def __init__(self, dataset, num_samples: Optional[int] = None, seed: int = 0):
        if hasattr(dataset, "targets_lt"):
            labels = np.array(dataset.targets_lt)
        elif hasattr(dataset, "targets"):
            labels = np.array(dataset.targets)
        else:
            raise ValueError("Dataset must have 'targets_lt' or 'targets' attribute.")

        class_counts = np.bincount(labels, minlength=len(set(labels)))
        weights = 1.0 / np.maximum(class_counts, 1).astype(float)
        self.sample_weights = torch.DoubleTensor([weights[l] for l in labels])
        self.num_samples = num_samples or len(labels)
        self.seed = seed
        self.epoch = 0

    def __iter__(self) -> Iterator[int]:
        g = torch.Generator()
        g.manual_seed(self.seed + self.epoch)
        indices = torch.multinomial(
            self.sample_weights, self.num_samples, replacement=True, generator=g
        )
        return iter(indices.tolist())

    def __len__(self) -> int:
        return self.num_samples

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch


def build_sampler(
    name: str,
    dataset,
    seed: int = 0,
    **kwargs,
) -> Sampler:
    """Build a sampler by name.

    Args:
        name: 'instance', 'class_balanced', 'episodic_pk', 'weighted'.
        dataset: The dataset to sample from.
        seed: Random seed.
        **kwargs: Additional args passed to the sampler.
    """
    if name == "instance":
        return InstanceBalancedSampler(dataset, seed=seed)
    elif name == "class_balanced":
        return ClassBalancedSampler(dataset, seed=seed, **kwargs)
    elif name == "episodic_pk":
        return EpisodicPKSampler(dataset, seed=seed, **kwargs)
    elif name == "weighted":
        return WeightedSampler(dataset, seed=seed, **kwargs)
    else:
        raise ValueError(f"Unknown sampler: {name}")
