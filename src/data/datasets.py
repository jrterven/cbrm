"""Dataset factory: builds datasets and dataloaders from config."""
from typing import Optional, Tuple

import numpy as np
import torch
from omegaconf import DictConfig
from torch.utils.data import DataLoader, Dataset, DistributedSampler

from src.data.cifar_lt import build_cifar_lt
from src.data.imagenet_lt import build_imagenet_lt
from src.data.places_lt import build_places_lt
from src.data.inat import build_inat
from src.data.samplers import build_sampler
from src.utils.seed import worker_init_fn


def build_datasets(cfg: DictConfig) -> Tuple[Dataset, Dataset]:
    """Build train and test datasets from config.

    Args:
        cfg: Full config with cfg.dataset section.

    Returns:
        (train_dataset, test_dataset)
    """
    ds_cfg = cfg.dataset
    name = ds_cfg.name
    root = ds_cfg.root
    supcon = cfg.get("supcon", {}).get("enabled", False)

    if name in ("cifar10", "cifar100"):
        return build_cifar_lt(
            root=root,
            dataset=name,
            imbalance_factor=ds_cfg.imbalance_factor,
            seed=cfg.seed,
            supcon=supcon,
            download=ds_cfg.get("download", True),
        )
    elif name == "imagenet_lt":
        return build_imagenet_lt(root=root, supcon=supcon)
    elif name == "places_lt":
        return build_places_lt(root=root, supcon=supcon)
    elif name == "inat":
        return build_inat(root=root, supcon=supcon)
    else:
        raise ValueError(f"Unknown dataset: {name}")


def build_loaders(
    cfg: DictConfig,
    train_dataset: Dataset,
    test_dataset: Dataset,
    distributed: bool = False,
) -> Tuple[DataLoader, DataLoader]:
    """Build train and test dataloaders.

    Args:
        cfg: Full config.
        train_dataset: Training dataset.
        test_dataset: Test dataset.
        distributed: Whether to use DistributedSampler.

    Returns:
        (train_loader, test_loader)
    """
    train_cfg = cfg.train
    batch_size = train_cfg.batch_size
    num_workers = train_cfg.get("num_workers", 4)
    pin_memory = train_cfg.get("pin_memory", True)

    # --- Train sampler ---
    if distributed:
        train_sampler = DistributedSampler(train_dataset, shuffle=True, seed=cfg.seed)
    else:
        sampler_name = train_cfg.get("sampler", "instance")
        sampler_kwargs = {}
        if sampler_name == "episodic_pk":
            sampler_kwargs["p_classes"] = train_cfg.get("p_classes", 16)
            sampler_kwargs["k_samples"] = train_cfg.get("k_samples", 8)
            sampler_kwargs["num_batches"] = train_cfg.get("num_batches", 200)
        train_sampler = build_sampler(sampler_name, train_dataset, seed=cfg.seed, **sampler_kwargs)

    # For episodic sampler, batch_size = P*K, no shuffle needed
    is_episodic = train_cfg.get("sampler", "instance") == "episodic_pk"
    effective_batch_size = batch_size
    if is_episodic and not distributed:
        effective_batch_size = train_cfg.get("p_classes", 16) * train_cfg.get("k_samples", 8)

    train_loader = DataLoader(
        train_dataset,
        batch_size=effective_batch_size if not is_episodic else (train_cfg.get("p_classes", 16) * train_cfg.get("k_samples", 8)),
        sampler=train_sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True,
        worker_init_fn=worker_init_fn,
    )

    # --- Test loader ---
    test_loader = DataLoader(
        test_dataset,
        batch_size=train_cfg.get("eval_batch_size", 256),
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )

    return train_loader, test_loader
