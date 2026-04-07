"""Distributed training setup and utilities."""
import os
from typing import Optional, Tuple

import torch
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP

from src.utils.dist import setup_distributed, cleanup_distributed, get_rank, get_world_size, is_dist_initialized


def init_distributed() -> Tuple[int, int, bool]:
    """Initialize distributed training if env vars are set.

    Returns:
        (rank, world_size, is_distributed)
    """
    if "RANK" in os.environ:
        setup_distributed()
        return get_rank(), get_world_size(), True
    return 0, 1, False


def wrap_ddp(
    model: nn.Module,
    device_id: int,
    find_unused_parameters: bool = False,
) -> nn.Module:
    """Wrap model in DistributedDataParallel.

    Args:
        model: Model already on the correct device.
        device_id: CUDA device index.
        find_unused_parameters: DDP flag.

    Returns:
        DDP-wrapped model, or the original model if not distributed.
    """
    if is_dist_initialized():
        return DDP(
            model,
            device_ids=[device_id],
            output_device=device_id,
            find_unused_parameters=find_unused_parameters,
        )
    return model


def get_device() -> torch.device:
    """Get the appropriate device for the current process."""
    if is_dist_initialized():
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        return torch.device(f"cuda:{local_rank}")
    elif torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def finalize() -> None:
    """Clean up distributed resources."""
    cleanup_distributed()
