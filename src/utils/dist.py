"""Distributed training helpers."""
import os
import functools
from typing import Any, Callable, TypeVar

import torch
import torch.distributed as dist

F = TypeVar("F", bound=Callable[..., Any])


def is_dist_initialized() -> bool:
    return dist.is_available() and dist.is_initialized()


def get_rank() -> int:
    if not is_dist_initialized():
        return 0
    return dist.get_rank()


def get_world_size() -> int:
    if not is_dist_initialized():
        return 1
    return dist.get_world_size()


def is_main_process() -> bool:
    return get_rank() == 0


def setup_distributed() -> None:
    """Initialize DDP from environment variables set by torchrun."""
    if "RANK" not in os.environ:
        return
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])

    torch.cuda.set_device(local_rank)
    dist.init_process_group(
        backend="nccl",
        rank=rank,
        world_size=world_size,
    )
    # Sync all processes
    dist.barrier()


def cleanup_distributed() -> None:
    if is_dist_initialized():
        dist.destroy_process_group()


def rank_zero_only(fn: F) -> F:
    """Decorator that only executes function on rank 0."""
    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        if is_main_process():
            return fn(*args, **kwargs)
        return None
    return wrapper  # type: ignore


def reduce_tensor(tensor: torch.Tensor, average: bool = True) -> torch.Tensor:
    """All-reduce a tensor across processes."""
    if not is_dist_initialized():
        return tensor
    rt = tensor.clone()
    dist.all_reduce(rt, op=dist.ReduceOp.SUM)
    if average:
        rt /= get_world_size()
    return rt
