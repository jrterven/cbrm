"""Training hooks: LR scheduling, DRW reweighting, prototype warmup."""
from typing import Optional

import torch.optim as optim

from src.losses.ldam import LDAMLoss


class LRSchedulerHook:
    """Wrapper to step the LR scheduler after each epoch."""

    def __init__(self, scheduler: optim.lr_scheduler.LRScheduler):
        self.scheduler = scheduler

    def on_epoch_end(self, epoch: int) -> None:
        self.scheduler.step()

    def get_last_lr(self) -> float:
        return self.scheduler.get_last_lr()[0]


class DRWHook:
    """Deferred Re-Weighting hook: notifies LDAM loss of current epoch."""

    def __init__(self, loss_fn: LDAMLoss):
        self.loss_fn = loss_fn

    def on_epoch_start(self, epoch: int) -> None:
        self.loss_fn.set_epoch(epoch)


class CBRMWarmupHook:
    """Controls when CBR loss is enabled based on warmup epochs.

    During warmup, only anchor + regularizer losses are active.
    After warmup, full CBR loss is enabled.
    """

    def __init__(self, warmup_epochs: int = 3):
        self.warmup_epochs = warmup_epochs
        self.cbr_enabled = False

    def on_epoch_start(self, epoch: int) -> None:
        self.cbr_enabled = epoch >= self.warmup_epochs

    def is_cbr_enabled(self) -> bool:
        return self.cbr_enabled
