"""Miscellaneous utilities: AMP, timers, etc."""
import time
from typing import Optional

import torch


def build_amp_scaler(enabled: bool = True) -> Optional[torch.amp.GradScaler]:
    """Build a GradScaler for AMP, or None if disabled."""
    if enabled and torch.cuda.is_available():
        return torch.amp.GradScaler("cuda")
    return None


class ETA:
    """Simple ETA tracker."""

    def __init__(self, total_steps: int):
        self.total = total_steps
        self.start = time.time()

    def step(self, current: int) -> str:
        elapsed = time.time() - self.start
        if current == 0:
            return "ETA: --:--:--"
        rate = elapsed / current
        remaining = rate * (self.total - current)
        h, rem = divmod(int(remaining), 3600)
        m, s = divmod(rem, 60)
        return f"ETA: {h:02d}:{m:02d}:{s:02d}"


def count_parameters(model: torch.nn.Module, trainable_only: bool = True) -> int:
    """Count parameters in a model."""
    if trainable_only:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    return sum(p.numel() for p in model.parameters())


def freeze_module(module: torch.nn.Module) -> None:
    """Freeze all parameters of a module."""
    for p in module.parameters():
        p.requires_grad = False


def unfreeze_module(module: torch.nn.Module) -> None:
    """Unfreeze all parameters of a module."""
    for p in module.parameters():
        p.requires_grad = True
