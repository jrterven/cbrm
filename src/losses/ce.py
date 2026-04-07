"""Standard cross-entropy loss wrapper."""
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class CrossEntropyLoss(nn.Module):
    """Standard cross-entropy loss with optional per-class weighting.

    Args:
        weight: Optional (num_classes,) tensor of per-class weights.
        label_smoothing: Label smoothing factor (0 = no smoothing).
    """

    def __init__(
        self,
        weight: Optional[torch.Tensor] = None,
        label_smoothing: float = 0.0,
    ):
        super().__init__()
        self.register_buffer("weight", weight)
        self.label_smoothing = label_smoothing

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits: (B, C) raw logits.
            targets: (B,) integer labels.

        Returns:
            Scalar loss.
        """
        return F.cross_entropy(
            logits, targets,
            weight=self.weight,
            label_smoothing=self.label_smoothing,
        )
