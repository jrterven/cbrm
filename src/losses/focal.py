"""Focal Loss for long-tailed classification.

Reference: Lin et al., "Focal Loss for Dense Object Detection", ICCV 2017.
"""
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """Focal Loss: FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t).

    Args:
        gamma: Focusing parameter (higher = more focus on hard examples).
        alpha: Optional per-class weight tensor of shape (num_classes,).
            If None, no class weighting is applied.
    """

    def __init__(self, gamma: float = 2.0, alpha: Optional[torch.Tensor] = None):
        super().__init__()
        self.gamma = gamma
        if alpha is not None:
            self.register_buffer("alpha", alpha)
        else:
            self.alpha = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits: (B, C) raw logits.
            targets: (B,) integer labels.

        Returns:
            Scalar focal loss.
        """
        log_probs = F.log_softmax(logits, dim=1)
        probs = log_probs.exp()

        # Gather probabilities of the correct class
        targets_one_hot = F.one_hot(targets, num_classes=logits.size(1)).float()
        pt = (probs * targets_one_hot).sum(dim=1)  # (B,)
        log_pt = (log_probs * targets_one_hot).sum(dim=1)  # (B,)

        focal_weight = (1.0 - pt) ** self.gamma

        loss = -focal_weight * log_pt  # (B,)

        if self.alpha is not None:
            alpha_t = self.alpha[targets]
            loss = alpha_t * loss

        return loss.mean()
