"""LDAM loss with Deferred Re-Weighting (DRW).

Reference: Cao et al., "Learning Imbalanced Datasets with Label-Distribution-Aware Margin Loss", NeurIPS 2019.
"""
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_ldam_margins(class_counts: np.ndarray, max_margin: float = 0.5) -> torch.Tensor:
    """Compute per-class LDAM margins: Delta_c = C / n_c^{1/4}.

    The constant C is set so the maximum margin equals ``max_margin``.

    Args:
        class_counts: (num_classes,) array of per-class sample counts.
        max_margin: Maximum margin (applied to the rarest class).

    Returns:
        margins: (num_classes,) tensor of per-class margins.
    """
    class_counts = np.array(class_counts, dtype=np.float64)
    m = 1.0 / np.power(class_counts, 0.25)
    # Normalize so max margin = max_margin
    m = m * (max_margin / m.max())
    return torch.FloatTensor(m)


def compute_drw_weights(class_counts: np.ndarray, beta: float = 0.9999) -> torch.Tensor:
    """Compute effective-number-based class weights for DRW.

    w_c = (1 - beta) / (1 - beta^{n_c}), then normalized.

    Args:
        class_counts: (num_classes,) per-class counts.
        beta: Effective number parameter.

    Returns:
        weights: (num_classes,) normalized per-class weights.
    """
    effective_num = 1.0 - np.power(beta, class_counts)
    weights = (1.0 - beta) / np.maximum(effective_num, 1e-8)
    weights = weights / weights.sum() * len(class_counts)
    return torch.FloatTensor(weights)


class LDAMLoss(nn.Module):
    """Label-Distribution-Aware Margin Loss.

    Applies per-class additive margins to logits:
        logits_adjusted[y] = logits[y] - Delta_y

    Supports deferred re-weighting (DRW): class weights are applied
    only after a configurable number of epochs.

    Args:
        class_counts: (num_classes,) per-class sample counts.
        max_margin: Maximum margin value.
        drw_start_epoch: Epoch at which to enable DRW (0 = always on).
        beta: Effective number beta for DRW weights.
    """

    def __init__(
        self,
        class_counts: np.ndarray,
        max_margin: float = 0.5,
        drw_start_epoch: int = 160,
        beta: float = 0.9999,
    ):
        super().__init__()
        self.drw_start_epoch = drw_start_epoch

        margins = compute_ldam_margins(class_counts, max_margin)
        self.register_buffer("margins", margins)

        drw_weights = compute_drw_weights(class_counts, beta)
        self.register_buffer("drw_weights", drw_weights)

        uniform_weights = torch.ones(len(class_counts))
        self.register_buffer("uniform_weights", uniform_weights)

        self.current_epoch = 0

    def set_epoch(self, epoch: int) -> None:
        """Update the current epoch (for DRW scheduling)."""
        self.current_epoch = epoch

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits: (B, C) raw logits.
            targets: (B,) integer labels.

        Returns:
            Scalar LDAM loss.
        """
        # Apply class-specific margin to the logit of the true class
        batch_margins = self.margins[targets]  # (B,)
        # Subtract margin only from the true-class logit
        logits_adjusted = logits.clone()
        logits_adjusted[torch.arange(logits.size(0), device=logits.device), targets] -= batch_margins

        # Select weights based on epoch
        if self.current_epoch >= self.drw_start_epoch:
            weight = self.drw_weights
        else:
            weight = self.uniform_weights

        return F.cross_entropy(logits_adjusted, targets, weight=weight)
