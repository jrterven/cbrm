"""Balanced Softmax Cross-Entropy loss.

Reference: Ren et al., "Balanced Meta-Softmax for Long-Tailed Visual Recognition", NeurIPS 2020.

Applies logit adjustment: logits_adjusted = logits + log(class_prior)
where class_prior_c = n_c / sum(n_c).
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class BalancedSoftmaxLoss(nn.Module):
    """Balanced Softmax: adjusts logits by log(class_prior).

    logits_adjusted_c = logits_c + log(n_c / N)

    This is equivalent to training with the posterior-adjusted loss.

    Args:
        class_counts: (num_classes,) per-class sample counts.
    """

    def __init__(self, class_counts: np.ndarray):
        super().__init__()
        counts = np.array(class_counts, dtype=np.float64)
        counts = np.maximum(counts, 1.0)  # avoid log(0)
        log_prior = np.log(counts / counts.sum())
        self.register_buffer("log_prior", torch.FloatTensor(log_prior))

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits: (B, C) raw logits.
            targets: (B,) integer labels.

        Returns:
            Scalar balanced softmax loss.
        """
        adjusted = logits + self.log_prior.unsqueeze(0)
        return F.cross_entropy(adjusted, targets)
