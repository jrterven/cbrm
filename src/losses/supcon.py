"""Supervised Contrastive Loss.

Reference: Khosla et al., "Supervised Contrastive Learning", NeurIPS 2020.

Supports both SupCon (supervised) and SimCLR-style (self-supervised) modes.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class SupConLoss(nn.Module):
    """Supervised Contrastive Loss.

    For each anchor, positives are all samples with the same label
    (excluding the anchor itself). Negatives are all samples with
    different labels.

    L = sum_i { -1/|P(i)| * sum_{p in P(i)} log[
            exp(z_i . z_p / tau) / sum_{a != i} exp(z_i . z_a / tau)
        ]}

    Args:
        temperature: Temperature scaling factor (tau).
    """

    def __init__(self, temperature: float = 0.07):
        super().__init__()
        self.temperature = temperature

    def forward(
        self,
        features: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        """Compute SupCon loss.

        Args:
            features: (B, D) or (2*B, D) L2-normalized feature vectors.
                If two-view, features should be [view1; view2] concatenated.
            labels: (B,) or (2*B,) labels corresponding to features.
                If two-view, labels should be [labels; labels] concatenated.

        Returns:
            Scalar loss.
        """
        device = features.device
        B = features.size(0)

        # Similarity matrix: (B, B)
        sim = torch.matmul(features, features.T) / self.temperature

        # Mask: same label = positive pair (excluding self)
        label_eq = labels.unsqueeze(0) == labels.unsqueeze(1)  # (B, B)
        self_mask = ~torch.eye(B, dtype=torch.bool, device=device)
        positive_mask = label_eq & self_mask  # (B, B)

        # For numerical stability, subtract max
        sim_max, _ = sim.max(dim=1, keepdim=True)
        sim = sim - sim_max.detach()

        # Denominator: sum over all non-self entries
        exp_sim = torch.exp(sim) * self_mask.float()
        log_denom = torch.log(exp_sim.sum(dim=1, keepdim=True) + 1e-12)

        # Log prob of positives
        log_prob = sim - log_denom  # (B, B)

        # Average over positive pairs
        num_positives = positive_mask.sum(dim=1)  # (B,)
        # Avoid division by zero (samples with no positive pairs)
        valid = num_positives > 0
        if valid.sum() == 0:
            return torch.tensor(0.0, device=device, requires_grad=True)

        mean_log_prob = (log_prob * positive_mask.float()).sum(dim=1) / num_positives.clamp(min=1)
        loss = -mean_log_prob[valid].mean()

        return loss
