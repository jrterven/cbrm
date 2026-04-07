"""Regularizers for CBRM Stage 2: compactness and prototype separation."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class CompactnessLoss(nn.Module):
    """Encourage features to remain near their assigned prototype.

    L_compact = (1/B) * sum_i (1 - cos(z_i, mu_{y_i, m_i}))

    where mu_{y_i, m_i} is the nearest prototype of z_i's class.
    """

    def forward(
        self,
        features: torch.Tensor,
        nearest_protos: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            features: (B, D) L2-normalized features.
            nearest_protos: (B, D) L2-normalized nearest intra-class prototypes.

        Returns:
            Scalar compactness loss.
        """
        # Cosine distance = 1 - cosine similarity
        cos_sim = (features * nearest_protos).sum(dim=1)  # (B,)
        loss = (1.0 - cos_sim).mean()
        return loss


class PrototypeSeparationLoss(nn.Module):
    """Discourage prototype collapse across different classes.

    For each pair of prototypes from different classes, penalize
    high cosine similarity.

    L_sep = (1/P) * sum_{(c,m) != (c',m')} max(0, cos(mu_{c,m}, mu_{c',m'}) - margin_sep)

    where the sum is over inter-class prototype pairs. We use the hardest
    inter-class pairs per prototype for efficiency.

    Args:
        margin: Similarity threshold above which penalty is applied.
    """

    def __init__(self, margin: float = 0.0):
        super().__init__()
        self.margin = margin

    def forward(self, prototypes: torch.Tensor) -> torch.Tensor:
        """
        Args:
            prototypes: (C, M, D) L2-normalized prototype tensor.

        Returns:
            Scalar separation loss.
        """
        C, M, D = prototypes.shape
        # Flatten to (C*M, D)
        flat = prototypes.reshape(C * M, D)  # already normalized

        # Cosine similarity matrix: (C*M, C*M)
        sim = torch.mm(flat, flat.T)

        # Create mask for inter-class pairs
        # class_ids[i] = class index of prototype i
        class_ids = torch.arange(C, device=prototypes.device).unsqueeze(1).expand(C, M).reshape(-1)
        inter_class_mask = class_ids.unsqueeze(0) != class_ids.unsqueeze(1)

        # Apply margin and ReLU
        violations = F.relu(sim - self.margin) * inter_class_mask.float()

        # Average over inter-class pairs
        num_pairs = inter_class_mask.sum().clamp(min=1)
        loss = violations.sum() / num_pairs

        return loss
