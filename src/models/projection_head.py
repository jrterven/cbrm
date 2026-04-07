"""Projection head for supervised contrastive learning."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ProjectionHead(nn.Module):
    """MLP projection head for contrastive learning.

    Architecture: Linear -> BN -> ReLU -> Linear
    Output is L2-normalized.

    Args:
        in_dim: Input feature dimension.
        hidden_dim: Hidden layer dimension.
        out_dim: Output projection dimension.
    """

    def __init__(self, in_dim: int, hidden_dim: int = 256, out_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Project features and L2-normalize.

        Args:
            x: (B, in_dim) features.

        Returns:
            z: (B, out_dim) L2-normalized projections.
        """
        z = self.net(x)
        return F.normalize(z, p=2, dim=1)
