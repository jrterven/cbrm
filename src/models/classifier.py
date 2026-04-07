"""Classifiers: normalized linear (cosine) and standard linear."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class NormLinear(nn.Module):
    """Normalized linear classifier (cosine classifier).

    Computes: logits = s * (w_norm^T @ z_norm)
    where both weights and features are L2-normalized.

    Args:
        in_features: Input feature dimension.
        num_classes: Number of output classes.
        scale: Temperature / scale factor s.
    """

    def __init__(self, in_features: int, num_classes: int, scale: float = 30.0):
        super().__init__()
        self.in_features = in_features
        self.num_classes = num_classes
        self.scale = scale
        self.weight = nn.Parameter(torch.Tensor(num_classes, in_features))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute cosine logits.

        Args:
            x: (B, in_features) feature vectors.

        Returns:
            logits: (B, num_classes).
        """
        x_norm = F.normalize(x, p=2, dim=1)
        w_norm = F.normalize(self.weight, p=2, dim=1)
        return self.scale * F.linear(x_norm, w_norm)

    def forward_with_normalized(self, z_norm: torch.Tensor) -> torch.Tensor:
        """Compute logits when features are already normalized.

        Args:
            z_norm: (B, in_features) L2-normalized features.

        Returns:
            logits: (B, num_classes).
        """
        w_norm = F.normalize(self.weight, p=2, dim=1)
        return self.scale * F.linear(z_norm, w_norm)

    @torch.no_grad()
    def get_normalized_weights(self) -> torch.Tensor:
        """Return L2-normalized weight matrix (num_classes, in_features)."""
        return F.normalize(self.weight, p=2, dim=1)


class LinearClassifier(nn.Module):
    """Standard linear classifier (no normalization).

    Args:
        in_features: Input feature dimension.
        num_classes: Number of output classes.
    """

    def __init__(self, in_features: int, num_classes: int):
        super().__init__()
        self.fc = nn.Linear(in_features, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


def build_classifier(
    name: str,
    in_features: int,
    num_classes: int,
    scale: float = 30.0,
) -> nn.Module:
    """Build a classifier by name.

    Args:
        name: 'norm_linear' or 'linear'.
        in_features: Feature dimension.
        num_classes: Number of classes.
        scale: Scale for NormLinear.
    """
    if name == "norm_linear":
        return NormLinear(in_features, num_classes, scale=scale)
    elif name == "linear":
        return LinearClassifier(in_features, num_classes)
    else:
        raise ValueError(f"Unknown classifier: {name}")
