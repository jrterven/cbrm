"""Multi-prototype class representation with EMA updates.

Each class c has M prototypes mu[c, m]. Features are assigned to their
nearest intra-class prototype. Prototypes are updated via exponential
moving average. Per-prototype radius is tracked for adaptive sigma.
"""
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class PrototypeMemory(nn.Module):
    """Maintains M prototypes per class with EMA updates.

    Args:
        num_classes: Total number of classes.
        feat_dim: Feature dimension.
        num_prototypes: Number of prototypes per class (M).
        momentum: EMA momentum for prototype updates.
        radius_momentum: EMA momentum for radius estimation.
    """

    def __init__(
        self,
        num_classes: int,
        feat_dim: int,
        num_prototypes: int = 2,
        momentum: float = 0.99,
        radius_momentum: float = 0.99,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.feat_dim = feat_dim
        self.M = num_prototypes
        self.momentum = momentum
        self.radius_momentum = radius_momentum

        # Prototypes: (num_classes, M, feat_dim) — stored as buffers (not trained via backprop)
        self.register_buffer("prototypes", torch.randn(num_classes, num_prototypes, feat_dim))
        # L2-normalize initial prototypes
        self.prototypes.data = F.normalize(self.prototypes.data, p=2, dim=-1)

        # Per-prototype radius (average distance of assigned features)
        self.register_buffer("radii", torch.ones(num_classes, num_prototypes) * 0.1)

        # Count of updates per prototype (for diagnostics)
        self.register_buffer("update_counts", torch.zeros(num_classes, num_prototypes, dtype=torch.long))

    @torch.no_grad()
    def assign_nearest(
        self,
        features: torch.Tensor,
        labels: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Assign each feature to its nearest intra-class prototype.

        Args:
            features: (B, feat_dim) L2-normalized features.
            labels: (B,) integer class labels.

        Returns:
            proto_indices: (B,) index m of nearest prototype within each sample's class.
            nearest_protos: (B, feat_dim) the nearest prototype vectors.
        """
        B = features.size(0)
        # Gather prototypes for each sample's class: (B, M, feat_dim)
        class_protos = self.prototypes[labels]  # (B, M, feat_dim)

        # Cosine similarity (features are normalized)
        # (B, 1, feat_dim) @ (B, feat_dim, M) -> (B, 1, M) -> (B, M)
        sims = torch.bmm(features.unsqueeze(1), class_protos.transpose(1, 2)).squeeze(1)

        proto_indices = sims.argmax(dim=1)  # (B,)
        nearest_protos = class_protos[torch.arange(B, device=features.device), proto_indices]
        return proto_indices, nearest_protos

    @torch.no_grad()
    def update_ema(
        self,
        features: torch.Tensor,
        labels: torch.Tensor,
        proto_indices: torch.Tensor,
    ) -> None:
        """Update prototypes and radii via EMA.

        Args:
            features: (B, feat_dim) L2-normalized features.
            labels: (B,) class labels.
            proto_indices: (B,) intra-class prototype indices from assign_nearest.
        """
        mu = self.momentum
        rmu = self.radius_momentum

        for c in labels.unique():
            mask_c = labels == c
            feats_c = features[mask_c]
            pidx_c = proto_indices[mask_c]

            for m in range(self.M):
                mask_m = pidx_c == m
                if mask_m.sum() == 0:
                    continue
                feats_m = feats_c[mask_m]
                mean_feat = feats_m.mean(dim=0)
                mean_feat = F.normalize(mean_feat, p=2, dim=0)

                # EMA update prototype
                self.prototypes[c, m] = mu * self.prototypes[c, m] + (1 - mu) * mean_feat
                self.prototypes[c, m] = F.normalize(self.prototypes[c, m], p=2, dim=0)

                # EMA update radius (average cosine distance)
                dists = 1.0 - (feats_m * self.prototypes[c, m].unsqueeze(0)).sum(dim=1)
                avg_dist = dists.mean()
                self.radii[c, m] = rmu * self.radii[c, m] + (1 - rmu) * avg_dist

                self.update_counts[c, m] += mask_m.sum()

    @torch.no_grad()
    def nearest_prototype_of_class(
        self,
        features: torch.Tensor,
        class_ids: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Find nearest prototype of specified classes for each feature.

        Args:
            features: (B, feat_dim) L2-normalized features.
            class_ids: (B,) class indices to look up.

        Returns:
            proto_indices: (B,) intra-class prototype index.
            nearest_protos: (B, feat_dim) prototype vectors.
        """
        return self.assign_nearest(features, class_ids)

    def get_class_prototypes(self, class_id: int) -> torch.Tensor:
        """Return all M prototypes for a given class.

        Returns:
            (M, feat_dim) prototypes.
        """
        return self.prototypes[class_id]

    def get_class_radius(self, class_id: int) -> torch.Tensor:
        """Return average radius across prototypes for a class."""
        return self.radii[class_id].mean()

    def state_dict_custom(self) -> Dict[str, torch.Tensor]:
        """Return state for checkpointing."""
        return {
            "prototypes": self.prototypes.clone(),
            "radii": self.radii.clone(),
            "update_counts": self.update_counts.clone(),
        }

    def load_state_custom(self, state: Dict[str, torch.Tensor]) -> None:
        """Load state from checkpoint."""
        self.prototypes.copy_(state["prototypes"])
        self.radii.copy_(state["radii"])
        self.update_counts.copy_(state["update_counts"])

    @torch.no_grad()
    def initialize_from_features(
        self,
        features: torch.Tensor,
        labels: torch.Tensor,
    ) -> None:
        """Initialize prototypes from a batch of features using k-means-like assignment.

        For M=1, uses class mean. For M>1, uses random partitioning + means.

        Args:
            features: (N, feat_dim) L2-normalized features.
            labels: (N,) class labels.
        """
        for c in range(self.num_classes):
            mask = labels == c
            if mask.sum() == 0:
                continue
            feats_c = features[mask]

            if self.M == 1:
                mean = F.normalize(feats_c.mean(dim=0), p=2, dim=0)
                self.prototypes[c, 0] = mean
            else:
                # Random partition into M groups
                n = feats_c.size(0)
                perm = torch.randperm(n, device=features.device)
                splits = torch.chunk(perm, self.M)
                for m, idx in enumerate(splits):
                    if len(idx) > 0:
                        mean = F.normalize(feats_c[idx].mean(dim=0), p=2, dim=0)
                        self.prototypes[c, m] = mean
