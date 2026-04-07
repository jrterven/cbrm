"""Unit tests for prototype memory module."""
import pytest
import torch
import torch.nn.functional as F

from src.models.prototypes import PrototypeMemory


class TestPrototypeMemory:
    def setup_method(self):
        self.num_classes = 5
        self.feat_dim = 16
        self.M = 2
        self.memory = PrototypeMemory(
            num_classes=self.num_classes,
            feat_dim=self.feat_dim,
            num_prototypes=self.M,
            momentum=0.9,
        )

    def test_initialization_shape(self):
        assert self.memory.prototypes.shape == (5, 2, 16)
        assert self.memory.radii.shape == (5, 2)
        assert self.memory.update_counts.shape == (5, 2)

    def test_prototypes_normalized(self):
        """Prototypes should be L2-normalized."""
        norms = self.memory.prototypes.norm(dim=-1)
        assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)

    def test_assign_nearest(self):
        """Each feature should be assigned to one of its class prototypes."""
        B = 10
        features = F.normalize(torch.randn(B, self.feat_dim), dim=1)
        labels = torch.randint(0, self.num_classes, (B,))

        proto_indices, nearest_protos = self.memory.assign_nearest(features, labels)
        assert proto_indices.shape == (B,)
        assert nearest_protos.shape == (B, self.feat_dim)
        # proto_indices should be 0 or 1 (M=2)
        assert (proto_indices >= 0).all() and (proto_indices < self.M).all()

    def test_ema_update(self):
        """After EMA update, prototypes should change."""
        old_protos = self.memory.prototypes.clone()
        B = 20
        features = F.normalize(torch.randn(B, self.feat_dim), dim=1)
        labels = torch.randint(0, self.num_classes, (B,))
        proto_indices, _ = self.memory.assign_nearest(features, labels)

        self.memory.update_ema(features, labels, proto_indices)

        # At least some prototypes should have changed
        changed = ~torch.allclose(self.memory.prototypes, old_protos, atol=1e-6)
        assert changed

    def test_ema_prototypes_remain_normalized(self):
        """Prototypes should remain normalized after EMA updates."""
        B = 20
        features = F.normalize(torch.randn(B, self.feat_dim), dim=1)
        labels = torch.randint(0, self.num_classes, (B,))
        proto_indices, _ = self.memory.assign_nearest(features, labels)
        self.memory.update_ema(features, labels, proto_indices)

        norms = self.memory.prototypes.norm(dim=-1)
        assert torch.allclose(norms, torch.ones_like(norms), atol=1e-4)

    def test_initialize_from_features_single(self):
        """M=1: prototype should be close to class mean."""
        memory = PrototypeMemory(3, 8, num_prototypes=1)
        features = F.normalize(torch.randn(30, 8), dim=1)
        labels = torch.tensor([0]*10 + [1]*10 + [2]*10)
        memory.initialize_from_features(features, labels)

        for c in range(3):
            mask = labels == c
            expected = F.normalize(features[mask].mean(dim=0), dim=0)
            actual = memory.prototypes[c, 0]
            cos_sim = (expected * actual).sum()
            assert cos_sim > 0.95

    def test_save_load_state(self):
        """State should be perfectly restored."""
        state = self.memory.state_dict_custom()
        new_memory = PrototypeMemory(self.num_classes, self.feat_dim, self.M)
        new_memory.load_state_custom(state)
        assert torch.allclose(self.memory.prototypes, new_memory.prototypes)
        assert torch.allclose(self.memory.radii, new_memory.radii)

    def test_nearest_prototype_of_class(self):
        """Should return a valid prototype for each queried class."""
        B = 8
        features = F.normalize(torch.randn(B, self.feat_dim), dim=1)
        class_ids = torch.randint(0, self.num_classes, (B,))
        idx, protos = self.memory.nearest_prototype_of_class(features, class_ids)
        assert idx.shape == (B,)
        assert protos.shape == (B, self.feat_dim)
