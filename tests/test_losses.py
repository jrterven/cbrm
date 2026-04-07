"""Unit tests for loss functions."""
import numpy as np
import pytest
import torch

from src.losses.balanced_softmax import BalancedSoftmaxLoss
from src.losses.ce import CrossEntropyLoss
from src.losses.focal import FocalLoss
from src.losses.ldam import LDAMLoss, compute_ldam_margins, compute_drw_weights
from src.losses.supcon import SupConLoss


class TestCrossEntropyLoss:
    def test_basic_output(self):
        loss_fn = CrossEntropyLoss()
        logits = torch.randn(8, 10)
        targets = torch.randint(0, 10, (8,))
        loss = loss_fn(logits, targets)
        assert loss.dim() == 0
        assert loss.item() > 0

    def test_weighted(self):
        weight = torch.ones(10) * 2.0
        loss_fn = CrossEntropyLoss(weight=weight)
        logits = torch.randn(8, 10)
        targets = torch.randint(0, 10, (8,))
        loss = loss_fn(logits, targets)
        assert loss.item() > 0


class TestFocalLoss:
    def test_basic_output(self):
        loss_fn = FocalLoss(gamma=2.0)
        logits = torch.randn(8, 10)
        targets = torch.randint(0, 10, (8,))
        loss = loss_fn(logits, targets)
        assert loss.dim() == 0
        assert loss.item() > 0

    def test_gamma_zero_matches_ce(self):
        """With gamma=0, focal loss should be equivalent to CE."""
        torch.manual_seed(42)
        logits = torch.randn(16, 5)
        targets = torch.randint(0, 5, (16,))

        focal = FocalLoss(gamma=0.0)(logits, targets)
        ce = CrossEntropyLoss()(logits, targets)
        assert abs(focal.item() - ce.item()) < 1e-4


class TestBalancedSoftmaxLoss:
    def test_basic_output(self):
        class_counts = np.array([500, 300, 100, 50, 10])
        loss_fn = BalancedSoftmaxLoss(class_counts)
        logits = torch.randn(8, 5)
        targets = torch.randint(0, 5, (8,))
        loss = loss_fn(logits, targets)
        assert loss.dim() == 0
        assert loss.item() > 0

    def test_uniform_reduces_to_ce(self):
        """With uniform class counts, BS should be close to CE."""
        class_counts = np.ones(10) * 100
        bs = BalancedSoftmaxLoss(class_counts)
        ce = CrossEntropyLoss()

        torch.manual_seed(42)
        logits = torch.randn(16, 10)
        targets = torch.randint(0, 10, (16,))

        bs_loss = bs(logits, targets)
        ce_loss = ce(logits, targets)
        # The log_prior = log(1/10) which is constant, shifts all logits equally
        # so the loss values should be very close
        assert abs(bs_loss.item() - ce_loss.item()) < 1e-4

    def test_log_prior_shape(self):
        class_counts = np.array([100, 50, 10])
        loss_fn = BalancedSoftmaxLoss(class_counts)
        assert loss_fn.log_prior.shape == (3,)
        # Log prior should have larger value for more frequent class
        assert loss_fn.log_prior[0] > loss_fn.log_prior[2]


class TestLDAMLoss:
    def test_basic_output(self):
        class_counts = np.array([500, 300, 100, 50, 10])
        loss_fn = LDAMLoss(class_counts)
        logits = torch.randn(8, 5)
        targets = torch.randint(0, 5, (8,))
        loss = loss_fn(logits, targets)
        assert loss.dim() == 0
        assert loss.item() > 0

    def test_margins_ordering(self):
        """Rare classes should have larger margins."""
        counts = np.array([500, 100, 10])
        margins = compute_ldam_margins(counts, max_margin=0.5)
        # Rarest class (count=10) should have largest margin
        assert margins[2] > margins[1] > margins[0]
        assert margins[2].item() == pytest.approx(0.5, abs=0.01)

    def test_drw_weights(self):
        counts = np.array([500, 100, 10])
        weights = compute_drw_weights(counts)
        assert weights.shape == (3,)
        # Rarest class should get highest weight
        assert weights[2] > weights[0]

    def test_drw_schedule(self):
        """Before drw_start_epoch, uniform weights; after, DRW weights."""
        counts = np.array([500, 100, 10])
        loss_fn = LDAMLoss(counts, drw_start_epoch=5)

        logits = torch.randn(8, 3)
        targets = torch.randint(0, 3, (8,))

        loss_fn.set_epoch(0)
        loss_before = loss_fn(logits, targets)

        loss_fn.set_epoch(5)
        loss_after = loss_fn(logits, targets)

        # Both should be valid losses
        assert loss_before.item() > 0
        assert loss_after.item() > 0


class TestSupConLoss:
    def test_basic_output(self):
        loss_fn = SupConLoss(temperature=0.07)
        features = torch.nn.functional.normalize(torch.randn(16, 128), dim=1)
        labels = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3, 0, 0, 1, 1, 2, 2, 3, 3])
        loss = loss_fn(features, labels)
        assert loss.dim() == 0
        assert loss.item() > 0

    def test_identical_features(self):
        """All same-class features identical should give low loss."""
        loss_fn = SupConLoss(temperature=0.5)
        feat = torch.nn.functional.normalize(torch.randn(1, 64), dim=1)
        features = feat.repeat(4, 1)
        # Add slight noise
        features = features + torch.randn_like(features) * 0.001
        features = torch.nn.functional.normalize(features, dim=1)
        labels = torch.zeros(4, dtype=torch.long)
        loss = loss_fn(features, labels)
        # With all same class, no negatives, but the loss should still be computable
        assert not torch.isnan(loss)

    def test_no_positives_no_crash(self):
        """Each sample has a unique label: should handle gracefully."""
        loss_fn = SupConLoss()
        features = torch.nn.functional.normalize(torch.randn(4, 32), dim=1)
        labels = torch.arange(4)
        loss = loss_fn(features, labels)
        assert loss.item() == 0.0
