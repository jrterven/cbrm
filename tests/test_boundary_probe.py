"""Unit tests for CBRM boundary probe, tangent thickening, and risk aggregation."""
import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from src.losses.cbrm import (
    bisect_boundary,
    classwise_risk,
    compute_margin_violations,
    find_hardest_negative_class,
    find_random_negative_class,
    thicken_tangent,
    CBRMLoss,
)
from src.models.prototypes import PrototypeMemory


class TestHardestNegativeClass:
    def test_excludes_true_class(self):
        logits = torch.tensor([[10.0, 5.0, 3.0], [1.0, 8.0, 6.0]])
        labels = torch.tensor([0, 1])
        neg = find_hardest_negative_class(logits, labels)
        assert neg[0].item() == 1  # class 0 excluded, next highest is class 1
        assert neg[1].item() == 2  # class 1 excluded, next highest is class 2

    def test_batch_shape(self):
        logits = torch.randn(32, 10)
        labels = torch.randint(0, 10, (32,))
        neg = find_hardest_negative_class(logits, labels)
        assert neg.shape == (32,)
        assert (neg != labels).all()


class TestRandomNegativeClass:
    def test_excludes_true_class(self):
        labels = torch.tensor([0, 1, 2, 3, 4])
        for _ in range(20):
            neg = find_random_negative_class(labels, num_classes=5)
            assert (neg != labels).all()


class TestBisectBoundary:
    def test_probes_approach_boundary(self):
        """After bisection, logit_true and logit_neg should be close."""
        torch.manual_seed(42)
        B, D, C = 8, 16, 5

        features = F.normalize(torch.randn(B, D), dim=1)
        labels = torch.randint(0, C, (B,))
        neg_classes = torch.randint(0, C - 1, (B,))
        neg_classes = neg_classes + (neg_classes >= labels).long()

        pos_protos = F.normalize(torch.randn(B, D), dim=1)
        neg_protos = F.normalize(torch.randn(B, D), dim=1)
        classifier_weight = F.normalize(torch.randn(C, D), dim=1)
        scale = 10.0

        probes, t_stars = bisect_boundary(
            features, pos_protos, neg_protos,
            classifier_weight, scale,
            labels, neg_classes,
            num_steps=20, t_max=2.0,
        )

        assert probes.shape == (B, D)
        assert t_stars.shape == (B,)

        # Check that probes are normalized
        norms = probes.norm(dim=1)
        assert torch.allclose(norms, torch.ones(B), atol=1e-5)

        # Check logit difference at boundary is small
        w_true = classifier_weight[labels]
        w_neg = classifier_weight[neg_classes]
        logit_true = scale * (probes * w_true).sum(dim=1)
        logit_neg = scale * (probes * w_neg).sum(dim=1)
        diff = (logit_true - logit_neg).abs()
        # After 20 steps, some probes should be close to boundary
        # But some may not converge if boundary is out of t_max range
        assert (diff < 5.0).sum() >= B // 4

    def test_t_stars_bounded(self):
        """t* should be in [0, t_max]."""
        B, D, C = 4, 8, 3
        features = F.normalize(torch.randn(B, D), dim=1)
        labels = torch.zeros(B, dtype=torch.long)
        neg_classes = torch.ones(B, dtype=torch.long)
        pos_protos = F.normalize(torch.randn(B, D), dim=1)
        neg_protos = F.normalize(torch.randn(B, D), dim=1)
        w = F.normalize(torch.randn(C, D), dim=1)

        _, t_stars = bisect_boundary(
            features, pos_protos, neg_protos, w, 10.0,
            labels, neg_classes, num_steps=5, t_max=0.8,
        )
        assert (t_stars >= 0).all()
        assert (t_stars <= 0.8 + 1e-6).all()


class TestThickenTangent:
    def test_output_normalized(self):
        B, D = 16, 32
        probes = F.normalize(torch.randn(B, D), dim=1)
        direction = F.normalize(torch.randn(B, D), dim=1)
        sigma = torch.tensor(0.05)

        thickened = thicken_tangent(probes, direction, sigma)
        norms = thickened.norm(dim=1)
        assert torch.allclose(norms, torch.ones(B), atol=1e-5)

    def test_perturbation_orthogonal_to_direction(self):
        """The effective perturbation should be orthogonal to the direction."""
        torch.manual_seed(0)
        B, D = 100, 64
        probes = F.normalize(torch.randn(B, D), dim=1)
        direction = F.normalize(torch.randn(B, D), dim=1)
        sigma = torch.tensor(0.1)

        thickened = thicken_tangent(probes, direction, sigma)

        # The difference (unnormalized) should have small component along direction
        diff = thickened - probes  # Not exactly the perturbation due to normalization, but approximate
        # Project diff onto direction
        proj = (diff * direction).sum(dim=1)
        # Should be small relative to the perturbation magnitude
        # Due to normalization, this isn't exactly zero, but should be small
        assert proj.abs().mean() < 0.05


class TestComputeMarginViolations:
    def test_output_shape(self):
        B, D, C = 8, 16, 5
        probes = F.normalize(torch.randn(B, D), dim=1)
        labels = torch.randint(0, C, (B,))
        neg_classes = torch.randint(0, C - 1, (B,))
        neg_classes = neg_classes + (neg_classes >= labels).long()
        w = F.normalize(torch.randn(C, D), dim=1)
        gamma = torch.tensor(0.2)

        violations = compute_margin_violations(probes, labels, neg_classes, w, 10.0, gamma)
        assert violations.shape == (B,)
        assert (violations >= 0).all()  # softplus is non-negative

    def test_large_margin_no_violation(self):
        """If margin is very large, violations should be near zero."""
        B, D, C = 4, 8, 2
        w = F.normalize(torch.randn(C, D), dim=1)
        # Construct probes that are perfectly aligned with class 0
        probes = w[0:1].expand(B, -1).clone()
        labels = torch.zeros(B, dtype=torch.long)
        neg_classes = torch.ones(B, dtype=torch.long)
        gamma = torch.tensor(0.0)

        violations = compute_margin_violations(probes, labels, neg_classes, w, 30.0, gamma)
        # Margin should be large (probe = w_true), so violations ~ softplus(-large) ≈ 0
        assert violations.max() < 0.1


class TestClasswiseRisk:
    def test_mean_risk(self):
        violations = torch.tensor([1.0, 2.0, 3.0, 4.0])
        labels = torch.tensor([0, 0, 1, 1])
        risk = classwise_risk(violations, labels, num_classes=2, alpha=None)
        # Class 0 mean: 1.5, Class 1 mean: 3.5 -> average: 2.5
        assert abs(risk.item() - 2.5) < 1e-5

    def test_topk_risk(self):
        violations = torch.tensor([1.0, 2.0, 3.0, 4.0, 0.5, 0.1])
        labels = torch.tensor([0, 0, 0, 0, 1, 1])
        # alpha=0.5: class 0 top-2 of 4 = [3, 4] mean 3.5; class 1 top-1 of 2 = [0.5] mean 0.5
        risk = classwise_risk(violations, labels, num_classes=2, alpha=0.5)
        expected = (3.5 + 0.5) / 2.0
        assert abs(risk.item() - expected) < 1e-4

    def test_empty_class(self):
        """Classes not present in batch should be skipped."""
        violations = torch.tensor([1.0, 2.0])
        labels = torch.tensor([0, 0])
        risk = classwise_risk(violations, labels, num_classes=5, alpha=None)
        assert abs(risk.item() - 1.5) < 1e-5


class TestCBRMLossForward:
    def test_full_forward(self):
        """Smoke test for the full CBRM loss forward pass."""
        torch.manual_seed(42)
        C, D, B = 10, 32, 16
        class_counts = np.array([100 - i * 10 for i in range(C)])

        cbrm = CBRMLoss(
            num_classes=C,
            class_counts=class_counts,
            lambda_cbr=1.0,
            lambda_compact=0.05,
            lambda_sep=0.01,
            num_bisection_steps=3,
        )

        proto_mem = PrototypeMemory(C, D, num_prototypes=2)

        features = torch.randn(B, D, requires_grad=True)
        logits = torch.randn(B, C)
        labels = torch.randint(0, C, (B,))
        clf_weight = torch.randn(C, D, requires_grad=True)
        scale = 30.0

        result = cbrm(features, logits, labels, clf_weight, scale, proto_mem, enable_cbr=True)

        assert "cbr" in result
        assert "compact" in result
        assert "sep" in result
        assert "total_cbrm" in result
        # Loss should be differentiable w.r.t. classifier weights
        assert result["total_cbrm"].requires_grad

    def test_warmup_no_cbr(self):
        """When enable_cbr=False, cbr loss should be 0."""
        C, D, B = 5, 16, 8
        class_counts = np.array([50, 40, 30, 20, 10])
        cbrm = CBRMLoss(C, class_counts)
        proto_mem = PrototypeMemory(C, D, 2)

        features = torch.randn(B, D)
        logits = torch.randn(B, C)
        labels = torch.randint(0, C, (B,))
        w = torch.randn(C, D)

        result = cbrm(features, logits, labels, w, 30.0, proto_mem, enable_cbr=False)
        assert result["cbr"].item() == 0.0
        assert result["compact"].item() > 0  # compactness still active
