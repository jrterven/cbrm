"""Counterfactual Boundary Risk Minimization (CBRM) loss module.

Implements the full CBRM pipeline:
1. Positive/negative prototype selection
2. Boundary probe bisection search
3. Tangent-space thickening
4. Margin violation computation
5. Class-wise risk aggregation (mean or top-k/CVaR)
6. Integration with anchor loss and regularizers
"""
import math
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.losses.regularizers import CompactnessLoss, PrototypeSeparationLoss


# ============================================================
# Helper functions
# ============================================================

def find_hardest_negative_class(
    logits: torch.Tensor,
    labels: torch.Tensor,
) -> torch.Tensor:
    """Find the hardest negative class for each sample based on logits.

    Args:
        logits: (B, C) logit scores.
        labels: (B,) true class labels.

    Returns:
        neg_classes: (B,) index of the hardest negative class per sample.
    """
    B, C = logits.shape
    device = logits.device

    # Mask out the true class by setting its logit to -inf
    masked_logits = logits.clone()
    masked_logits[torch.arange(B, device=device), labels] = float("-inf")

    neg_classes = masked_logits.argmax(dim=1)  # (B,)
    return neg_classes


def find_random_negative_class(
    labels: torch.Tensor,
    num_classes: int,
) -> torch.Tensor:
    """Find a random negative class for each sample.

    Args:
        labels: (B,) true class labels.
        num_classes: Total number of classes.

    Returns:
        neg_classes: (B,) random negative class indices.
    """
    B = labels.size(0)
    device = labels.device
    neg_classes = torch.randint(0, num_classes - 1, (B,), device=device)
    # Shift to avoid picking the true class
    neg_classes = neg_classes + (neg_classes >= labels).long()
    return neg_classes


def bisect_boundary(
    features: torch.Tensor,
    pos_protos: torch.Tensor,
    neg_protos: torch.Tensor,
    classifier_weight: torch.Tensor,
    classifier_scale: float,
    labels: torch.Tensor,
    neg_classes: torch.Tensor,
    num_steps: int = 5,
    t_max: float = 0.8,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Find approximate decision boundary points via bisection.

    For each sample z_i, we search along:
        p(t) = normalize(z_i + t * d_i)
    where d_i = normalize(neg_proto - pos_proto) is the direction.

    We find t* such that logit_true(p(t*)) ≈ logit_neg(p(t*)) using bisection.

    Args:
        features: (B, D) L2-normalized features.
        pos_protos: (B, D) nearest positive prototypes.
        neg_protos: (B, D) nearest negative prototypes.
        classifier_weight: (C, D) L2-normalized classifier weights.
        classifier_scale: Scale factor s.
        labels: (B,) true class labels.
        neg_classes: (B,) hardest negative class indices.
        num_steps: Number of bisection iterations.
        t_max: Maximum t value for the search.

    Returns:
        boundary_probes: (B, D) L2-normalized boundary probe features.
        t_stars: (B,) the t* values found.
    """
    B, D = features.shape
    device = features.device

    # Direction: neg_proto - pos_proto
    direction = neg_protos - pos_protos  # (B, D)
    direction = F.normalize(direction, p=2, dim=1)

    # Classifier weights for true and negative classes
    w_true = classifier_weight[labels]    # (B, D)
    w_neg = classifier_weight[neg_classes]  # (B, D)

    # Bisection: t_lo = 0, t_hi = t_max
    t_lo = torch.zeros(B, device=device)
    t_hi = torch.full((B,), t_max, device=device)

    for _ in range(num_steps):
        t_mid = (t_lo + t_hi) / 2.0  # (B,)

        # Compute probe: p(t) = normalize(z + t * d)
        probe = features + t_mid.unsqueeze(1) * direction  # (B, D)
        probe = F.normalize(probe, p=2, dim=1)

        # Logit difference: logit_true - logit_neg
        logit_true = classifier_scale * (probe * w_true).sum(dim=1)
        logit_neg = classifier_scale * (probe * w_neg).sum(dim=1)
        diff = logit_true - logit_neg  # (B,)

        # If diff > 0 (true class still dominant), move t_lo up
        # If diff < 0 (neg class dominant), move t_hi down
        move_up = diff > 0
        t_lo = torch.where(move_up, t_mid, t_lo)
        t_hi = torch.where(move_up, t_hi, t_mid)

    t_stars = (t_lo + t_hi) / 2.0
    boundary_probes = features + t_stars.unsqueeze(1) * direction
    boundary_probes = F.normalize(boundary_probes, p=2, dim=1)

    return boundary_probes, t_stars


def thicken_tangent(
    boundary_probes: torch.Tensor,
    direction: torch.Tensor,
    sigma: torch.Tensor,
) -> torch.Tensor:
    """Generate tangent-thickened boundary probes.

    Adds random perturbation orthogonal to the probe direction d_i.

    b_i = normalize(p_i(t*) + sigma_i * xi_perp)

    where xi_perp is the projection of random Gaussian noise onto the
    tangent subspace orthogonal to d_i.

    Args:
        boundary_probes: (B, D) boundary probe features.
        direction: (B, D) normalized direction vectors (neg_proto - pos_proto).
        sigma: (B,) or scalar perturbation magnitude per sample.

    Returns:
        thickened: (B, D) L2-normalized thickened probes.
    """
    B, D = boundary_probes.shape
    device = boundary_probes.device

    # Random noise
    noise = torch.randn(B, D, device=device)

    # Project out the direction component: xi_perp = noise - (noise . d) * d
    proj = (noise * direction).sum(dim=1, keepdim=True)
    xi_perp = noise - proj * direction

    # Normalize perturbation direction, then scale by sigma
    xi_perp = F.normalize(xi_perp, p=2, dim=1)

    if sigma.dim() == 0:
        sigma = sigma.expand(B)

    thickened = boundary_probes + sigma.unsqueeze(1) * xi_perp
    thickened = F.normalize(thickened, p=2, dim=1)

    return thickened


def compute_margin_violations(
    probes: torch.Tensor,
    labels: torch.Tensor,
    neg_classes: torch.Tensor,
    classifier_weight: torch.Tensor,
    classifier_scale: float,
    gamma: torch.Tensor,
) -> torch.Tensor:
    """Compute boundary margin violations using softplus.

    violation_i = softplus(gamma_i - margin_i)
    where margin_i = logit_true(b_i) - logit_neg(b_i)

    Args:
        probes: (B, D) L2-normalized probe features.
        labels: (B,) true class labels.
        neg_classes: (B,) hardest negative class indices.
        classifier_weight: (C, D) normalized classifier weights.
        classifier_scale: Scale factor s.
        gamma: (B,) or scalar per-sample required margin.

    Returns:
        violations: (B,) softplus violations.
    """
    w_true = classifier_weight[labels]
    w_neg = classifier_weight[neg_classes]

    # Cosine-similarity margin (probes and w are L2-normalized). We
    # intentionally do NOT multiply by `classifier_scale` here: `gamma` is
    # configured in the [-1, 1] cosine-similarity range (e.g., `gamma0 ~ 0.2`
    # is a 0.2-cosine margin). Mixing in `classifier_scale` (~30 for a
    # norm_linear head) would make `gamma` effectively zero and produce
    # softplus gradients ~`scale`× larger than the anchor loss, which
    # catastrophically dominates optimization (see issue reproduced on
    # CIFAR-100-LT / ImageNet-LT / Places-LT, April 2026).
    del classifier_scale  # kept in signature for backward-compat
    cos_true = (probes * w_true).sum(dim=1)
    cos_neg = (probes * w_neg).sum(dim=1)

    margin = cos_true - cos_neg  # (B,) cosine-similarity margin
    violations = F.softplus(gamma - margin)  # (B,)

    return violations


def classwise_risk(
    violations: torch.Tensor,
    labels: torch.Tensor,
    num_classes: int,
    alpha: Optional[float] = None,
) -> torch.Tensor:
    """Compute class-balanced risk: either mean or top-k (CVaR) per class.

    Args:
        violations: (B,) per-sample violations.
        labels: (B,) class labels.
        num_classes: Total number of classes.
        alpha: If None, use mean per class. If float in (0, 1],
            use top-k with k = ceil(alpha * n_c) (CVaR-like).

    Returns:
        Scalar class-balanced risk.
    """
    device = violations.device
    class_losses = []

    present_classes = labels.unique()
    for c in present_classes:
        mask = labels == c
        v_c = violations[mask]
        n_c = v_c.size(0)

        if alpha is not None and alpha < 1.0:
            k = max(1, math.ceil(alpha * n_c))
            topk_vals, _ = v_c.topk(k)
            class_losses.append(topk_vals.mean())
        else:
            class_losses.append(v_c.mean())

    if len(class_losses) == 0:
        return torch.tensor(0.0, device=device, requires_grad=True)

    return torch.stack(class_losses).mean()


# ============================================================
# Main CBRM Loss Module
# ============================================================

class CBRMLoss(nn.Module):
    """Counterfactual Boundary Risk Minimization loss.

    Combines:
    - Anchor loss (CE or Balanced Softmax)
    - Boundary probe risk (L_cbr)
    - Compactness regularizer (L_compact)
    - Prototype separation regularizer (L_sep)

    Total: L = L_anchor + lambda_cbr * L_cbr + lambda_compact * L_compact + lambda_sep * L_sep

    Args:
        num_classes: Number of classes.
        class_counts: (num_classes,) per-class sample counts.
        lambda_cbr: Weight for CBR loss.
        lambda_compact: Weight for compactness loss.
        lambda_sep: Weight for separation loss.
        gamma0: Base margin.
        rho: Frequency-adaptive margin scaling.
        sigma0: Base tangent thickening sigma.
        adaptive_sigma: Use class-radius-adaptive sigma.
        alpha: Top-k fraction for CVaR (None = mean).
        num_bisection_steps: Number of bisection iterations.
        t_max: Maximum t for boundary search.
        use_tangent_thickening: Enable tangent thickening.
        negative_strategy: 'hardest' or 'random'.
        margin_type: 'fixed' or 'frequency_adaptive'.
    """

    def __init__(
        self,
        num_classes: int,
        class_counts: np.ndarray,
        lambda_cbr: float = 1.0,
        lambda_compact: float = 0.05,
        lambda_sep: float = 0.01,
        gamma0: float = 0.2,
        rho: float = 0.05,
        sigma0: float = 0.02,
        adaptive_sigma: bool = False,
        alpha: Optional[float] = 0.25,
        num_bisection_steps: int = 5,
        t_max: float = 0.8,
        use_tangent_thickening: bool = True,
        negative_strategy: str = "hardest",
        margin_type: str = "frequency_adaptive",
        sep_margin: float = 0.0,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.lambda_cbr = lambda_cbr
        self.lambda_compact = lambda_compact
        self.lambda_sep = lambda_sep
        self.gamma0 = gamma0
        self.rho = rho
        self.sigma0 = sigma0
        self.adaptive_sigma = adaptive_sigma
        self.alpha = alpha
        self.num_bisection_steps = num_bisection_steps
        self.t_max = t_max
        self.use_tangent_thickening = use_tangent_thickening
        self.negative_strategy = negative_strategy
        self.margin_type = margin_type

        # Precompute frequency-adaptive margins
        counts = np.array(class_counts, dtype=np.float64)
        max_count = counts.max()
        if margin_type == "frequency_adaptive":
            gamma_per_class = gamma0 + rho * np.log(max_count / np.maximum(counts, 1))
        else:
            gamma_per_class = np.full(num_classes, gamma0)
        self.register_buffer("gamma_per_class", torch.FloatTensor(gamma_per_class))

        # Regularizers
        self.compactness_loss = CompactnessLoss()
        self.separation_loss = PrototypeSeparationLoss(margin=sep_margin)

    def forward(
        self,
        features: torch.Tensor,
        logits: torch.Tensor,
        labels: torch.Tensor,
        classifier_weight: torch.Tensor,
        classifier_scale: float,
        prototype_memory,
        enable_cbr: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """Compute full CBRM loss.

        Args:
            features: (B, D) raw backbone features (will be L2-normalized).
            logits: (B, C) classifier logits.
            labels: (B,) true class labels.
            classifier_weight: (C, D) raw classifier weight matrix.
            classifier_scale: Classifier scale s.
            prototype_memory: PrototypeMemory module.
            enable_cbr: Whether to compute CBR loss (False during warmup).

        Returns:
            Dict with keys: 'cbr', 'compact', 'sep', 'total_cbrm'
            (anchor loss is computed separately by the trainer).
        """
        device = features.device
        B = features.size(0)

        # Normalize features and classifier weights
        z = F.normalize(features, p=2, dim=1)  # (B, D)
        w_norm = F.normalize(classifier_weight, p=2, dim=1)  # (C, D)

        # --- Prototype assignment ---
        proto_indices, nearest_pos_protos = prototype_memory.assign_nearest(z, labels)

        # --- Compactness loss ---
        l_compact = self.compactness_loss(z, nearest_pos_protos)

        # --- Separation loss ---
        l_sep = self.separation_loss(prototype_memory.prototypes)

        if not enable_cbr:
            total = self.lambda_compact * l_compact + self.lambda_sep * l_sep
            return {
                "cbr": torch.tensor(0.0, device=device),
                "compact": l_compact,
                "sep": l_sep,
                "total_cbrm": total,
            }

        # --- Hard negative selection ---
        if self.negative_strategy == "hardest":
            neg_classes = find_hardest_negative_class(logits, labels)
        elif self.negative_strategy == "random":
            neg_classes = find_random_negative_class(labels, self.num_classes)
        else:
            raise ValueError(f"Unknown negative strategy: {self.negative_strategy}")

        # Nearest prototype of the negative class
        _, nearest_neg_protos = prototype_memory.nearest_prototype_of_class(z, neg_classes)

        # --- Direction ---
        direction = nearest_neg_protos - nearest_pos_protos
        direction = F.normalize(direction, p=2, dim=1)

        # --- Boundary bisection ---
        boundary_probes, t_stars = bisect_boundary(
            features=z,
            pos_protos=nearest_pos_protos,
            neg_protos=nearest_neg_protos,
            classifier_weight=w_norm,
            classifier_scale=classifier_scale,
            labels=labels,
            neg_classes=neg_classes,
            num_steps=self.num_bisection_steps,
            t_max=self.t_max,
        )

        # --- Tangent thickening ---
        if self.use_tangent_thickening:
            if self.adaptive_sigma:
                # Per-sample sigma based on class radius
                sigma = torch.stack([
                    prototype_memory.get_class_radius(c.item()) * self.sigma0 / 0.1
                    for c in labels
                ]).to(device)
            else:
                sigma = torch.tensor(self.sigma0, device=device)

            probes = thicken_tangent(boundary_probes, direction, sigma)
        else:
            probes = boundary_probes

        # --- Margin violations ---
        gamma = self.gamma_per_class[labels]  # (B,)
        violations = compute_margin_violations(
            probes=probes,
            labels=labels,
            neg_classes=neg_classes,
            classifier_weight=w_norm,
            classifier_scale=classifier_scale,
            gamma=gamma,
        )

        # --- Classwise risk ---
        l_cbr = classwise_risk(
            violations=violations,
            labels=labels,
            num_classes=self.num_classes,
            alpha=self.alpha,
        )

        # --- Total CBRM component loss ---
        total = (
            self.lambda_cbr * l_cbr
            + self.lambda_compact * l_compact
            + self.lambda_sep * l_sep
        )

        # --- Update prototypes (EMA, no gradient) ---
        prototype_memory.update_ema(z.detach(), labels, proto_indices)

        return {
            "cbr": l_cbr,
            "compact": l_compact,
            "sep": l_sep,
            "total_cbrm": total,
        }
