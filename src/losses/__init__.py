"""Loss module factory."""
from typing import Optional

import numpy as np
import torch
from omegaconf import DictConfig

from src.losses.ce import CrossEntropyLoss
from src.losses.focal import FocalLoss
from src.losses.ldam import LDAMLoss
from src.losses.balanced_softmax import BalancedSoftmaxLoss
from src.losses.supcon import SupConLoss
from src.losses.cbrm import CBRMLoss


def build_anchor_loss(cfg: DictConfig, class_counts: np.ndarray) -> torch.nn.Module:
    """Build the anchor (classification) loss from config.

    Args:
        cfg: Loss config section (cfg.loss).
        class_counts: Per-class sample counts.

    Returns:
        Loss module.
    """
    name = cfg.name

    if name == "ce":
        weight = None
        if cfg.get("weighted", False):
            w = 1.0 / np.maximum(class_counts, 1).astype(np.float32)
            w = w / w.sum() * len(class_counts)
            weight = torch.FloatTensor(w)
        return CrossEntropyLoss(weight=weight, label_smoothing=cfg.get("label_smoothing", 0.0))

    elif name == "focal":
        alpha = None
        if cfg.get("use_alpha", False):
            a = 1.0 / np.maximum(class_counts, 1).astype(np.float32)
            a = a / a.sum() * len(class_counts)
            alpha = torch.FloatTensor(a)
        return FocalLoss(gamma=cfg.get("gamma", 2.0), alpha=alpha)

    elif name == "ldam":
        return LDAMLoss(
            class_counts=class_counts,
            max_margin=cfg.get("max_margin", 0.5),
            drw_start_epoch=cfg.get("drw_start_epoch", 160),
            beta=cfg.get("beta", 0.9999),
        )

    elif name == "balanced_softmax":
        return BalancedSoftmaxLoss(class_counts=class_counts)

    else:
        raise ValueError(f"Unknown loss: {name}")


def build_cbrm_loss(cfg: DictConfig, class_counts: np.ndarray) -> CBRMLoss:
    """Build the CBRM loss from config.

    Args:
        cfg: CBRM-specific config section (cfg.cbrm).
        class_counts: Per-class sample counts.
    """
    return CBRMLoss(
        num_classes=len(class_counts),
        class_counts=class_counts,
        lambda_cbr=cfg.get("lambda_cbr", 1.0),
        lambda_compact=cfg.get("lambda_compact", 0.05),
        lambda_sep=cfg.get("lambda_sep", 0.01),
        gamma0=cfg.get("gamma0", 0.2),
        rho=cfg.get("rho", 0.05),
        sigma0=cfg.get("sigma0", 0.02),
        adaptive_sigma=cfg.get("adaptive_sigma", False),
        alpha=cfg.get("alpha", 0.25),
        num_bisection_steps=cfg.get("num_bisection_steps", 5),
        t_max=cfg.get("t_max", 0.8),
        use_tangent_thickening=cfg.get("use_tangent_thickening", True),
        negative_strategy=cfg.get("negative_strategy", "hardest"),
        margin_type=cfg.get("margin_type", "frequency_adaptive"),
        sep_margin=cfg.get("sep_margin", 0.0),
    )
