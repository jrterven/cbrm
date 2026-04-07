"""Checkpoint save/load utilities."""
import os
from pathlib import Path
from typing import Any, Dict, Optional

import torch
import torch.nn as nn

from src.utils.config import get_git_hash
from src.utils.logging import get_logger

logger = get_logger(__name__)


def save_checkpoint(
    filepath: str,
    backbone: nn.Module,
    classifier: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[Any],
    epoch: int,
    best_metric: float,
    config: Dict[str, Any],
    class_counts: Any = None,
    prototype_memory: Optional[nn.Module] = None,
    scaler: Optional[torch.amp.GradScaler] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> None:
    """Save a training checkpoint.

    Args:
        filepath: Path to save the checkpoint.
        backbone: Backbone model (unwrap DDP if needed).
        classifier: Classifier module.
        optimizer: Optimizer state.
        scheduler: LR scheduler state (or None).
        epoch: Current epoch number.
        best_metric: Best validation metric so far.
        config: Resolved config dict.
        class_counts: Per-class sample counts.
        prototype_memory: Optional prototype memory module.
        scaler: Optional AMP GradScaler.
        extra: Optional extra data to save.
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)

    # Unwrap DDP if needed
    backbone_state = backbone.module.state_dict() if hasattr(backbone, "module") else backbone.state_dict()
    classifier_state = classifier.module.state_dict() if hasattr(classifier, "module") else classifier.state_dict()

    state = {
        "epoch": epoch,
        "best_metric": best_metric,
        "backbone": backbone_state,
        "classifier": classifier_state,
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "config": config,
        "class_counts": class_counts,
        "git_hash": get_git_hash(),
    }

    if prototype_memory is not None:
        state["prototype_memory"] = prototype_memory.state_dict_custom()

    if scaler is not None:
        state["scaler"] = scaler.state_dict()

    if extra is not None:
        state.update(extra)

    torch.save(state, filepath)
    logger.info(f"Checkpoint saved: {filepath}")


def load_checkpoint(
    filepath: str,
    backbone: nn.Module,
    classifier: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    prototype_memory: Optional[nn.Module] = None,
    scaler: Optional[torch.amp.GradScaler] = None,
    strict: bool = True,
    map_location: str = "cpu",
) -> Dict[str, Any]:
    """Load a training checkpoint.

    Args:
        filepath: Path to the checkpoint file.
        backbone: Backbone model to load weights into.
        classifier: Classifier module.
        optimizer: Optional optimizer to restore state.
        scheduler: Optional scheduler to restore state.
        prototype_memory: Optional prototype memory to restore.
        scaler: Optional AMP scaler to restore.
        strict: Whether to strictly enforce state_dict key matching.
        map_location: Device mapping for torch.load.

    Returns:
        Dict with checkpoint metadata (epoch, best_metric, config, etc.).
    """
    if not os.path.isfile(filepath):
        raise FileNotFoundError(f"Checkpoint not found: {filepath}")

    state = torch.load(filepath, map_location=map_location, weights_only=False)

    # Load model weights (handle DDP wrapping)
    if hasattr(backbone, "module"):
        backbone.module.load_state_dict(state["backbone"], strict=strict)
    else:
        backbone.load_state_dict(state["backbone"], strict=strict)

    if hasattr(classifier, "module"):
        classifier.module.load_state_dict(state["classifier"], strict=strict)
    else:
        classifier.load_state_dict(state["classifier"], strict=strict)

    if optimizer is not None and "optimizer" in state:
        optimizer.load_state_dict(state["optimizer"])

    if scheduler is not None and state.get("scheduler") is not None:
        scheduler.load_state_dict(state["scheduler"])

    if prototype_memory is not None and "prototype_memory" in state:
        prototype_memory.load_state_custom(state["prototype_memory"])

    if scaler is not None and "scaler" in state:
        scaler.load_state_dict(state["scaler"])

    logger.info(f"Loaded checkpoint: {filepath} (epoch {state.get('epoch', '?')})")

    return {
        "epoch": state.get("epoch", 0),
        "best_metric": state.get("best_metric", 0.0),
        "config": state.get("config", {}),
        "class_counts": state.get("class_counts"),
    }
