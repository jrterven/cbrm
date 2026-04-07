"""Evaluation loop: runs inference and computes all metrics."""
import json
import os
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.engine.metrics import compute_all_metrics, auto_frequency_buckets
from src.utils.plotting import plot_confusion_matrix, plot_reliability_diagram, plot_margin_histogram
from src.utils.logging import get_logger

logger = get_logger(__name__)


@torch.no_grad()
def evaluate(
    backbone: nn.Module,
    classifier: nn.Module,
    test_loader: DataLoader,
    num_classes: int,
    class_counts: np.ndarray,
    device: torch.device,
    output_dir: Optional[str] = None,
    amp_enabled: bool = False,
) -> Dict:
    """Run full evaluation on the test set.

    Args:
        backbone: Feature extractor.
        classifier: Classification head.
        test_loader: DataLoader for test data.
        num_classes: Number of classes.
        class_counts: Training set per-class counts.
        device: Device to run on.
        output_dir: If provided, save plots and CSVs here.
        amp_enabled: Use AMP autocast.

    Returns:
        Dict with 'metrics' sub-dict and raw arrays.
    """
    backbone.eval()
    classifier.eval()

    all_preds = []
    all_labels = []
    all_probs = []
    all_logits = []

    for images, targets in tqdm(test_loader, desc="Evaluating", leave=False):
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        with torch.amp.autocast("cuda", enabled=amp_enabled):
            features = backbone(images)
            logits = classifier(features)

        probs = F.softmax(logits, dim=1)
        preds = logits.argmax(dim=1)

        all_preds.append(preds.cpu().numpy())
        all_labels.append(targets.cpu().numpy())
        all_probs.append(probs.cpu().numpy())
        all_logits.append(logits.cpu().numpy())

    all_preds = np.concatenate(all_preds)
    all_labels = np.concatenate(all_labels)
    all_probs = np.concatenate(all_probs)
    all_logits = np.concatenate(all_logits)

    result = compute_all_metrics(
        all_preds=all_preds,
        all_labels=all_labels,
        all_probs=all_probs,
        all_logits=all_logits,
        num_classes=num_classes,
        class_counts=class_counts,
    )

    metrics = result["metrics"]
    logger.info(
        f"Eval | top1={metrics['top1_acc']:.4f} | "
        f"bal={metrics['balanced_acc']:.4f} | "
        f"many={metrics['many_acc']:.4f} | "
        f"med={metrics['medium_acc']:.4f} | "
        f"few={metrics['few_acc']:.4f} | "
        f"F1={metrics['macro_f1']:.4f} | "
        f"ECE={metrics['ece']:.4f}"
    )

    # Save outputs if directory provided
    if output_dir is not None:
        save_dir = Path(output_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

        # JSON summary
        with open(save_dir / "metrics.json", "w") as f:
            json.dump(metrics, f, indent=2, default=str)

        # Per-class CSV
        pca = result["per_class_acc"]
        df = pd.DataFrame({
            "class_id": range(num_classes),
            "train_count": class_counts,
            "accuracy": pca,
        })
        df.to_csv(save_dir / "per_class_metrics.csv", index=False)

        # Confusion matrix plot
        cm = result["confusion_matrix"]
        plot_confusion_matrix(
            cm, class_names=None,
            save_path=str(save_dir / "confusion_matrix.png"),
        )

        # Reliability diagram
        plot_reliability_diagram(
            result["confidences"],
            result["correct"],
            n_bins=15,
            ece=metrics["ece"],
            save_path=str(save_dir / "reliability_diagram.png"),
        )

        # Margin histogram
        buckets = result["buckets"]
        bucket_labels = np.empty(len(all_labels), dtype=object)
        for name, indices in buckets.items():
            idx_set = set(indices)
            for i, l in enumerate(all_labels):
                if l in idx_set:
                    bucket_labels[i] = name
        # Fill any unassigned
        bucket_labels[bucket_labels == None] = "medium"
        plot_margin_histogram(
            all_logits[np.arange(len(all_labels)), all_labels] -
            np.partition(all_logits, -2, axis=1)[:, -2],
            bucket_labels,
            save_path=str(save_dir / "margin_histogram.png"),
        )

        logger.info(f"Evaluation outputs saved to: {save_dir}")

    return result
