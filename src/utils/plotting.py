"""Plotting utilities: confusion matrix, reliability diagram, margin histogram."""
from pathlib import Path
from typing import List, Optional

import numpy as np


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: Optional[List[str]],
    save_path: str,
    title: str = "Confusion Matrix",
    normalize: bool = True,
) -> None:
    """Save confusion matrix as an image.

    Args:
        cm: (num_classes, num_classes) confusion matrix.
        class_names: Optional list of class names.
        save_path: Path to save the figure.
        title: Plot title.
        normalize: If True, normalize rows to sum to 1.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    if normalize:
        row_sums = cm.sum(axis=1, keepdims=True)
        row_sums = np.where(row_sums == 0, 1, row_sums)
        cm = cm.astype(float) / row_sums

    fig, ax = plt.subplots(figsize=(max(8, cm.shape[0] * 0.3), max(8, cm.shape[0] * 0.3)))
    sns.heatmap(
        cm,
        annot=cm.shape[0] <= 20,
        fmt=".2f" if normalize else "d",
        cmap="Blues",
        xticklabels=class_names if class_names and cm.shape[0] <= 30 else False,
        yticklabels=class_names if class_names and cm.shape[0] <= 30 else False,
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight", dpi=150)
    plt.close(fig)


def plot_reliability_diagram(
    confidences: np.ndarray,
    accuracies: np.ndarray,
    n_bins: int,
    ece: float,
    save_path: str,
) -> None:
    """Plot reliability diagram (calibration curve).

    Args:
        confidences: Predicted max probabilities per sample.
        accuracies: Binary correct/incorrect per sample.
        n_bins: Number of bins.
        ece: Pre-computed ECE value.
        save_path: Path to save figure.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    bin_accs = []
    bin_confs = []
    bin_counts = []

    for i in range(n_bins):
        mask = (confidences > bin_boundaries[i]) & (confidences <= bin_boundaries[i + 1])
        if mask.sum() > 0:
            bin_accs.append(accuracies[mask].mean())
            bin_confs.append(confidences[mask].mean())
            bin_counts.append(mask.sum())
        else:
            bin_accs.append(0)
            bin_confs.append((bin_boundaries[i] + bin_boundaries[i + 1]) / 2)
            bin_counts.append(0)

    bin_accs = np.array(bin_accs)
    bin_confs = np.array(bin_confs)
    bin_mids = (bin_boundaries[:-1] + bin_boundaries[1:]) / 2

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.bar(bin_mids, bin_accs, width=1.0 / n_bins, alpha=0.6, edgecolor="black", label="Accuracy")
    ax.plot([0, 1], [0, 1], "r--", label="Perfect calibration")
    ax.set_xlabel("Confidence")
    ax.set_ylabel("Accuracy")
    ax.set_title(f"Reliability Diagram (ECE={ece:.4f})")
    ax.legend()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight", dpi=150)
    plt.close(fig)


def plot_margin_histogram(
    margins: np.ndarray,
    bucket_labels: np.ndarray,
    save_path: str,
    title: str = "Margin Distribution by Frequency Bucket",
) -> None:
    """Plot margin histogram grouped by frequency bucket.

    Args:
        margins: Per-sample margin values.
        bucket_labels: Per-sample frequency bucket label (e.g., 'many', 'medium', 'few').
        save_path: Path to save figure.
        title: Plot title.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 5))
    for label in sorted(set(bucket_labels)):
        mask = bucket_labels == label
        if mask.sum() > 0:
            ax.hist(margins[mask], bins=50, alpha=0.5, label=label, density=True)
    ax.set_xlabel("Margin (logit_true - logit_max_neg)")
    ax.set_ylabel("Density")
    ax.set_title(title)
    ax.legend()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight", dpi=150)
    plt.close(fig)
