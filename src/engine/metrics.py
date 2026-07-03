"""Evaluation metrics: accuracy splits, ECE, confusion, margin stats."""
import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch


# ============================================================
# Frequency bucket helpers
# ============================================================

def compute_frequency_buckets(
    class_counts: np.ndarray,
    many_threshold: int = 100,
    few_threshold: int = 20,
) -> Dict[str, np.ndarray]:
    """Partition classes into many / medium / few buckets.

    Args:
        class_counts: (C,) per-class training sample counts.
        many_threshold: Classes with >= many_threshold are 'many'.
        few_threshold: Classes with <= few_threshold are 'few'.

    Returns:
        Dict with keys 'many', 'medium', 'few', each mapping to an
        array of class indices.
    """
    many = np.where(class_counts >= many_threshold)[0]
    few = np.where(class_counts <= few_threshold)[0]
    medium = np.where((class_counts > few_threshold) & (class_counts < many_threshold))[0]
    return {"many": many, "medium": medium, "few": few}


def auto_frequency_buckets(class_counts: np.ndarray) -> Dict[str, np.ndarray]:
    """Automatically set bucket thresholds based on class count distribution.

    Uses terciles of sorted class counts as boundaries.
    """
    sorted_counts = np.sort(class_counts)
    n = len(sorted_counts)
    few_thresh = sorted_counts[n // 3]
    many_thresh = sorted_counts[2 * n // 3]
    return compute_frequency_buckets(class_counts, many_threshold=many_thresh, few_threshold=few_thresh)


# ============================================================
# Core metrics
# ============================================================

def per_class_accuracy(
    all_preds: np.ndarray,
    all_labels: np.ndarray,
    num_classes: int,
) -> np.ndarray:
    """Compute per-class accuracy.

    Returns:
        (num_classes,) array of per-class accuracy (0-1). Classes with
        0 test samples get accuracy 0.
    """
    accs = np.zeros(num_classes)
    for c in range(num_classes):
        mask = all_labels == c
        if mask.sum() > 0:
            accs[c] = (all_preds[mask] == c).mean()
    return accs


def group_accuracy(
    per_class_acc: np.ndarray,
    buckets: Dict[str, np.ndarray],
) -> Dict[str, float]:
    """Compute many/medium/few-shot accuracy from per-class accuracy.

    Returns:
        Dict with 'many_acc', 'medium_acc', 'few_acc'.
    """
    result = {}
    for name, indices in buckets.items():
        if len(indices) > 0:
            result[f"{name}_acc"] = float(per_class_acc[indices].mean())
        else:
            result[f"{name}_acc"] = 0.0
    return result


def balanced_accuracy(per_class_acc: np.ndarray) -> float:
    """Balanced accuracy = mean of per-class accuracies."""
    return float(per_class_acc.mean())


def macro_f1(
    all_preds: np.ndarray,
    all_labels: np.ndarray,
    num_classes: int,
) -> float:
    """Compute macro-averaged F1 score."""
    f1s = []
    for c in range(num_classes):
        tp = ((all_preds == c) & (all_labels == c)).sum()
        fp = ((all_preds == c) & (all_labels != c)).sum()
        fn = ((all_preds != c) & (all_labels == c)).sum()
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        if precision + recall > 0:
            f1s.append(2 * precision * recall / (precision + recall))
        else:
            f1s.append(0.0)
    return float(np.mean(f1s))


def worst_class_accuracy(per_class_acc: np.ndarray) -> float:
    """Return the worst per-class accuracy."""
    return float(per_class_acc.min())


def expected_calibration_error(
    confidences: np.ndarray,
    accuracies: np.ndarray,
    n_bins: int = 15,
) -> float:
    """Compute Expected Calibration Error (ECE).

    Args:
        confidences: (N,) max predicted probability per sample.
        accuracies: (N,) binary correct/incorrect per sample.
        n_bins: Number of confidence bins.

    Returns:
        ECE scalar.
    """
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    total = len(confidences)

    for i in range(n_bins):
        mask = (confidences > bin_boundaries[i]) & (confidences <= bin_boundaries[i + 1])
        n_in_bin = mask.sum()
        if n_in_bin > 0:
            avg_conf = confidences[mask].mean()
            avg_acc = accuracies[mask].mean()
            ece += (n_in_bin / total) * abs(avg_acc - avg_conf)

    return float(ece)


def confusion_matrix(
    all_preds: np.ndarray,
    all_labels: np.ndarray,
    num_classes: int,
) -> np.ndarray:
    """Compute confusion matrix.

    Returns:
        (num_classes, num_classes) array where cm[i, j] = count of
        true-class-i predicted as class-j.
    """
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for i in range(len(all_preds)):
        cm[all_labels[i], all_preds[i]] += 1
    return cm


def head_tail_confusion(
    cm: np.ndarray,
    buckets: Dict[str, np.ndarray],
) -> Dict[str, float]:
    """Summarize head-to-tail and tail-to-head confusion.

    Returns:
        Dict with 'head_to_tail' and 'tail_to_head' misclassification rates.
    """
    many_idx = set(buckets.get("many", []))
    few_idx = set(buckets.get("few", []))
    n = cm.shape[0]

    head_to_tail = 0
    head_total = 0
    tail_to_head = 0
    tail_total = 0

    for true_c in range(n):
        for pred_c in range(n):
            if true_c == pred_c:
                continue
            count = cm[true_c, pred_c]
            if true_c in many_idx and pred_c in few_idx:
                head_to_tail += count
            if true_c in few_idx and pred_c in many_idx:
                tail_to_head += count
        if true_c in many_idx:
            head_total += cm[true_c].sum()
        if true_c in few_idx:
            tail_total += cm[true_c].sum()

    return {
        "head_to_tail": head_to_tail / max(head_total, 1),
        "tail_to_head": tail_to_head / max(tail_total, 1),
    }


def margin_statistics(
    logits: np.ndarray,
    labels: np.ndarray,
    class_counts: np.ndarray,
) -> Dict[str, float]:
    """Compute margin statistics grouped by frequency bucket.

    Margin = logit_true - max(logit_other).

    Returns:
        Dict with per-bucket mean margin.
    """
    B, C = logits.shape
    # Promote to fp32 to avoid fp16 overflow when masking
    if logits.dtype != np.float32 and logits.dtype != np.float64:
        logits = logits.astype(np.float32)
    # True class logit
    true_logits = logits[np.arange(B), labels]
    # Best non-true logit
    masked = logits.copy()
    masked[np.arange(B), labels] = np.finfo(masked.dtype).min
    max_other = masked.max(axis=1)
    margins = true_logits - max_other

    buckets = auto_frequency_buckets(class_counts)
    result = {}
    for name, indices in buckets.items():
        idx_set = set(indices)
        mask = np.array([l in idx_set for l in labels])
        if mask.sum() > 0:
            result[f"margin_{name}_mean"] = float(margins[mask].mean())
            result[f"margin_{name}_std"] = float(margins[mask].std())
    result["margin_overall_mean"] = float(margins.mean())
    return result


# ============================================================
# Aggregate evaluator
# ============================================================

def compute_all_metrics(
    all_preds: np.ndarray,
    all_labels: np.ndarray,
    all_probs: np.ndarray,
    all_logits: np.ndarray,
    num_classes: int,
    class_counts: np.ndarray,
    buckets: Optional[Dict[str, np.ndarray]] = None,
) -> Dict[str, object]:
    """Compute all evaluation metrics.

    Args:
        all_preds: (N,) predicted class indices.
        all_labels: (N,) true class indices.
        all_probs: (N, C) softmax probabilities.
        all_logits: (N, C) raw logits.
        num_classes: Number of classes.
        class_counts: (C,) training class counts.
        buckets: Optional pre-computed frequency buckets.

    Returns:
        Dict of all metrics.
    """
    if buckets is None:
        buckets = auto_frequency_buckets(class_counts)

    pca = per_class_accuracy(all_preds, all_labels, num_classes)
    cm = confusion_matrix(all_preds, all_labels, num_classes)

    # Confidences and correctness for ECE
    confidences = all_probs.max(axis=1)
    correct = (all_preds == all_labels).astype(np.float32)

    metrics = {
        "top1_acc": float((all_preds == all_labels).mean()),
        "balanced_acc": balanced_accuracy(pca),
        "macro_f1": macro_f1(all_preds, all_labels, num_classes),
        "worst_class_acc": worst_class_accuracy(pca),
        "ece": expected_calibration_error(confidences, correct),
    }

    # Group accuracies
    metrics.update(group_accuracy(pca, buckets))

    # Head/tail confusion
    metrics.update(head_tail_confusion(cm, buckets))

    # Margin stats
    metrics.update(margin_statistics(all_logits, all_labels, class_counts))

    return {
        "metrics": metrics,
        "per_class_acc": pca,
        "confusion_matrix": cm,
        "confidences": confidences,
        "correct": correct,
        "buckets": buckets,
    }
