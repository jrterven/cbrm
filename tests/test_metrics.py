"""Unit tests for evaluation metrics."""
import numpy as np
import pytest

from src.engine.metrics import (
    auto_frequency_buckets,
    balanced_accuracy,
    compute_frequency_buckets,
    confusion_matrix,
    expected_calibration_error,
    head_tail_confusion,
    macro_f1,
    per_class_accuracy,
    worst_class_accuracy,
)


class TestFrequencyBuckets:
    def test_manual_buckets(self):
        counts = np.array([500, 200, 50, 10, 5])
        buckets = compute_frequency_buckets(counts, many_threshold=100, few_threshold=20)
        assert set(buckets["many"]) == {0, 1}
        assert set(buckets["medium"]) == {2}
        assert set(buckets["few"]) == {3, 4}

    def test_auto_buckets_partition(self):
        counts = np.array([500, 400, 300, 50, 40, 30, 5, 4, 3])
        buckets = auto_frequency_buckets(counts)
        total = len(buckets["many"]) + len(buckets["medium"]) + len(buckets["few"])
        assert total == 9  # all classes accounted for


class TestPerClassAccuracy:
    def test_perfect(self):
        preds = np.array([0, 1, 2, 0, 1, 2])
        labels = np.array([0, 1, 2, 0, 1, 2])
        pca = per_class_accuracy(preds, labels, 3)
        assert np.allclose(pca, [1.0, 1.0, 1.0])

    def test_zero_class(self):
        preds = np.array([0, 0, 0])
        labels = np.array([0, 0, 0])
        pca = per_class_accuracy(preds, labels, 3)
        assert pca[0] == 1.0
        assert pca[1] == 0.0  # no samples of class 1
        assert pca[2] == 0.0

    def test_mixed(self):
        preds = np.array([0, 1, 0, 1])
        labels = np.array([0, 0, 1, 1])
        pca = per_class_accuracy(preds, labels, 2)
        assert pca[0] == 0.5
        assert pca[1] == 0.5


class TestBalancedAccuracy:
    def test_perfect(self):
        pca = np.array([1.0, 1.0, 1.0])
        assert balanced_accuracy(pca) == 1.0

    def test_mixed(self):
        pca = np.array([1.0, 0.5, 0.0])
        assert abs(balanced_accuracy(pca) - 0.5) < 1e-6


class TestMacroF1:
    def test_perfect(self):
        preds = np.array([0, 1, 2, 0, 1, 2])
        labels = np.array([0, 1, 2, 0, 1, 2])
        f1 = macro_f1(preds, labels, 3)
        assert abs(f1 - 1.0) < 1e-6

    def test_all_wrong(self):
        preds = np.array([1, 2, 0])
        labels = np.array([0, 1, 2])
        f1 = macro_f1(preds, labels, 3)
        assert f1 == 0.0


class TestWorstClassAccuracy:
    def test_basic(self):
        pca = np.array([0.9, 0.3, 0.7])
        assert worst_class_accuracy(pca) == pytest.approx(0.3)


class TestECE:
    def test_perfect_calibration(self):
        """Perfectly calibrated: confidence == accuracy."""
        confidences = np.array([0.9, 0.9, 0.9, 0.9])
        accuracies = np.array([1.0, 1.0, 1.0, 1.0])  # all correct with 90% conf
        ece = expected_calibration_error(confidences, accuracies, n_bins=10)
        # ECE should be ~0.1 (conf=0.9, acc=1.0)
        assert ece < 0.15

    def test_zero_ece(self):
        """If confidence perfectly matches accuracy, ECE ≈ 0."""
        # 50% confident, 50% correct
        confidences = np.array([0.5] * 100)
        accuracies = np.array([1] * 50 + [0] * 50, dtype=np.float32)
        ece = expected_calibration_error(confidences, accuracies, n_bins=10)
        assert ece < 0.05


class TestConfusionMatrix:
    def test_shape(self):
        preds = np.array([0, 1, 2, 1])
        labels = np.array([0, 1, 1, 2])
        cm = confusion_matrix(preds, labels, 3)
        assert cm.shape == (3, 3)

    def test_diagonal(self):
        preds = np.array([0, 1, 2])
        labels = np.array([0, 1, 2])
        cm = confusion_matrix(preds, labels, 3)
        assert np.allclose(np.diag(cm), [1, 1, 1])
        assert cm.sum() == 3


class TestHeadTailConfusion:
    def test_basic(self):
        cm = np.array([
            [8, 1, 1],  # class 0 (head)
            [2, 6, 2],  # class 1 (medium)
            [3, 2, 5],  # class 2 (tail)
        ])
        buckets = {"many": np.array([0]), "medium": np.array([1]), "few": np.array([2])}
        result = head_tail_confusion(cm, buckets)
        # head_to_tail: true=0, pred=2 -> 1, total for head = 10
        assert abs(result["head_to_tail"] - 0.1) < 1e-6
        # tail_to_head: true=2, pred=0 -> 3, total for tail = 10
        assert abs(result["tail_to_head"] - 0.3) < 1e-6
