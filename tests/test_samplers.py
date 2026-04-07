"""Unit tests for data samplers."""
import numpy as np
import pytest
import torch
from collections import Counter

from src.data.samplers import (
    InstanceBalancedSampler,
    ClassBalancedSampler,
    EpisodicPKSampler,
    WeightedSampler,
)


class FakeDataset:
    """Minimal dataset mock with targets_lt."""

    def __init__(self, targets):
        self.targets_lt = np.array(targets)
        self.targets = self.targets_lt

    def __len__(self):
        return len(self.targets_lt)


class TestInstanceBalancedSampler:
    def test_length(self):
        ds = FakeDataset([0] * 100 + [1] * 50)
        sampler = InstanceBalancedSampler(ds)
        assert len(sampler) == 150

    def test_covers_all_indices(self):
        ds = FakeDataset(list(range(10)))
        sampler = InstanceBalancedSampler(ds, seed=42)
        indices = list(sampler)
        assert sorted(indices) == list(range(10))


class TestClassBalancedSampler:
    def test_length(self):
        ds = FakeDataset([0] * 100 + [1] * 10)
        sampler = ClassBalancedSampler(ds, num_samples=200)
        assert len(sampler) == 200

    def test_balance(self):
        """Both classes should appear roughly equally often."""
        ds = FakeDataset([0] * 500 + [1] * 5)
        sampler = ClassBalancedSampler(ds, num_samples=1000, seed=0)
        indices = list(sampler)
        labels = [ds.targets_lt[i] for i in indices]
        counts = Counter(labels)
        # Each class should be ~50% of samples
        assert 350 < counts[0] < 650
        assert 350 < counts[1] < 650


class TestEpisodicPKSampler:
    def test_batch_size(self):
        ds = FakeDataset([i % 10 for i in range(500)])
        sampler = EpisodicPKSampler(ds, p_classes=5, k_samples=4, num_batches=10)
        assert len(sampler) == 5 * 4 * 10

    def test_pk_structure(self):
        """Each batch of P*K samples should contain exactly P classes with K each."""
        targets = []
        for c in range(10):
            targets.extend([c] * 50)
        ds = FakeDataset(targets)

        P, K = 5, 4
        sampler = EpisodicPKSampler(ds, p_classes=P, k_samples=K, num_batches=3, seed=0)
        indices = list(sampler)

        for batch_start in range(0, len(indices), P * K):
            batch = indices[batch_start:batch_start + P * K]
            labels = [ds.targets_lt[i] for i in batch]
            counts = Counter(labels)
            assert len(counts) == P
            assert all(c == K for c in counts.values())

    def test_small_class_replacement(self):
        """Classes with fewer samples than K should still work (replacement)."""
        targets = [0] * 100 + [1] * 2 + [2] * 100  # class 1 has only 2 samples
        ds = FakeDataset(targets)
        sampler = EpisodicPKSampler(ds, p_classes=3, k_samples=8, num_batches=5, seed=0)
        indices = list(sampler)
        # Should not crash
        assert len(indices) == 3 * 8 * 5


class TestWeightedSampler:
    def test_rare_class_upweighted(self):
        """Rare class should appear more often than its natural frequency."""
        targets = [0] * 1000 + [1] * 10
        ds = FakeDataset(targets)
        sampler = WeightedSampler(ds, num_samples=2000, seed=42)
        indices = list(sampler)
        labels = [ds.targets_lt[i] for i in indices]
        counts = Counter(labels)
        # Class 1 (rare) should have significantly more than 10/1010 * 2000 ≈ 20
        assert counts[1] > 200
