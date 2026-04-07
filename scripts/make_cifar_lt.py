#!/usr/bin/env python
"""Generate and cache CIFAR-LT splits, saving metadata for reproducibility.

Usage:
    python scripts/make_cifar_lt.py --dataset cifar100 --imbalance_factors 10 50 100 200
    python scripts/make_cifar_lt.py --dataset cifar10 --imbalance_factors 50 100 200
"""
import argparse
import json
import os
import sys

import numpy as np

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.cifar_lt import CIFARLT


def main():
    parser = argparse.ArgumentParser(description="Generate CIFAR-LT splits")
    parser.add_argument("--dataset", type=str, default="cifar100", choices=["cifar10", "cifar100"])
    parser.add_argument("--imbalance_factors", type=int, nargs="+", default=[10, 50, 100, 200])
    parser.add_argument("--root", type=str, default="data/")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    print(f"=== Generating {args.dataset.upper()}-LT splits ===")
    print(f"Imbalance factors: {args.imbalance_factors}")

    for IF in args.imbalance_factors:
        print(f"\n--- IF={IF} ---")
        ds = CIFARLT(
            root=args.root,
            dataset=args.dataset,
            imbalance_factor=IF,
            train=True,
            transform=None,
            seed=args.seed,
            download=True,
        )

        save_dir = os.path.join(args.root, f"{args.dataset}_lt")
        ds.save_metadata(save_dir)

        print(f"  Total training samples: {len(ds)}")
        print(f"  Max class count: {ds.class_counts.max()}")
        print(f"  Min class count: {ds.class_counts.min()}")
        print(f"  Metadata saved to: {save_dir}")

    print("\n=== Done! ===")


if __name__ == "__main__":
    main()
