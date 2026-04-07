#!/usr/bin/env python
"""Standalone evaluation on a saved checkpoint.

Usage:
    python scripts/eval.py --checkpoint outputs/cifar100_bs_if100_seed1/best.pt \
        --output outputs/cifar100_bs_if100_seed1/eval
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
from omegaconf import OmegaConf

from src.data.datasets import build_datasets, build_loaders
from src.engine.evaluator import evaluate
from src.models.backbones import build_backbone
from src.models.classifier import build_classifier
from src.utils.seed import set_seed


def main():
    parser = argparse.ArgumentParser(description="Evaluate a checkpoint")
    parser.add_argument("--checkpoint", required=True, help="Path to checkpoint .pt file")
    parser.add_argument("--output", default=None, help="Output directory for metrics/plots")
    parser.add_argument("--device", default="cuda:0", help="Device")
    parser.add_argument("--amp", action="store_true", help="Enable AMP")
    args = parser.parse_args()

    # Load checkpoint
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = OmegaConf.create(state["config"])
    class_counts = np.array(state["class_counts"])
    num_classes = cfg.dataset.num_classes

    set_seed(cfg.get("seed", 1))
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    # Build model
    backbone = build_backbone(cfg.model.backbone)
    classifier = build_classifier(
        cfg.model.classifier, backbone.feat_dim, num_classes,
        scale=cfg.model.get("scale", 30.0),
    )
    backbone.load_state_dict(state["backbone"])
    classifier.load_state_dict(state["classifier"])
    backbone = backbone.to(device)
    classifier = classifier.to(device)

    # Build test data
    _, test_ds = build_datasets(cfg)
    cfg_eval = OmegaConf.create({
        "train": {"batch_size": 128, "eval_batch_size": 256, "num_workers": 4,
                  "pin_memory": True, "sampler": "instance"},
        "seed": cfg.get("seed", 1),
    })
    from torch.utils.data import DataLoader
    test_loader = DataLoader(
        test_ds, batch_size=256, shuffle=False, num_workers=4, pin_memory=True,
    )

    # Evaluate
    output_dir = args.output or os.path.join(os.path.dirname(args.checkpoint), "eval")
    result = evaluate(
        backbone, classifier, test_loader, num_classes, class_counts,
        device, output_dir=output_dir, amp_enabled=args.amp,
    )

    # Print summary
    metrics = result["metrics"]
    print("\n" + "=" * 60)
    print("Evaluation Results")
    print("=" * 60)
    for k, v in sorted(metrics.items()):
        if isinstance(v, float):
            print(f"  {k:30s}: {v:.4f}")
    print("=" * 60)
    print(f"Outputs saved to: {output_dir}")


if __name__ == "__main__":
    main()
