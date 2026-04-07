#!/usr/bin/env python
"""Stage 2 training: cRT (classifier retraining) or CBRM boundary-risk finetuning.

Loads a Stage 1 checkpoint, optionally freezes backbone, and trains with
class-balanced sampling.

Usage:
    # cRT
    python scripts/train_stage2.py experiment=cifar100lt_crt_if100_stage2 seed=1

    # CBRM-BS
    python scripts/train_stage2.py experiment=cifar100lt_cbrm_bs_if100_stage2 seed=1

    # With custom stage-1 checkpoint
    python scripts/train_stage2.py experiment=cifar100lt_cbrm_bs_if100_stage2 \
        stage1_checkpoint=outputs/my_run/best.pt
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import hydra
from omegaconf import DictConfig
import numpy as np
import torch

from src.data.datasets import build_datasets, build_loaders
from src.engine.checkpoint import load_checkpoint
from src.engine.comet_logger import build_comet_logger
from src.engine.distributed import init_distributed, wrap_ddp, get_device, finalize
from src.engine.trainer import Trainer
from src.losses import build_anchor_loss, build_cbrm_loss
from src.models.backbones import build_backbone
from src.models.classifier import build_classifier
from src.models.prototypes import PrototypeMemory
from src.utils.config import setup_output_dir, print_config, cfg_to_dict
from src.utils.dist import is_main_process
from src.utils.logging import get_logger
from src.utils.misc import freeze_module, unfreeze_module
from src.utils.seed import set_seed


def _extract_features(backbone, train_loader, device, max_batches=50):
    """Extract features from training set for prototype initialization."""
    backbone.eval()
    feats_list = []
    labels_list = []
    with torch.no_grad():
        for i, (images, targets) in enumerate(train_loader):
            if i >= max_batches:
                break
            if isinstance(images, list):
                images = images[0]
            images = images.to(device, non_blocking=True)
            features = backbone(images)
            features = torch.nn.functional.normalize(features, p=2, dim=1)
            feats_list.append(features.cpu())
            labels_list.append(targets)
    backbone.train()
    return torch.cat(feats_list), torch.cat(labels_list)


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    # Override Hydra's working directory back to the project root
    os.chdir(hydra.utils.get_original_cwd())
    # --- Distributed ---
    rank, world_size, distributed = init_distributed()
    set_seed(cfg.seed)
    device = get_device()

    if is_main_process():
        output_dir = setup_output_dir(cfg)
        print_config(cfg)

    logger = get_logger("train_stage2", log_file=os.path.join(cfg.output_dir, "train.log"))

    # --- Data ---
    logger.info("Building datasets...")
    train_ds, test_ds = build_datasets(cfg)
    class_counts = train_ds.get_class_counts()
    num_classes = cfg.dataset.num_classes

    train_loader, test_loader = build_loaders(cfg, train_ds, test_ds, distributed=distributed)

    # --- Model ---
    logger.info("Building model...")
    backbone = build_backbone(cfg.model.backbone)
    feat_dim = backbone.feat_dim
    classifier = build_classifier(
        cfg.model.classifier, feat_dim, num_classes,
        scale=cfg.model.get("scale", 30.0),
    )
    backbone = backbone.to(device)
    classifier = classifier.to(device)

    # --- Load Stage 1 checkpoint ---
    s1_path = cfg.get("stage1_checkpoint", None)
    if s1_path is None:
        raise ValueError("stage1_checkpoint must be specified for Stage 2 training!")
    if not os.path.isfile(s1_path):
        raise FileNotFoundError(f"Stage 1 checkpoint not found: {s1_path}")

    logger.info(f"Loading stage-1 checkpoint: {s1_path}")
    load_checkpoint(s1_path, backbone, classifier, map_location=str(device))

    # --- Freeze backbone ---
    train_cfg = cfg.train
    if train_cfg.get("freeze_backbone", False):
        logger.info("Freezing entire backbone (cRT mode)")
        freeze_module(backbone)
    elif train_cfg.get("unfreeze_last_block", True):
        logger.info("Freezing backbone except last block")
        freeze_module(backbone)
        bb = backbone.module if hasattr(backbone, "module") else backbone
        unfreeze_module(bb.last_block)
    else:
        logger.info("Backbone fully trainable")

    # --- CBRM components ---
    cbrm_loss_fn = None
    prototype_memory = None
    cbrm_cfg = cfg.get("cbrm", {})

    if cbrm_cfg.get("enabled", False):
        logger.info("Initializing CBRM components...")

        # Prototype memory
        M = cbrm_cfg.get("num_prototypes", 2)
        prototype_memory = PrototypeMemory(
            num_classes=num_classes,
            feat_dim=feat_dim,
            num_prototypes=M,
            momentum=cbrm_cfg.get("prototype_momentum", 0.99),
        ).to(device)

        # Initialize prototypes from features
        logger.info("Extracting features for prototype initialization...")
        feats, labs = _extract_features(backbone, train_loader, device)
        prototype_memory.initialize_from_features(feats.to(device), labs.to(device))
        logger.info(f"Prototypes initialized: {num_classes} classes × {M} prototypes")

        # CBRM loss
        cbrm_loss_fn = build_cbrm_loss(cbrm_cfg, class_counts)
        cbrm_loss_fn = cbrm_loss_fn.to(device)

    # --- Anchor loss ---
    anchor_loss_fn = build_anchor_loss(cfg.loss, class_counts).to(device)

    # --- DDP ---
    if distributed:
        backbone = wrap_ddp(backbone, device.index, find_unused_parameters=True)
        classifier = wrap_ddp(classifier, device.index)

    # --- Optimizer (only trainable params) ---
    params = [p for p in backbone.parameters() if p.requires_grad]
    params += list(classifier.parameters())

    if train_cfg.optimizer == "sgd":
        optimizer = torch.optim.SGD(
            params, lr=train_cfg.lr,
            momentum=train_cfg.get("momentum", 0.9),
            weight_decay=train_cfg.get("weight_decay", 5e-4),
        )
    elif train_cfg.optimizer == "adamw":
        optimizer = torch.optim.AdamW(
            params, lr=train_cfg.lr,
            weight_decay=train_cfg.get("weight_decay", 5e-4),
        )
    else:
        raise ValueError(f"Unknown optimizer: {train_cfg.optimizer}")

    # --- Scheduler ---
    if train_cfg.scheduler == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=train_cfg.epochs)
    else:
        scheduler = None

    # --- Comet ---
    comet_logger = build_comet_logger(cfg)
    stage_label = "cbrm_s2" if cbrm_cfg.get("enabled", False) else "crt_s2"
    if comet_logger.experiment:
        exp_name = f"{stage_label}_{cfg.dataset.name}_if{cfg.dataset.imbalance_factor}_s{cfg.seed}"
        comet_logger.experiment.set_name(exp_name)
        comet_logger.experiment.add_tags([
            stage_label, cfg.dataset.name, f"if{cfg.dataset.imbalance_factor}",
            "stage2", f"seed{cfg.seed}",
        ])

    # --- Trainer ---
    trainer = Trainer(
        cfg=cfg,
        backbone=backbone,
        classifier=classifier,
        anchor_loss_fn=anchor_loss_fn,
        optimizer=optimizer,
        scheduler=scheduler,
        train_loader=train_loader,
        test_loader=test_loader,
        device=device,
        class_counts=class_counts,
        comet_logger=comet_logger,
        cbrm_loss_fn=cbrm_loss_fn,
        prototype_memory=prototype_memory,
    )

    # --- Train ---
    resume = cfg.get("resume", None)
    metrics = trainer.train(resume_path=resume)

    if is_main_process():
        logger.info(f"Stage 2 complete. Best top1={trainer.best_metric:.4f}")
        logger.info(f"Output: {cfg.output_dir}")

    finalize()


if __name__ == "__main__":
    main()
