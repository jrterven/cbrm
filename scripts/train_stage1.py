#!/usr/bin/env python
"""Stage 1 training: single-stage baselines or representation learning.

Supports: CE, Focal, LDAM-DRW, Balanced Softmax, cRT stage-1.
Optional: supervised contrastive branch.

Usage:
    python scripts/train_stage1.py experiment=cifar100lt_ce_if100 seed=1
    python scripts/train_stage1.py experiment=cifar100lt_bs_if100 seed=42

DDP:
    torchrun --nproc_per_node=4 scripts/train_stage1.py experiment=cifar100lt_ce_if100
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import hydra
from omegaconf import DictConfig, OmegaConf
import torch

from src.data.datasets import build_datasets, build_loaders
from src.engine.checkpoint import save_checkpoint
from src.engine.comet_logger import build_comet_logger
from src.engine.distributed import init_distributed, wrap_ddp, get_device, finalize
from src.engine.trainer import Trainer
from src.losses import build_anchor_loss
from src.losses.supcon import SupConLoss
from src.models.backbones import build_backbone
from src.models.classifier import build_classifier
from src.models.projection_head import ProjectionHead
from src.utils.config import setup_output_dir, print_config, cfg_to_dict
from src.utils.dist import is_main_process
from src.utils.logging import get_logger
from src.utils.seed import set_seed


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    # Override Hydra's working directory back to the project root
    os.chdir(hydra.utils.get_original_cwd())
    # --- Distributed setup ---
    rank, world_size, distributed = init_distributed()

    # --- Seed ---
    set_seed(cfg.seed)

    # --- Device ---
    device = get_device()

    # --- Output dir ---
    if is_main_process():
        output_dir = setup_output_dir(cfg)
        print_config(cfg)

    logger = get_logger("train_stage1", log_file=os.path.join(cfg.output_dir, "train.log"))

    # --- Data ---
    logger.info("Building datasets...")
    train_ds, test_ds = build_datasets(cfg)
    class_counts = train_ds.get_class_counts()
    num_classes = cfg.dataset.num_classes
    logger.info(f"Dataset: {cfg.dataset.name}, classes={num_classes}, "
                f"train_samples={len(train_ds)}, IF={cfg.dataset.imbalance_factor}")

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

    if distributed:
        backbone = wrap_ddp(backbone, device.index)
        classifier = wrap_ddp(classifier, device.index)

    # --- SupCon branch ---
    supcon_loss_fn = None
    projection_head = None
    if cfg.supcon.get("enabled", False):
        logger.info("Enabling supervised contrastive branch")
        projection_head = ProjectionHead(
            in_dim=feat_dim,
            hidden_dim=cfg.supcon.get("proj_hidden_dim", 256),
            out_dim=cfg.supcon.get("proj_out_dim", 128),
        ).to(device)
        supcon_loss_fn = SupConLoss(temperature=cfg.supcon.get("temperature", 0.07))
        if distributed:
            projection_head = wrap_ddp(projection_head, device.index)

    # --- Loss ---
    logger.info(f"Building loss: {cfg.loss.name}")
    anchor_loss_fn = build_anchor_loss(cfg.loss, class_counts)
    anchor_loss_fn = anchor_loss_fn.to(device)

    # --- Optimizer ---
    params = list(backbone.parameters()) + list(classifier.parameters())
    if projection_head is not None:
        params += list(projection_head.parameters())

    train_cfg = cfg.train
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
    elif train_cfg.scheduler == "multistep":
        milestones = train_cfg.get("milestones", [160, 180])
        scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=milestones, gamma=0.01)
    else:
        scheduler = None

    # --- Comet ---
    comet_logger = build_comet_logger(cfg)
    if comet_logger.experiment:
        exp_name = f"{cfg.loss.name}_{cfg.dataset.name}_if{cfg.dataset.imbalance_factor}_s{cfg.seed}"
        comet_logger.experiment.set_name(exp_name)
        comet_logger.experiment.add_tags([
            cfg.loss.name, cfg.dataset.name, f"if{cfg.dataset.imbalance_factor}",
            "stage1", f"seed{cfg.seed}",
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
        supcon_loss_fn=supcon_loss_fn,
        projection_head=projection_head,
    )

    # --- Train ---
    resume = cfg.get("resume", None)
    metrics = trainer.train(resume_path=resume)

    if is_main_process():
        logger.info(f"Training complete. Best top1={trainer.best_metric:.4f}")
        logger.info(f"Output: {cfg.output_dir}")

    finalize()


if __name__ == "__main__":
    main()
