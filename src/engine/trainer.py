"""Unified Trainer for Stage 1 (baselines + representation) and Stage 2 (CBRM / cRT)."""
import os
import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.engine.checkpoint import save_checkpoint, load_checkpoint
from src.engine.comet_logger import CometLogger
from src.engine.evaluator import evaluate
from src.engine.hooks import LRSchedulerHook, DRWHook, CBRMWarmupHook
from src.losses.cbrm import CBRMLoss
from src.losses.supcon import SupConLoss
from src.models.prototypes import PrototypeMemory
from src.utils.config import cfg_to_dict
from src.utils.dist import is_main_process
from src.utils.logging import get_logger, CSVLogger
from src.utils.misc import build_amp_scaler, ETA

logger = get_logger(__name__)


class Trainer:
    """Unified training loop supporting single-stage baselines, cRT, and CBRM.

    Args:
        cfg: Full resolved OmegaConf config.
        backbone: Feature extractor.
        classifier: Classification head.
        anchor_loss_fn: Primary classification loss (CE, BS, Focal, LDAM).
        optimizer: Optimizer.
        scheduler: LR scheduler.
        train_loader: Training DataLoader.
        test_loader: Test/eval DataLoader.
        device: CUDA device.
        class_counts: Per-class training sample counts.
        comet_logger: Optional CometLogger.
        cbrm_loss_fn: Optional CBRM loss module (Stage 2 only).
        prototype_memory: Optional PrototypeMemory (Stage 2 only).
        supcon_loss_fn: Optional SupCon loss (Stage 1 with contrastive branch).
        projection_head: Optional projection head for SupCon.
    """

    def __init__(
        self,
        cfg: DictConfig,
        backbone: nn.Module,
        classifier: nn.Module,
        anchor_loss_fn: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Any,
        train_loader: DataLoader,
        test_loader: DataLoader,
        device: torch.device,
        class_counts: np.ndarray,
        comet_logger: Optional[CometLogger] = None,
        cbrm_loss_fn: Optional[CBRMLoss] = None,
        prototype_memory: Optional[PrototypeMemory] = None,
        supcon_loss_fn: Optional[SupConLoss] = None,
        projection_head: Optional[nn.Module] = None,
    ):
        self.cfg = cfg
        self.backbone = backbone
        self.classifier = classifier
        self.anchor_loss_fn = anchor_loss_fn
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.train_loader = train_loader
        self.test_loader = test_loader
        self.device = device
        self.class_counts = class_counts
        self.comet = comet_logger
        self.cbrm_loss_fn = cbrm_loss_fn
        self.prototype_memory = prototype_memory
        self.supcon_loss_fn = supcon_loss_fn
        self.projection_head = projection_head

        # Training config
        train_cfg = cfg.train
        self.epochs = train_cfg.epochs
        self.amp_enabled = train_cfg.get("amp", False)
        self.grad_accum_steps = train_cfg.get("grad_accum_steps", 1)
        self.num_classes = len(class_counts)

        # Classifier scale (for CBRM boundary probes)
        if hasattr(classifier, "scale"):
            self.classifier_scale = classifier.scale
        elif hasattr(classifier, "module") and hasattr(classifier.module, "scale"):
            self.classifier_scale = classifier.module.scale
        else:
            self.classifier_scale = 1.0

        # SupCon weight
        self.supcon_weight = cfg.get("supcon", {}).get("weight", 0.1)

        # AMP scaler
        self.scaler = build_amp_scaler(self.amp_enabled)

        # Output directory
        self.output_dir = Path(cfg.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # CSV logger
        csv_fields = ["epoch", "lr", "train_loss", "top1_acc", "balanced_acc",
                       "many_acc", "medium_acc", "few_acc", "macro_f1", "ece"]
        self.csv_logger = CSVLogger(str(self.output_dir / "training_log.csv"), csv_fields) if is_main_process() else None

        # TensorBoard
        self.tb_writer = None
        if is_main_process() and train_cfg.get("tensorboard", False):
            try:
                from torch.utils.tensorboard import SummaryWriter
                self.tb_writer = SummaryWriter(log_dir=str(self.output_dir / "tb"))
            except ImportError:
                logger.warning("TensorBoard not available, skipping.")

        # Hooks
        self.hooks = []
        self.lr_hook = LRSchedulerHook(scheduler) if scheduler else None
        if self.lr_hook:
            self.hooks.append(self.lr_hook)

        # DRW hook for LDAM
        from src.losses.ldam import LDAMLoss
        if isinstance(anchor_loss_fn, LDAMLoss):
            self.hooks.append(DRWHook(anchor_loss_fn))

        # CBRM warmup hook
        self.cbrm_warmup = None
        if cbrm_loss_fn is not None:
            warmup_epochs = cfg.get("cbrm", {}).get("warmup_epochs", 3)
            self.cbrm_warmup = CBRMWarmupHook(warmup_epochs)
            self.hooks.append(self.cbrm_warmup)

        # Best metric tracking
        self.best_metric = 0.0
        self.start_epoch = 0

        # Detect if backbone is fully frozen (cRT) — keep it in eval mode
        # to preserve BatchNorm running statistics from stage 1
        trainable_bb = sum(1 for p in backbone.parameters() if p.requires_grad)
        self.backbone_frozen = (trainable_bb == 0)

    def train(self, resume_path: Optional[str] = None) -> Dict[str, Any]:
        """Run the full training loop.

        Args:
            resume_path: Optional path to resume from checkpoint.

        Returns:
            Dict with final metrics.
        """
        # Resume if requested
        if resume_path and os.path.isfile(resume_path):
            meta = load_checkpoint(
                resume_path, self.backbone, self.classifier,
                self.optimizer, self.scheduler,
                prototype_memory=self.prototype_memory,
                scaler=self.scaler,
            )
            self.start_epoch = meta["epoch"] + 1
            self.best_metric = meta["best_metric"]
            logger.info(f"Resumed from epoch {self.start_epoch}, best_metric={self.best_metric:.4f}")

        # Log hyperparameters
        if self.comet:
            self.comet.log_parameters(cfg_to_dict(self.cfg))
            self.comet.log_other("output_dir", str(self.output_dir))

        eta = ETA(self.epochs - self.start_epoch)

        for epoch in range(self.start_epoch, self.epochs):
            # Hooks: epoch start
            for h in self.hooks:
                if hasattr(h, "on_epoch_start"):
                    h.on_epoch_start(epoch)

            # Set epoch on samplers
            if hasattr(self.train_loader.sampler, "set_epoch"):
                self.train_loader.sampler.set_epoch(epoch)

            # Train one epoch
            train_metrics = self._train_epoch(epoch)

            # Evaluate
            eval_result = evaluate(
                self.backbone, self.classifier, self.test_loader,
                self.num_classes, self.class_counts, self.device,
                amp_enabled=self.amp_enabled,
            )
            eval_metrics = eval_result["metrics"]

            # Current LR
            lr = self.optimizer.param_groups[0]["lr"]

            # Hooks: epoch end
            for h in self.hooks:
                if hasattr(h, "on_epoch_end"):
                    h.on_epoch_end(epoch)

            # Logging
            if is_main_process():
                logger.info(
                    f"Epoch {epoch}/{self.epochs-1} | "
                    f"lr={lr:.6f} | loss={train_metrics['loss']:.4f} | "
                    f"top1={eval_metrics['top1_acc']:.4f} | "
                    f"bal={eval_metrics['balanced_acc']:.4f} | "
                    f"{eta.step(epoch - self.start_epoch + 1)}"
                )

                if self.csv_logger:
                    self.csv_logger.log({
                        "epoch": epoch, "lr": lr,
                        "train_loss": train_metrics["loss"],
                        **{k: eval_metrics.get(k, 0) for k in
                           ["top1_acc", "balanced_acc", "many_acc", "medium_acc", "few_acc", "macro_f1", "ece"]},
                    })

                if self.comet:
                    self.comet.log_metrics(train_metrics, epoch=epoch, prefix="train/")
                    self.comet.log_metrics(eval_metrics, epoch=epoch, prefix="eval/")
                    self.comet.log_metric("lr", lr, epoch=epoch)

                if self.tb_writer:
                    self.tb_writer.add_scalar("train/loss", train_metrics["loss"], epoch)
                    self.tb_writer.add_scalar("lr", lr, epoch)
                    for k, v in eval_metrics.items():
                        if isinstance(v, (int, float)):
                            self.tb_writer.add_scalar(f"eval/{k}", v, epoch)

                # Save best model
                current_metric = eval_metrics["top1_acc"]
                if current_metric > self.best_metric:
                    self.best_metric = current_metric
                    save_checkpoint(
                        str(self.output_dir / "best.pt"),
                        self.backbone, self.classifier,
                        self.optimizer, self.scheduler,
                        epoch, self.best_metric,
                        cfg_to_dict(self.cfg),
                        class_counts=self.class_counts,
                        prototype_memory=self.prototype_memory,
                        scaler=self.scaler,
                    )

                # Save periodic checkpoint
                if (epoch + 1) % max(1, self.cfg.train.get("save_every", 50)) == 0 or epoch == self.epochs - 1:
                    save_checkpoint(
                        str(self.output_dir / f"epoch_{epoch}.pt"),
                        self.backbone, self.classifier,
                        self.optimizer, self.scheduler,
                        epoch, self.best_metric,
                        cfg_to_dict(self.cfg),
                        class_counts=self.class_counts,
                        prototype_memory=self.prototype_memory,
                        scaler=self.scaler,
                    )

        # Final evaluation with plots
        if is_main_process():
            logger.info("Running final evaluation with plots...")
            final_result = evaluate(
                self.backbone, self.classifier, self.test_loader,
                self.num_classes, self.class_counts, self.device,
                output_dir=str(self.output_dir / "final_eval"),
                amp_enabled=self.amp_enabled,
            )
            # Log confusion matrix to Comet
            if self.comet:
                self.comet.log_confusion_matrix(
                    y_true=np.concatenate([t.cpu().numpy() if isinstance(t, torch.Tensor) else np.array(t)
                                           for _, t in self.test_loader]),
                    y_pred=np.array([]),  # placeholder
                    title="Final Confusion Matrix",
                    epoch=self.epochs - 1,
                )
                # Log artifacts
                for fname in ["metrics.json", "per_class_metrics.csv", "confusion_matrix.png"]:
                    fpath = self.output_dir / "final_eval" / fname
                    if fpath.exists():
                        self.comet.log_asset(str(fpath))

            if self.csv_logger:
                self.csv_logger.close()
            if self.tb_writer:
                self.tb_writer.close()
            if self.comet:
                self.comet.end()

            return final_result["metrics"]

        return {}

    def _train_epoch(self, epoch: int) -> Dict[str, float]:
        """Run one training epoch.

        Returns:
            Dict with averaged training metrics.
        """
        if self.backbone_frozen:
            self.backbone.eval()
        else:
            self.backbone.train()
        self.classifier.train()
        if self.projection_head is not None:
            self.projection_head.train()

        total_loss = 0.0
        total_anchor = 0.0
        total_cbrm = 0.0
        total_supcon = 0.0
        n_batches = 0

        pbar = tqdm(self.train_loader, desc=f"Train Epoch {epoch}", leave=False) if is_main_process() else self.train_loader

        for batch_idx, (images, targets) in enumerate(pbar):
            # Handle SupCon two-view
            if isinstance(images, list):
                # Two views: images = [view1, view2]
                images = torch.cat(images, dim=0)
                targets_supcon = targets.repeat(2)
                is_two_view = True
            else:
                targets_supcon = targets
                is_two_view = False

            images = images.to(self.device, non_blocking=True)
            targets = targets.to(self.device, non_blocking=True)
            targets_supcon = targets_supcon.to(self.device, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=self.amp_enabled):
                features = self.backbone(images)

                # For two-view, split features back
                if is_two_view:
                    features_cls = features[:targets.size(0)]
                else:
                    features_cls = features

                logits = self.classifier(features_cls)
                loss_anchor = self.anchor_loss_fn(logits, targets)
                loss = loss_anchor

                # SupCon branch
                loss_sc = torch.tensor(0.0, device=self.device)
                if self.supcon_loss_fn is not None and self.projection_head is not None:
                    proj = self.projection_head(features)
                    loss_sc = self.supcon_loss_fn(proj, targets_supcon)
                    loss = loss + self.supcon_weight * loss_sc

                # CBRM branch (Stage 2)
                loss_cbrm_val = torch.tensor(0.0, device=self.device)
                if self.cbrm_loss_fn is not None:
                    enable_cbr = self.cbrm_warmup.is_cbr_enabled() if self.cbrm_warmup else True

                    # Get classifier weights
                    clf = self.classifier.module if hasattr(self.classifier, "module") else self.classifier
                    if hasattr(clf, "weight"):
                        clf_weight = clf.weight
                    elif hasattr(clf, "fc"):
                        clf_weight = clf.fc.weight
                    else:
                        raise RuntimeError("Cannot extract classifier weight for CBRM")

                    cbrm_out = self.cbrm_loss_fn(
                        features=features_cls,
                        logits=logits,
                        labels=targets,
                        classifier_weight=clf_weight,
                        classifier_scale=self.classifier_scale,
                        prototype_memory=self.prototype_memory,
                        enable_cbr=enable_cbr,
                    )
                    loss_cbrm_val = cbrm_out["total_cbrm"]
                    loss = loss + loss_cbrm_val

            # Gradient accumulation
            scaled_loss = loss / self.grad_accum_steps

            if self.scaler is not None:
                self.scaler.scale(scaled_loss).backward()
                if (batch_idx + 1) % self.grad_accum_steps == 0:
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    self.optimizer.zero_grad()
            else:
                scaled_loss.backward()
                if (batch_idx + 1) % self.grad_accum_steps == 0:
                    self.optimizer.step()
                    self.optimizer.zero_grad()

            total_loss += loss.item()
            total_anchor += loss_anchor.item()
            total_cbrm += loss_cbrm_val.item()
            total_supcon += loss_sc.item()
            n_batches += 1

            if is_main_process() and isinstance(pbar, tqdm):
                pbar.set_postfix(loss=f"{loss.item():.4f}", lr=f"{self.optimizer.param_groups[0]['lr']:.6f}")

        return {
            "loss": total_loss / max(n_batches, 1),
            "anchor_loss": total_anchor / max(n_batches, 1),
            "cbrm_loss": total_cbrm / max(n_batches, 1),
            "supcon_loss": total_supcon / max(n_batches, 1),
        }
