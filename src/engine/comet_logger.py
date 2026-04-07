"""Comet ML logging wrapper.

Reads credentials from ~/.comet.config (never hardcoded).
Can be disabled via config: logging.comet.enabled = false.
"""
import os
from typing import Any, Dict, List, Optional

import numpy as np

from src.utils.dist import is_main_process
from src.utils.config import get_git_hash


class CometLogger:
    """Wrapper around comet_ml.Experiment with graceful disable.

    Only logs on rank 0. If Comet is disabled or import fails,
    all methods become no-ops.

    Args:
        enabled: Whether Comet logging is active.
        project_name: Comet project name.
        workspace: Comet workspace (reads from ~/.comet.config if None).
        experiment_name: Name for this experiment run.
        tags: List of string tags.
    """

    def __init__(
        self,
        enabled: bool = True,
        project_name: str = "long-tail-experiments",
        workspace: Optional[str] = None,
        experiment_name: Optional[str] = None,
        tags: Optional[List[str]] = None,
    ):
        self.enabled = enabled and is_main_process()
        self.experiment = None

        if not self.enabled:
            return

        try:
            from comet_ml import Experiment

            kwargs = {"project_name": project_name}
            if workspace:
                kwargs["workspace"] = workspace

            self.experiment = Experiment(**kwargs)

            if experiment_name:
                self.experiment.set_name(experiment_name)
            if tags:
                self.experiment.add_tags(tags)

            # Log git hash
            git_hash = get_git_hash()
            if git_hash != "unknown":
                self.experiment.log_other("git_hash", git_hash)

        except Exception as e:
            print(f"[CometLogger] WARNING: Failed to initialize Comet: {e}")
            self.enabled = False
            self.experiment = None

    def log_parameters(self, params: Dict[str, Any]) -> None:
        """Log hyperparameters."""
        if self.experiment:
            self.experiment.log_parameters(params)

    def log_metric(self, name: str, value: float, step: Optional[int] = None, epoch: Optional[int] = None) -> None:
        """Log a single metric."""
        if self.experiment:
            self.experiment.log_metric(name, value, step=step, epoch=epoch)

    def log_metrics(self, metrics: Dict[str, float], step: Optional[int] = None, epoch: Optional[int] = None, prefix: str = "") -> None:
        """Log multiple metrics."""
        if self.experiment:
            for k, v in metrics.items():
                name = f"{prefix}{k}" if prefix else k
                self.experiment.log_metric(name, v, step=step, epoch=epoch)

    def log_confusion_matrix(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        labels: Optional[List[str]] = None,
        title: str = "Confusion Matrix",
        epoch: Optional[int] = None,
    ) -> None:
        """Log confusion matrix."""
        if self.experiment:
            try:
                self.experiment.log_confusion_matrix(
                    y_true=y_true.tolist(),
                    y_predicted=y_pred.tolist(),
                    labels=labels,
                    title=title,
                    epoch=epoch,
                )
            except Exception as e:
                print(f"[CometLogger] WARNING: Failed to log confusion matrix: {e}")

    def log_image(self, filepath: str, name: str, step: Optional[int] = None) -> None:
        """Log an image file."""
        if self.experiment and os.path.exists(filepath):
            self.experiment.log_image(filepath, name=name, step=step)

    def log_asset(self, filepath: str, file_name: Optional[str] = None) -> None:
        """Log a file as an asset."""
        if self.experiment and os.path.exists(filepath):
            self.experiment.log_asset(filepath, file_name=file_name)

    def log_other(self, key: str, value: Any) -> None:
        """Log arbitrary key-value."""
        if self.experiment:
            self.experiment.log_other(key, value)

    def set_epoch(self, epoch: int) -> None:
        """Set the current epoch for context."""
        if self.experiment:
            self.experiment.log_other("current_epoch", epoch)

    def end(self) -> None:
        """End the experiment."""
        if self.experiment:
            self.experiment.end()


def build_comet_logger(cfg) -> CometLogger:
    """Build CometLogger from config.

    Expected config structure:
        logging:
          comet:
            enabled: true
            project_name: "long-tail-experiments"
            workspace: null
            experiment_name: null
            tags: []
    """
    comet_cfg = cfg.get("logging", {}).get("comet", {})
    return CometLogger(
        enabled=comet_cfg.get("enabled", True),
        project_name=comet_cfg.get("project_name", "long-tail-experiments"),
        workspace=comet_cfg.get("workspace", None),
        experiment_name=comet_cfg.get("experiment_name", None),
        tags=list(comet_cfg.get("tags", [])),
    )
