"""Hydra/OmegaConf configuration helpers."""
import os
import subprocess
from pathlib import Path
from typing import Any, Dict

from omegaconf import DictConfig, OmegaConf


def cfg_to_dict(cfg: DictConfig) -> Dict[str, Any]:
    """Convert OmegaConf DictConfig to a plain dict (resolves interpolations)."""
    return OmegaConf.to_container(cfg, resolve=True, throw_on_missing=False)


def setup_output_dir(cfg: DictConfig) -> Path:
    """Create and return the output directory from config.

    Expected config key: ``output_dir``.
    """
    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    # Save resolved config snapshot
    config_path = output_dir / "config.yaml"
    with open(config_path, "w") as f:
        OmegaConf.save(cfg, f)
    return output_dir


def get_git_hash() -> str:
    """Return current git commit hash, or 'unknown' if not in a repo."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        return result.stdout.strip() if result.returncode == 0 else "unknown"
    except Exception:
        return "unknown"


def print_config(cfg: DictConfig) -> None:
    """Pretty-print the resolved config."""
    print("=" * 60)
    print("Configuration")
    print("=" * 60)
    print(OmegaConf.to_yaml(cfg, resolve=True))
    print("=" * 60)
