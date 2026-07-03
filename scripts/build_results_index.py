#!/usr/bin/env python
"""Build a master index of all experiment runs under a root directory.

Walks the tree, identifies runs (directories containing ``metrics.json``
or ``config.yaml``), parses metadata (dataset, method, imbalance factor,
seed, stage) from the path and/or config, and writes:

    <out>.csv
    <out>.json

Usage:
    python scripts/build_results_index.py --root outputs \\
        --out outputs/tables/master_results.csv
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None  # type: ignore

KNOWN_METHODS = [
    "bs_crt", "bscrt", "cbrm_bs", "crt", "balanced_softmax", "bs",
    "ldam", "focal", "ce",
]
KNOWN_DATASETS = ["cifar100lt", "cifar10lt", "imagenet_lt", "places_lt", "inat18",
                  "cifar100", "cifar10"]
KEY_METRICS = [
    "top1_acc", "balanced_acc", "many_acc", "medium_acc", "few_acc",
    "macro_f1", "worst_class_acc", "ece",
]


def _read_json(path: Path) -> dict:
    try:
        with path.open() as f:
            return json.load(f)
    except Exception as e:
        print(f"[warn] failed to read {path}: {e}", file=sys.stderr)
        return {}


def _read_yaml(path: Path) -> dict:
    if yaml is None:
        return {}
    try:
        with path.open() as f:
            return yaml.safe_load(f) or {}
    except Exception as e:
        print(f"[warn] failed to read {path}: {e}", file=sys.stderr)
        return {}


def _get(d: dict, *keys: str, default: Any = None) -> Any:
    cur: Any = d
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def parse_from_path(run_dir: Path) -> dict:
    """Parse metadata from the run directory path (falls back to name)."""
    info = {
        "dataset": "unknown",
        "method": "unknown",
        "imbalance_factor": None,
        "seed": None,
        "stage": None,
    }
    parts = [p.lower() for p in run_dir.parts]
    joined = "/".join(parts)

    for ds in KNOWN_DATASETS:
        if ds in parts or ds in joined:
            info["dataset"] = ds
            break

    for m in KNOWN_METHODS:
        if m in parts:
            info["method"] = m
            break
    if info["method"] == "unknown":
        for m in KNOWN_METHODS:
            if f"_{m}_" in joined or joined.endswith(f"_{m}") or f"/{m}_" in joined:
                info["method"] = m
                break

    m = re.search(r"if(\d+|nat)", joined)
    if m:
        info["imbalance_factor"] = m.group(1) if m.group(1) == "nat" else int(m.group(1))

    m = re.search(r"seed(\d+)", joined)
    if m:
        info["seed"] = int(m.group(1))

    if "_s2" in joined or "stage2" in joined or "/s2/" in joined:
        info["stage"] = "s2"
    elif "_s1" in joined or "stage1" in joined or "/s1/" in joined:
        info["stage"] = "s1"

    if info["method"] == "bs":
        info["method"] = "balanced_softmax"
    if info["method"] == "bscrt":
        info["method"] = "bs_crt"
    # Special-cased ablation phases that map to BS-cRT (frozen, no probes).
    # phaseB4_*, phaseB6_* are bs_crt by construction (lambda_cbr=0 + frozen).
    if info["method"] == "unknown":
        if "phaseb4" in joined or "phaseb6" in joined:
            info["method"] = "bs_crt"
    return info


def parse_from_config(config: dict, path_method: str | None = None) -> dict:
    info: dict = {}
    # Hydra-style
    ds = _get(config, "dataset", "name") or _get(config, "dataset")
    if isinstance(ds, str):
        info["dataset"] = ds
    exp = _get(config, "experiment_name")
    if exp:
        info["experiment_name"] = exp
    # Method detection: presence of `cbrm` block or `stage1_checkpoint` implies a
    # two-stage method. Combined with loss.name we can disambiguate CBRM vs. cRT.
    loss = _get(config, "loss", "name")
    has_cbrm = "cbrm" in config and isinstance(config.get("cbrm"), dict)
    has_stage1_ckpt = bool(config.get("stage1_checkpoint"))
    method: str | None = None
    if has_cbrm:
        if loss == "balanced_softmax":
            method = "cbrm_bs"
        elif loss == "ce":
            method = "cbrm_ce"
        else:
            method = f"cbrm_{loss}" if loss else "cbrm"
    elif has_stage1_ckpt:
        method = "crt"  # cRT is stage1 + ce classifier-retrain on balanced sampler
    elif isinstance(loss, str):
        method = loss  # ce / focal / ldam / balanced_softmax
    # Only override path-based method if we have a confident signal. If path
    # already knows cbrm_bs or crt, keep it.
    if method is not None:
        if path_method in ("cbrm_bs", "crt") and method not in ("cbrm_bs", "crt"):
            pass  # trust the path for two-stage naming
        else:
            info["method"] = method
    imf = _get(config, "dataset", "imbalance_factor")
    if imf is not None:
        info["imbalance_factor"] = imf
    seed = _get(config, "seed")
    if seed is not None:
        info["seed"] = seed
    stage = _get(config, "stage") or _get(config, "train", "stage")
    if stage:
        info["stage"] = str(stage)
    return info


def discover_runs(root: Path, skip_prefixes: tuple[str, ...] = ("smoke",)) -> list[Path]:
    seen: set[Path] = set()
    for dirpath, _dirnames, filenames in os.walk(root):
        fset = set(filenames)
        if "metrics.json" in fset or "config.yaml" in fset:
            p = Path(dirpath)
            # Treat eval-like subdirs as belonging to their parent run.
            if p.name in ("final_eval", "eval"):
                p = p.parent
            # Skip known non-benchmark runs (smoke tests, etc.).
            name = p.name.lower()
            if any(name.startswith(pref) for pref in skip_prefixes):
                continue
            seen.add(p)
    return sorted(seen)


def _status(run_dir: Path, metrics: dict) -> str:
    if not metrics:
        return "incomplete"
    if "top1_acc" in metrics or "balanced_acc" in metrics:
        return "complete"
    if (run_dir / "checkpoints" / "last.pt").exists():
        return "running_or_crashed"
    return "incomplete"


def build_row(run_dir: Path) -> dict:
    metrics_path = run_dir / "metrics.json"
    if not metrics_path.exists():
        alt = run_dir / "final_eval" / "metrics.json"
        if alt.exists():
            metrics_path = alt
    config_path = run_dir / "config.yaml"
    if not config_path.exists():
        alt = run_dir / ".hydra" / "config.yaml"
        if alt.exists():
            config_path = alt

    metrics = _read_json(metrics_path) if metrics_path.exists() else {}
    config = _read_yaml(config_path) if config_path.exists() else {}

    info = parse_from_path(run_dir)
    cfg_info = parse_from_config(config, info.get("method"))
    # Path-based method detection is authoritative for recognized methods.
    # Only use config to fill when path did not identify the method.
    if info.get("method") and info["method"] != "unknown":
        cfg_info.pop("method", None)
    info.update({k: v for k, v in cfg_info.items() if v is not None})
    # Normalize CIFAR dataset name to match typical LaTeX label: add `_lt` if
    # the path clearly indicates a long-tail split.
    if info.get("dataset") in ("cifar100", "cifar10") and info.get("imbalance_factor"):
        info["dataset"] = f"{info['dataset']}_lt"

    row: dict[str, Any] = {
        "run_path": str(run_dir),
        "metrics_path": str(metrics_path) if metrics_path.exists() else "",
        "config_path": str(config_path) if config_path.exists() else "",
        "status": _status(run_dir, metrics),
    }
    row.update(info)
    for k in KEY_METRICS:
        if k in metrics:
            row[k] = metrics[k]
    # Pick a headline metric for quick inspection.
    row["best_metric"] = metrics.get("top1_acc", metrics.get("balanced_acc"))
    return row


def _write_csv(rows: list[dict], path: Path) -> None:
    import csv
    fieldnames: list[str] = []
    for r in rows:
        for k in r:
            if k not in fieldnames:
                fieldnames.append(k)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="outputs", help="Root directory to scan.")
    ap.add_argument("--out", default="outputs/tables/master_results.csv",
                    help="Output CSV path (a sibling .json is also written).")
    args = ap.parse_args()

    root = Path(args.root)
    if not root.exists():
        print(f"[error] root does not exist: {root}", file=sys.stderr)
        return 1

    runs = discover_runs(root)
    print(f"Discovered {len(runs)} run directories under {root}")

    rows = [build_row(r) for r in runs]
    out_csv = Path(args.out)
    out_json = out_csv.with_suffix(".json")

    _write_csv(rows, out_csv)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w") as f:
        json.dump(rows, f, indent=2, default=str)

    n_complete = sum(1 for r in rows if r.get("status") == "complete")
    print(f"Wrote: {out_csv}")
    print(f"Wrote: {out_json}")
    print(f"Complete runs: {n_complete} / {len(rows)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
