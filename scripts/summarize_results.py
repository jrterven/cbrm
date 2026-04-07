#!/usr/bin/env python
"""Aggregate experiment results into summary tables.

Scans output directories for metrics.json files, aggregates across seeds,
and produces:
  - master CSV
  - markdown table
  - per-method averages with std

Usage:
    python scripts/summarize_results.py --input outputs/ --output outputs/summary
"""
import argparse
import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd


def find_metrics_files(root: str):
    """Find all metrics.json files under root."""
    results = []
    for dirpath, dirnames, filenames in os.walk(root):
        for fname in filenames:
            if fname == "metrics.json":
                results.append(os.path.join(dirpath, fname))
    # Also check inside final_eval subdirs
    for dirpath, dirnames, filenames in os.walk(root):
        if "final_eval" in dirnames:
            fpath = os.path.join(dirpath, "final_eval", "metrics.json")
            if os.path.isfile(fpath) and fpath not in results:
                results.append(fpath)
    return results


def parse_run_name(dirpath: str):
    """Extract method, dataset, IF, seed from directory name.

    Expected patterns:
        cifar100_ce_if100_seed1
        cifar100_cbrm_bs_if100_s2_seed1
        cifar100_crt_if100_s2_seed1
    """
    base = os.path.basename(dirpath.rstrip("/"))
    info = {
        "run_dir": base,
        "method": "unknown",
        "dataset": "unknown",
        "imbalance_factor": 0,
        "seed": 0,
        "stage": "s1",
    }

    # Extract seed
    m = re.search(r"seed(\d+)", base)
    if m:
        info["seed"] = int(m.group(1))

    # Extract IF
    m = re.search(r"if(\d+)", base)
    if m:
        info["imbalance_factor"] = int(m.group(1))

    # Extract dataset
    if "cifar100" in base:
        info["dataset"] = "cifar100"
    elif "cifar10" in base:
        info["dataset"] = "cifar10"
    elif "imagenet" in base:
        info["dataset"] = "imagenet_lt"

    # Extract method
    if "cbrm_bs" in base:
        info["method"] = "cbrm_bs"
    elif "crt" in base:
        info["method"] = "crt"
    elif "_bs_" in base or base.startswith("cifar100_bs") or base.startswith("cifar10_bs"):
        info["method"] = "balanced_softmax"
    elif "ldam" in base:
        info["method"] = "ldam"
    elif "focal" in base:
        info["method"] = "focal"
    elif "_ce_" in base:
        info["method"] = "ce"

    # Extract stage
    if "_s2_" in base:
        info["stage"] = "s2"

    return info


def main():
    parser = argparse.ArgumentParser(description="Summarize experiment results")
    parser.add_argument("--input", default="outputs/", help="Root directory with experiment outputs")
    parser.add_argument("--output", default="outputs/summary", help="Output directory for summaries")
    args = parser.parse_args()

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Find all metrics
    metrics_files = find_metrics_files(args.input)
    print(f"Found {len(metrics_files)} metrics files")

    if not metrics_files:
        print("No results found. Run experiments first.")
        return

    # Parse all results
    rows = []
    for mf in metrics_files:
        # Determine the run directory (parent or parent.parent)
        run_dir = os.path.dirname(mf)
        if os.path.basename(run_dir) == "final_eval":
            run_dir = os.path.dirname(run_dir)

        info = parse_run_name(run_dir)
        with open(mf) as f:
            metrics = json.load(f)

        row = {**info, **metrics}
        rows.append(row)

    df = pd.DataFrame(rows)

    # Save master CSV
    master_csv = output_dir / "all_results.csv"
    df.to_csv(master_csv, index=False)
    print(f"Master CSV: {master_csv}")

    # Aggregate by method, dataset, IF (mean ± std across seeds)
    key_metrics = ["top1_acc", "balanced_acc", "many_acc", "medium_acc", "few_acc", "macro_f1", "ece"]
    available_metrics = [m for m in key_metrics if m in df.columns]

    if available_metrics:
        # For two-stage methods, use the s2 results; otherwise s1
        best_rows = []
        for (method, dataset, imf), group in df.groupby(["method", "dataset", "imbalance_factor"]):
            # Prefer stage 2 if available
            if "s2" in group["stage"].values:
                subset = group[group["stage"] == "s2"]
            else:
                subset = group
            best_rows.append(subset)

        if best_rows:
            df_best = pd.concat(best_rows, ignore_index=True)
        else:
            df_best = df

        agg_rows = []
        for (method, dataset, imf), group in df_best.groupby(["method", "dataset", "imbalance_factor"]):
            row = {"method": method, "dataset": dataset, "imbalance_factor": imf, "n_seeds": len(group)}
            for m in available_metrics:
                if m in group.columns:
                    vals = group[m].dropna().values
                    if len(vals) > 0:
                        row[f"{m}_mean"] = np.mean(vals)
                        row[f"{m}_std"] = np.std(vals)
            agg_rows.append(row)

        df_agg = pd.DataFrame(agg_rows)
        agg_csv = output_dir / "aggregated_results.csv"
        df_agg.to_csv(agg_csv, index=False)
        print(f"Aggregated CSV: {agg_csv}")

        # Markdown table
        md_path = output_dir / "results_table.md"
        with open(md_path, "w") as f:
            f.write("# Experiment Results\n\n")
            for dataset in sorted(df_agg["dataset"].unique()):
                ds_df = df_agg[df_agg["dataset"] == dataset].sort_values(["imbalance_factor", "method"])
                f.write(f"\n## {dataset}\n\n")
                f.write("| Method | IF | Top-1 | Balanced | Many | Medium | Few | F1 | ECE |\n")
                f.write("|--------|-----|-------|----------|------|--------|-----|-----|-----|\n")
                for _, row in ds_df.iterrows():
                    def fmt(m):
                        mean_key = f"{m}_mean"
                        std_key = f"{m}_std"
                        if mean_key in row and not pd.isna(row.get(mean_key)):
                            s = f"{row[mean_key]:.2f}"
                            if std_key in row and not pd.isna(row.get(std_key)):
                                s += f"±{row[std_key]:.2f}"
                            return s
                        return "-"
                    f.write(
                        f"| {row['method']} | {row['imbalance_factor']} | "
                        f"{fmt('top1_acc')} | {fmt('balanced_acc')} | "
                        f"{fmt('many_acc')} | {fmt('medium_acc')} | "
                        f"{fmt('few_acc')} | {fmt('macro_f1')} | {fmt('ece')} |\n"
                    )
        print(f"Markdown table: {md_path}")

    print("Done!")


if __name__ == "__main__":
    main()
