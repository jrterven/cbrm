#!/usr/bin/env python
"""Generate comparison plots from summary CSV.

Usage:
    python scripts/plot_results.py --input outputs/summary/aggregated_results.csv \
        --output outputs/summary/plots
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_method_comparison(df, dataset, metric, output_dir):
    """Bar chart comparing methods across imbalance factors for one metric."""
    ds_df = df[df["dataset"] == dataset]
    if ds_df.empty:
        return

    ifs = sorted(ds_df["imbalance_factor"].unique())
    methods = sorted(ds_df["method"].unique())
    n_methods = len(methods)
    n_ifs = len(ifs)

    fig, ax = plt.subplots(figsize=(max(6, n_ifs * 2), 5))
    x = np.arange(n_ifs)
    width = 0.8 / max(n_methods, 1)

    mean_col = f"{metric}_mean"
    std_col = f"{metric}_std"

    for i, method in enumerate(methods):
        means = []
        stds = []
        for imf in ifs:
            row = ds_df[(ds_df["method"] == method) & (ds_df["imbalance_factor"] == imf)]
            if not row.empty and mean_col in row.columns:
                means.append(float(row[mean_col].iloc[0]) if not pd.isna(row[mean_col].iloc[0]) else 0)
                stds.append(float(row[std_col].iloc[0]) if std_col in row.columns and not pd.isna(row[std_col].iloc[0]) else 0)
            else:
                means.append(0)
                stds.append(0)

        offset = (i - n_methods / 2 + 0.5) * width
        bars = ax.bar(x + offset, means, width, yerr=stds, label=method, capsize=3)

    ax.set_xlabel("Imbalance Factor")
    ax.set_ylabel(metric.replace("_", " ").title())
    ax.set_title(f"{dataset} — {metric.replace('_', ' ').title()}")
    ax.set_xticks(x)
    ax.set_xticklabels([str(f) for f in ifs])
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    fname = f"{dataset}_{metric}.png"
    fig.savefig(os.path.join(output_dir, fname), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {fname}")


def plot_group_accuracy(df, dataset, output_dir):
    """Grouped bar chart: many/medium/few accuracy by method for one IF."""
    ds_df = df[df["dataset"] == dataset]
    if ds_df.empty:
        return

    # Pick the largest IF for this plot
    target_if = ds_df["imbalance_factor"].max()
    subset = ds_df[ds_df["imbalance_factor"] == target_if]

    methods = sorted(subset["method"].unique())
    groups = ["many", "medium", "few"]
    n_methods = len(methods)

    fig, ax = plt.subplots(figsize=(max(6, n_methods * 1.5), 5))
    x = np.arange(n_methods)
    width = 0.25

    for i, group in enumerate(groups):
        col = f"{group}_acc_mean"
        vals = []
        for m in methods:
            row = subset[subset["method"] == m]
            if not row.empty and col in row.columns:
                vals.append(float(row[col].iloc[0]) if not pd.isna(row[col].iloc[0]) else 0)
            else:
                vals.append(0)
        ax.bar(x + (i - 1) * width, vals, width, label=group.title())

    ax.set_xlabel("Method")
    ax.set_ylabel("Accuracy")
    ax.set_title(f"{dataset} IF={target_if} — Many/Medium/Few Accuracy")
    ax.set_xticks(x)
    ax.set_xticklabels(methods, rotation=30, ha="right")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    fname = f"{dataset}_group_acc_if{target_if}.png"
    fig.savefig(os.path.join(output_dir, fname), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {fname}")


def main():
    parser = argparse.ArgumentParser(description="Plot experiment results")
    parser.add_argument("--input", default="outputs/summary/aggregated_results.csv")
    parser.add_argument("--output", default="outputs/summary/plots")
    args = parser.parse_args()

    if not os.path.isfile(args.input):
        print(f"Input file not found: {args.input}")
        print("Run scripts/summarize_results.py first.")
        return

    os.makedirs(args.output, exist_ok=True)
    df = pd.read_csv(args.input)
    print(f"Loaded {len(df)} rows from {args.input}")

    datasets = df["dataset"].unique()
    metrics = ["top1_acc", "balanced_acc", "macro_f1", "ece"]

    for dataset in datasets:
        print(f"\nPlotting for {dataset}...")
        for metric in metrics:
            if f"{metric}_mean" in df.columns:
                plot_method_comparison(df, dataset, metric, args.output)
        plot_group_accuracy(df, dataset, args.output)

    print(f"\nAll plots saved to: {args.output}")


if __name__ == "__main__":
    main()
