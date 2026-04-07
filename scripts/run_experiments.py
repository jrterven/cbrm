#!/usr/bin/env python
"""Experiment runner and GPU scheduler.

Queues experiments, assigns them to available GPUs, launches them inside
tmux windows, and avoids overcommitting GPU memory.

Usage:
    python scripts/run_experiments.py --suite cifar100lt_main --gpus 0 1 2 3
    python scripts/run_experiments.py --suite cifar100lt_ablations --gpus 0 1 2 3
    python scripts/run_experiments.py --suite cifar10lt_main --gpus 0 1
    python scripts/run_experiments.py --suite smoke_test --gpus 0
"""
import argparse
import itertools
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONDA_ENV = "cbrm"


@dataclass
class Experiment:
    name: str
    command: str
    gpu: Optional[int] = None
    stage: int = 1
    depends_on: Optional[str] = None  # name of experiment that must finish first


def make_stage1_cmd(experiment_cfg: str, seed: int, extra: str = "") -> str:
    """Build a stage-1 training command."""
    return (
        f"conda run --no-capture-output -n {CONDA_ENV} python scripts/train_stage1.py "
        f"experiment={experiment_cfg} seed={seed} {extra}"
    )


def make_stage2_cmd(experiment_cfg: str, seed: int, s1_checkpoint: str, extra: str = "") -> str:
    """Build a stage-2 training command."""
    return (
        f"conda run --no-capture-output -n {CONDA_ENV} python scripts/train_stage2.py "
        f"experiment={experiment_cfg} seed={seed} stage1_checkpoint={s1_checkpoint} {extra}"
    )


# ============================================================
# Experiment suite definitions
# ============================================================

def suite_cifar100lt_main(seeds: List[int], ifs: List[int]) -> List[Experiment]:
    """Primary CIFAR-100-LT experiments."""
    exps = []
    for seed, imf in itertools.product(seeds, ifs):
        sf = f"dataset.imbalance_factor={imf}"
        tag = f"if{imf}_s{seed}"

        # Single-stage baselines
        for method, ecfg in [
            ("ce", "cifar100lt_ce_if100"),
            ("focal", "cifar100lt_focal_if100"),
            ("ldam", "cifar100lt_ldam_if100"),
            ("bs", "cifar100lt_bs_if100"),
        ]:
            exps.append(Experiment(
                name=f"{method}_{tag}",
                command=make_stage1_cmd(ecfg, seed, sf),
                stage=1,
            ))

        # cRT: stage 1
        crt_s1_name = f"crt_s1_{tag}"
        crt_s1_out = f"outputs/cifar100_crt_if{imf}_s1_seed{seed}"
        exps.append(Experiment(
            name=crt_s1_name,
            command=make_stage1_cmd("cifar100lt_crt_if100_stage1", seed, sf),
            stage=1,
        ))
        # cRT: stage 2
        exps.append(Experiment(
            name=f"crt_s2_{tag}",
            command=make_stage2_cmd(
                "cifar100lt_crt_if100_stage2", seed,
                f"{crt_s1_out}/best.pt", sf,
            ),
            stage=2,
            depends_on=crt_s1_name,
        ))

        # CBRM-BS: stage 1
        cbrm_s1_name = f"cbrm_bs_s1_{tag}"
        cbrm_s1_out = f"outputs/cifar100_cbrm_bs_if{imf}_s1_seed{seed}"
        exps.append(Experiment(
            name=cbrm_s1_name,
            command=make_stage1_cmd("cifar100lt_cbrm_bs_if100_stage1", seed, sf),
            stage=1,
        ))
        # CBRM-BS: stage 2
        exps.append(Experiment(
            name=f"cbrm_bs_s2_{tag}",
            command=make_stage2_cmd(
                "cifar100lt_cbrm_bs_if100_stage2", seed,
                f"{cbrm_s1_out}/best.pt", sf,
            ),
            stage=2,
            depends_on=cbrm_s1_name,
        ))

    return exps


def suite_cifar10lt_main(seeds: List[int], ifs: List[int]) -> List[Experiment]:
    """Primary CIFAR-10-LT experiments: CE, Focal, BS, cRT, CBRM-BS."""
    exps = []
    for seed, imf in itertools.product(seeds, ifs):
        sf = f"dataset.imbalance_factor={imf}"
        tag = f"if{imf}_s{seed}"

        # Single-stage baselines
        for method, ecfg in [
            ("ce", "cifar10lt_ce_if100"),
            ("focal", "cifar10lt_focal_if100"),
            ("bs", "cifar10lt_bs_if100"),
        ]:
            exps.append(Experiment(
                name=f"c10_{method}_{tag}",
                command=make_stage1_cmd(ecfg, seed, sf),
                stage=1,
            ))

        # cRT: stage 1
        crt_s1_name = f"c10_crt_s1_{tag}"
        crt_s1_out = f"outputs/cifar10_crt_if{imf}_s1_seed{seed}"
        exps.append(Experiment(
            name=crt_s1_name,
            command=make_stage1_cmd("cifar10lt_crt_if100_stage1", seed, sf),
            stage=1,
        ))
        # cRT: stage 2
        exps.append(Experiment(
            name=f"c10_crt_s2_{tag}",
            command=make_stage2_cmd(
                "cifar10lt_crt_if100_stage2", seed,
                f"{crt_s1_out}/best.pt", sf,
            ),
            stage=2,
            depends_on=crt_s1_name,
        ))

        # CBRM-BS: stage 1
        cbrm_s1_name = f"c10_cbrm_s1_{tag}"
        cbrm_s1_out = f"outputs/cifar10_cbrm_bs_if{imf}_s1_seed{seed}"
        exps.append(Experiment(
            name=cbrm_s1_name,
            command=make_stage1_cmd("cifar10lt_cbrm_bs_if100_stage1", seed, sf),
            stage=1,
        ))
        # CBRM-BS: stage 2
        exps.append(Experiment(
            name=f"c10_cbrm_s2_{tag}",
            command=make_stage2_cmd(
                "cifar10lt_cbrm_bs_if100_stage2", seed,
                f"{cbrm_s1_out}/best.pt", sf,
            ),
            stage=2,
            depends_on=cbrm_s1_name,
        ))

    return exps


def suite_cifar100lt_ablations() -> List[Experiment]:
    """Ablation study on CIFAR-100-LT IF=100, seed=1."""
    seed = 1
    s1_out = "outputs/cifar100_cbrm_bs_if100_s1_seed1"
    s1_ckpt = f"{s1_out}/best.pt"
    base = "cifar100lt_cbrm_bs_if100_stage2"

    ablations = [
        ("abl_mean_risk", "cbrm.alpha=null"),
        ("abl_topk_risk", "cbrm.alpha=0.25"),
        ("abl_M1", "cbrm.num_prototypes=1"),
        ("abl_M2", "cbrm.num_prototypes=2"),
        ("abl_M4", "cbrm.num_prototypes=4"),
        ("abl_no_probes", "cbrm.lambda_cbr=0.0"),
        ("abl_random_neg", "cbrm.negative_strategy=random"),
        ("abl_no_tangent", "cbrm.use_tangent_thickening=false"),
        ("abl_full_freeze", "train.freeze_backbone=true train.unfreeze_last_block=false"),
        ("abl_last_block", "train.freeze_backbone=false train.unfreeze_last_block=true"),
        ("abl_fixed_gamma", "cbrm.margin_type=fixed"),
        ("abl_adaptive_gamma", "cbrm.margin_type=frequency_adaptive"),
    ]

    # First ensure stage-1 exists
    exps = [Experiment(
        name="abl_cbrm_s1",
        command=make_stage1_cmd("cifar100lt_cbrm_bs_if100_stage1", seed, ""),
        stage=1,
    )]

    for abl_name, overrides in ablations:
        exps.append(Experiment(
            name=abl_name,
            command=make_stage2_cmd(base, seed, s1_ckpt, overrides + f" output_dir=outputs/{abl_name}"),
            stage=2,
            depends_on="abl_cbrm_s1",
        ))

    return exps


def suite_smoke_test() -> List[Experiment]:
    """Quick smoke test: 2 epochs of stage-1, 2 epochs of stage-2."""
    return [
        Experiment(
            name="smoke_s1",
            command=make_stage1_cmd(
                "cifar100lt_bs_if100", 1,
                "train.epochs=2 train.save_every=1 logging.comet.enabled=false",
            ),
            stage=1,
        ),
        Experiment(
            name="smoke_s2",
            command=make_stage2_cmd(
                "cifar100lt_cbrm_bs_if100_stage2", 1,
                "outputs/cifar100_bs_if100_seed1/best.pt",
                "train.epochs=2 train.save_every=1 cbrm.warmup_epochs=0 logging.comet.enabled=false",
            ),
            stage=2,
            depends_on="smoke_s1",
        ),
    ]


SUITES = {
    "cifar100lt_main": lambda: suite_cifar100lt_main([1, 2, 3], [50, 100, 200]),
    "cifar10lt_main": lambda: suite_cifar10lt_main([1, 2, 3], [50, 100, 200]),
    "cifar100lt_ablations": suite_cifar100lt_ablations,
    "smoke_test": suite_smoke_test,
}


# ============================================================
# Scheduler
# ============================================================

def launch_in_tmux(session: str, window: str, command: str, gpu: int, cwd: str) -> None:
    """Launch a command in a named tmux window with CUDA_VISIBLE_DEVICES set."""
    full_cmd = f"cd {cwd} && CUDA_VISIBLE_DEVICES={gpu} OMP_NUM_THREADS=4 {command}"
    # Create window
    subprocess.run(
        ["tmux", "new-window", "-t", session, "-n", window],
        capture_output=True,
    )
    # Send command
    subprocess.run(
        ["tmux", "send-keys", "-t", f"{session}:{window}", full_cmd, "Enter"],
        capture_output=True,
    )


def check_tmux_window_done(session: str, window: str) -> bool:
    """Check if a tmux window's process has finished."""
    result = subprocess.run(
        ["tmux", "list-panes", "-t", f"{session}:{window}", "-F", "#{pane_current_command}"],
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        return True  # Window doesn't exist = done
    cmd = result.stdout.strip()
    return cmd in ("bash", "zsh", "sh", "")


def main():
    parser = argparse.ArgumentParser(description="Experiment runner & GPU scheduler")
    parser.add_argument("--suite", required=True, choices=list(SUITES.keys()))
    parser.add_argument("--gpus", type=int, nargs="+", default=[0, 1, 2, 3])
    parser.add_argument("--session", default="cbrm_suite", help="tmux session name")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without running")
    parser.add_argument("--max-per-gpu", type=int, default=1, help="Max concurrent jobs per GPU")
    parser.add_argument("--poll-interval", type=int, default=30, help="Seconds between polls")
    args = parser.parse_args()

    experiments = SUITES[args.suite]()
    print(f"Suite '{args.suite}': {len(experiments)} experiments")

    # Save manifest
    manifest_dir = os.path.join(PROJECT_ROOT, "logs")
    os.makedirs(manifest_dir, exist_ok=True)
    manifest = []
    for e in experiments:
        manifest.append({"name": e.name, "command": e.command, "stage": e.stage, "depends_on": e.depends_on})
    manifest_path = os.path.join(manifest_dir, f"manifest_{args.suite}.json")
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"Manifest saved: {manifest_path}")

    if args.dry_run:
        for e in experiments:
            dep = f" (after {e.depends_on})" if e.depends_on else ""
            print(f"  [{e.name}]{dep}: {e.command}")
        return

    # Create tmux session
    subprocess.run(["tmux", "kill-session", "-t", args.session], capture_output=True)
    subprocess.run(["tmux", "new-session", "-d", "-s", args.session, "-n", "scheduler"])

    # Schedule experiments
    completed = set()
    running: Dict[str, int] = {}  # name -> gpu
    queue = list(experiments)
    gpu_cycle = itertools.cycle(args.gpus)

    print(f"Scheduling on GPUs: {args.gpus}")

    while queue or running:
        # Check for completed jobs
        done_names = []
        for name in list(running):
            if check_tmux_window_done(args.session, name):
                done_names.append(name)

        for name in done_names:
            gpu = running.pop(name)
            completed.add(name)
            print(f"  [DONE] {name} (GPU {gpu})")

        # Count jobs per GPU
        gpu_load = {g: 0 for g in args.gpus}
        for name, gpu in running.items():
            gpu_load[gpu] = gpu_load.get(gpu, 0) + 1

        # Launch ready experiments
        still_queued = []
        for exp in queue:
            # Check dependency
            if exp.depends_on and exp.depends_on not in completed:
                still_queued.append(exp)
                continue

            # Find a free GPU
            free_gpu = None
            for g in args.gpus:
                if gpu_load.get(g, 0) < args.max_per_gpu:
                    free_gpu = g
                    break

            if free_gpu is None:
                still_queued.append(exp)
                continue

            # Launch
            print(f"  [LAUNCH] {exp.name} -> GPU {free_gpu}")
            launch_in_tmux(args.session, exp.name, exp.command, free_gpu, PROJECT_ROOT)
            running[exp.name] = free_gpu
            gpu_load[free_gpu] = gpu_load.get(free_gpu, 0) + 1

        queue = still_queued

        if queue or running:
            time.sleep(args.poll_interval)

    print(f"\nAll {len(experiments)} experiments complete!")
    print(f"tmux session: {args.session}")
    print(f"  tmux attach -t {args.session}")


if __name__ == "__main__":
    main()
