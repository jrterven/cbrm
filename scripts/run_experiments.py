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
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONDA_ENV = "cbrm"


def _detect_resume(output_dir: str, target_epochs: int = 200) -> tuple:
    """Check if a run exists and whether it's complete or resumable.

    Returns:
        (status, resume_flag)
        status: 'complete', 'partial', or 'new'
        resume_flag: string to append to command, or ''
    """
    abs_dir = os.path.join(PROJECT_ROOT, output_dir)
    best_pt = os.path.join(abs_dir, "best.pt")
    last_pt = os.path.join(abs_dir, "last.pt")
    latest_epoch_pt = None
    latest_epoch = -1
    if os.path.isdir(abs_dir):
        for fname in os.listdir(abs_dir):
            if not (fname.startswith("epoch_") and fname.endswith(".pt")):
                continue
            try:
                epoch_num = int(fname[len("epoch_"):-len(".pt")])
            except ValueError:
                continue
            if epoch_num > latest_epoch:
                latest_epoch = epoch_num
                latest_epoch_pt = os.path.join(abs_dir, fname)

    # Check CSV log for actual last epoch trained
    csv_path = os.path.join(abs_dir, "training_log.csv")
    max_epoch_csv = -1
    if os.path.isfile(csv_path):
        import csv
        try:
            with open(csv_path) as f:
                reader = csv.DictReader(f)
                for row in reader:
                    try:
                        ep = int(row.get('epoch', -1))
                        if ep > max_epoch_csv:
                            max_epoch_csv = ep
                    except (ValueError, TypeError):
                        pass
        except Exception:
            pass

    if max_epoch_csv >= target_epochs - 1:
        return 'complete', ''

    # Prefer the most recent checkpoint, not the best-metric checkpoint
    resume_pt = None
    if latest_epoch_pt is not None:
        resume_pt = latest_epoch_pt
    elif os.path.isfile(last_pt):
        resume_pt = last_pt
    elif os.path.isfile(best_pt):
        resume_pt = best_pt
    if resume_pt is not None:
        return 'partial', f'resume={resume_pt}'

    return 'new', ''


@dataclass
class Experiment:
    name: str
    command: str
    gpu: Optional[int] = None
    stage: int = 1
    depends_on: Optional[str] = None  # name of experiment that must finish first


def make_stage1_cmd(experiment_cfg: str, seed: int, extra: str = "", output_dir: str = "") -> str:
    """Build a stage-1 training command with auto-resume."""
    resume_flag = ''
    if output_dir:
        status, resume_flag = _detect_resume(output_dir)
        if status == 'complete':
            return ''  # empty = skip
    return (
        f"conda run --no-capture-output -n {CONDA_ENV} python scripts/train_stage1.py "
        f"experiment={experiment_cfg} seed={seed} {extra} {resume_flag}"
    ).strip()


def make_stage2_cmd(experiment_cfg: str, seed: int, s1_checkpoint: str, extra: str = "", output_dir: str = "") -> str:
    """Build a stage-2 training command with auto-resume."""
    resume_flag = ''
    if output_dir:
        status, resume_flag = _detect_resume(output_dir, target_epochs=40)
        if status == 'complete':
            return ''  # empty = skip
    return (
        f"conda run --no-capture-output -n {CONDA_ENV} python scripts/train_stage2.py "
        f"experiment={experiment_cfg} seed={seed} stage1_checkpoint={s1_checkpoint} {extra} {resume_flag}"
    ).strip()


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
        method_dirs = {
            "ce": f"outputs/cifar100_ce_if{imf}_seed{seed}",
            "focal": f"outputs/cifar100_focal_if{imf}_seed{seed}",
            "ldam": f"outputs/cifar100_ldam_if{imf}_seed{seed}",
            "bs": f"outputs/cifar100_balanced_softmax_if{imf}_seed{seed}",
        }
        for method, ecfg in [
            ("ce", "cifar100lt_ce_if100"),
            ("focal", "cifar100lt_focal_if100"),
            ("ldam", "cifar100lt_ldam_if100"),
            ("bs", "cifar100lt_bs_if100"),
        ]:
            cmd = make_stage1_cmd(ecfg, seed, sf, output_dir=method_dirs[method])
            if cmd:  # empty = already complete
                exps.append(Experiment(
                    name=f"{method}_{tag}",
                    command=cmd,
                    stage=1,
                ))

        # cRT: stage 1
        crt_s1_name = f"crt_s1_{tag}"
        crt_s1_out = f"outputs/cifar100_crt_if{imf}_s1_seed{seed}"
        crt_s1_cmd = make_stage1_cmd("cifar100lt_crt_if100_stage1", seed, sf, output_dir=crt_s1_out)
        crt_s1_done = (crt_s1_cmd == '')  # already complete
        if crt_s1_cmd:
            exps.append(Experiment(
                name=crt_s1_name,
                command=crt_s1_cmd,
                stage=1,
            ))
        # cRT: stage 2
        crt_s2_out = f"outputs/cifar100_crt_if{imf}_s2_seed{seed}"
        cmd = make_stage2_cmd(
            "cifar100lt_crt_if100_stage2", seed,
            f"{crt_s1_out}/best.pt", sf, output_dir=crt_s2_out,
        )
        if cmd:
            exps.append(Experiment(
                name=f"crt_s2_{tag}",
                command=cmd,
                stage=2,
                depends_on=None if crt_s1_done else crt_s1_name,
            ))

        # CBRM-BS: stage 1
        cbrm_s1_name = f"cbrm_bs_s1_{tag}"
        cbrm_s1_out = f"outputs/cifar100_cbrm_bs_if{imf}_s1_seed{seed}"
        cbrm_s1_cmd = make_stage1_cmd("cifar100lt_cbrm_bs_if100_stage1", seed, sf, output_dir=cbrm_s1_out)
        cbrm_s1_done = (cbrm_s1_cmd == '')
        if cbrm_s1_cmd:
            exps.append(Experiment(
                name=cbrm_s1_name,
                command=cbrm_s1_cmd,
                stage=1,
            ))
        # CBRM-BS: stage 2
        cbrm_s2_out = f"outputs/cifar100_cbrm_bs_if{imf}_s2_seed{seed}"
        cmd = make_stage2_cmd(
            "cifar100lt_cbrm_bs_if100_stage2", seed,
            f"{cbrm_s1_out}/best.pt", sf, output_dir=cbrm_s2_out,
        )
        if cmd:
            exps.append(Experiment(
                name=f"cbrm_bs_s2_{tag}",
                command=cmd,
                stage=2,
                depends_on=None if cbrm_s1_done else cbrm_s1_name,
            ))

    return exps


def suite_cifar10lt_main(seeds: List[int], ifs: List[int]) -> List[Experiment]:
    """Primary CIFAR-10-LT experiments: CE, Focal, BS, cRT, CBRM-BS."""
    exps = []
    for seed, imf in itertools.product(seeds, ifs):
        sf = f"dataset.imbalance_factor={imf}"
        tag = f"if{imf}_s{seed}"

        # Single-stage baselines
        method_dirs = {
            "ce": f"outputs/cifar10_ce_if{imf}_seed{seed}",
            "focal": f"outputs/cifar10_focal_if{imf}_seed{seed}",
            "bs": f"outputs/cifar10_balanced_softmax_if{imf}_seed{seed}",
        }
        for method, ecfg in [
            ("ce", "cifar10lt_ce_if100"),
            ("focal", "cifar10lt_focal_if100"),
            ("bs", "cifar10lt_bs_if100"),
        ]:
            cmd = make_stage1_cmd(ecfg, seed, sf, output_dir=method_dirs[method])
            if cmd:
                exps.append(Experiment(
                    name=f"c10_{method}_{tag}",
                    command=cmd,
                    stage=1,
                ))

        # cRT: stage 1
        crt_s1_name = f"c10_crt_s1_{tag}"
        crt_s1_out = f"outputs/cifar10_crt_if{imf}_s1_seed{seed}"
        crt_s1_cmd = make_stage1_cmd("cifar10lt_crt_if100_stage1", seed, sf, output_dir=crt_s1_out)
        crt_s1_done = (crt_s1_cmd == '')
        if crt_s1_cmd:
            exps.append(Experiment(
                name=crt_s1_name,
                command=crt_s1_cmd,
                stage=1,
            ))
        # cRT: stage 2
        crt_s2_out = f"outputs/cifar10_crt_if{imf}_s2_seed{seed}"
        cmd = make_stage2_cmd(
            "cifar10lt_crt_if100_stage2", seed,
            f"{crt_s1_out}/best.pt", sf, output_dir=crt_s2_out,
        )
        if cmd:
            exps.append(Experiment(
                name=f"c10_crt_s2_{tag}",
                command=cmd,
                stage=2,
                depends_on=None if crt_s1_done else crt_s1_name,
            ))

        # CBRM-BS: stage 1
        cbrm_s1_name = f"c10_cbrm_s1_{tag}"
        cbrm_s1_out = f"outputs/cifar10_cbrm_bs_if{imf}_s1_seed{seed}"
        cbrm_s1_cmd = make_stage1_cmd("cifar10lt_cbrm_bs_if100_stage1", seed, sf, output_dir=cbrm_s1_out)
        cbrm_s1_done = (cbrm_s1_cmd == '')
        if cbrm_s1_cmd:
            exps.append(Experiment(
                name=cbrm_s1_name,
                command=cbrm_s1_cmd,
                stage=1,
            ))
        # CBRM-BS: stage 2
        cbrm_s2_out = f"outputs/cifar10_cbrm_bs_if{imf}_s2_seed{seed}"
        cmd = make_stage2_cmd(
            "cifar10lt_cbrm_bs_if100_stage2", seed,
            f"{cbrm_s1_out}/best.pt", sf, output_dir=cbrm_s2_out,
        )
        if cmd:
            exps.append(Experiment(
                name=f"c10_cbrm_s2_{tag}",
                command=cmd,
                stage=2,
                depends_on=None if cbrm_s1_done else cbrm_s1_name,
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

    exps = []

    # Check if stage-1 already complete
    s1_cmd = make_stage1_cmd("cifar100lt_cbrm_bs_if100_stage1", seed, "", output_dir=s1_out)
    s1_done = (s1_cmd == '')
    if s1_cmd:
        exps.append(Experiment(
            name="abl_cbrm_s1",
            command=s1_cmd,
            stage=1,
        ))

    for abl_name, overrides in ablations:
        abl_out = f"outputs/{abl_name}"
        cmd = make_stage2_cmd(base, seed, s1_ckpt, overrides + f" output_dir={abl_out}", output_dir=abl_out)
        if cmd:
            exps.append(Experiment(
                name=abl_name,
                command=cmd,
                stage=2,
                depends_on=None if s1_done else "abl_cbrm_s1",
            ))

    return exps


def suite_imagenetlt_main(seeds: List[int]) -> List[Experiment]:
    """Primary ImageNet-LT experiments: CE, BS, cRT, CBRM-BS.

    ImageNet-LT uses a fixed imbalance factor (~256), so no IF sweep.
    Uses ResNet-50 backbone and ImageNet-scale training configs.
    """
    exps = []
    for seed in seeds:
        tag = f"s{seed}"

        # Single-stage baselines: CE, BS
        method_dirs = {
            "ce": f"outputs/imagenet_ce_seed{seed}",
            "bs": f"outputs/imagenet_balanced_softmax_seed{seed}",
        }
        for method, ecfg in [
            ("ce", "imagenetlt_ce"),
            ("bs", "imagenetlt_bs"),
        ]:
            cmd = make_stage1_cmd(ecfg, seed, "", output_dir=method_dirs[method])
            if cmd:
                exps.append(Experiment(
                    name=f"inet_{method}_{tag}",
                    command=cmd,
                    stage=1,
                ))

        # cRT: stage 1
        crt_s1_name = f"inet_crt_s1_{tag}"
        crt_s1_out = f"outputs/imagenet_crt_s1_seed{seed}"
        crt_s1_cmd = make_stage1_cmd("imagenetlt_crt_stage1", seed, "", output_dir=crt_s1_out)
        crt_s1_done = (crt_s1_cmd == '')
        if crt_s1_cmd:
            exps.append(Experiment(
                name=crt_s1_name,
                command=crt_s1_cmd,
                stage=1,
            ))
        # cRT: stage 2
        crt_s2_out = f"outputs/imagenet_crt_s2_seed{seed}"
        cmd = make_stage2_cmd(
            "imagenetlt_crt_stage2", seed,
            f"{crt_s1_out}/best.pt", "", output_dir=crt_s2_out,
        )
        if cmd:
            exps.append(Experiment(
                name=f"inet_crt_s2_{tag}",
                command=cmd,
                stage=2,
                depends_on=None if crt_s1_done else crt_s1_name,
            ))

        # CBRM-BS: stage 1
        cbrm_s1_name = f"inet_cbrm_s1_{tag}"
        cbrm_s1_out = f"outputs/imagenet_cbrm_bs_s1_seed{seed}"
        cbrm_s1_cmd = make_stage1_cmd("imagenetlt_cbrm_bs_stage1", seed, "", output_dir=cbrm_s1_out)
        cbrm_s1_done = (cbrm_s1_cmd == '')
        if cbrm_s1_cmd:
            exps.append(Experiment(
                name=cbrm_s1_name,
                command=cbrm_s1_cmd,
                stage=1,
            ))
        # CBRM-BS: stage 2
        cbrm_s2_out = f"outputs/imagenet_cbrm_bs_s2_seed{seed}"
        cmd = make_stage2_cmd(
            "imagenetlt_cbrm_bs_stage2", seed,
            f"{cbrm_s1_out}/best.pt", "", output_dir=cbrm_s2_out,
        )
        if cmd:
            exps.append(Experiment(
                name=f"inet_cbrm_s2_{tag}",
                command=cmd,
                stage=2,
                depends_on=None if cbrm_s1_done else cbrm_s1_name,
            ))

    return exps


def suite_placeslt_main(seeds: List[int]) -> List[Experiment]:
    """Primary Places-LT experiments: CE, BS, cRT, CBRM-BS.

    Places-LT has 365 classes, IF=996, ResNet-50 backbone.
    """
    exps = []
    for seed in seeds:
        tag = f"s{seed}"

        # Single-stage baselines: CE, BS
        method_dirs = {
            "ce": f"outputs/places_ce_seed{seed}",
            "bs": f"outputs/places_balanced_softmax_seed{seed}",
        }
        for method, ecfg in [
            ("ce", "placeslt_ce"),
            ("bs", "placeslt_bs"),
        ]:
            cmd = make_stage1_cmd(ecfg, seed, "", output_dir=method_dirs[method])
            if cmd:
                exps.append(Experiment(
                    name=f"places_{method}_{tag}",
                    command=cmd,
                    stage=1,
                ))

        # cRT: stage 1
        crt_s1_name = f"places_crt_s1_{tag}"
        crt_s1_out = f"outputs/places_crt_s1_seed{seed}"
        crt_s1_cmd = make_stage1_cmd("placeslt_crt_stage1", seed, "", output_dir=crt_s1_out)
        crt_s1_done = (crt_s1_cmd == '')
        if crt_s1_cmd:
            exps.append(Experiment(
                name=crt_s1_name,
                command=crt_s1_cmd,
                stage=1,
            ))
        # cRT: stage 2
        crt_s2_out = f"outputs/places_crt_s2_seed{seed}"
        cmd = make_stage2_cmd(
            "placeslt_crt_stage2", seed,
            f"{crt_s1_out}/best.pt", "", output_dir=crt_s2_out,
        )
        if cmd:
            exps.append(Experiment(
                name=f"places_crt_s2_{tag}",
                command=cmd,
                stage=2,
                depends_on=None if crt_s1_done else crt_s1_name,
            ))

        # CBRM-BS: stage 1
        cbrm_s1_name = f"places_cbrm_s1_{tag}"
        cbrm_s1_out = f"outputs/places_cbrm_bs_s1_seed{seed}"
        cbrm_s1_cmd = make_stage1_cmd("placeslt_cbrm_bs_stage1", seed, "", output_dir=cbrm_s1_out)
        cbrm_s1_done = (cbrm_s1_cmd == '')
        if cbrm_s1_cmd:
            exps.append(Experiment(
                name=cbrm_s1_name,
                command=cbrm_s1_cmd,
                stage=1,
            ))
        # CBRM-BS: stage 2
        cbrm_s2_out = f"outputs/places_cbrm_bs_s2_seed{seed}"
        cmd = make_stage2_cmd(
            "placeslt_cbrm_bs_stage2", seed,
            f"{cbrm_s1_out}/best.pt", "", output_dir=cbrm_s2_out,
        )
        if cmd:
            exps.append(Experiment(
                name=f"places_cbrm_s2_{tag}",
                command=cmd,
                stage=2,
                depends_on=None if cbrm_s1_done else cbrm_s1_name,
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
    "imagenetlt_main": lambda: suite_imagenetlt_main([1, 2, 3]),
    "placeslt_main": lambda: suite_placeslt_main([1, 2, 3]),
    "smoke_test": suite_smoke_test,
}


# ============================================================
# Scheduler
# ============================================================

def gpu_free_memory_mb(gpu_id: int) -> int:
    """Return free GPU memory in MB using nvidia-smi."""
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits",
             f"--id={gpu_id}"],
            capture_output=True, text=True, timeout=10,
        )
        return int(result.stdout.strip())
    except Exception:
        return 0


def launch_in_tmux(session: str, window: str, command: str, gpu: int, cwd: str) -> None:
    """Launch a command in a named tmux window with CUDA_VISIBLE_DEVICES set."""
    status_dir = os.path.join(PROJECT_ROOT, "logs", f"{session}_status")
    os.makedirs(status_dir, exist_ok=True)
    status_file = os.path.join(status_dir, f"{window}.exitcode")
    full_cmd = (
        f"cd {cwd} && rm -f {status_file} && "
        f"CUDA_VISIBLE_DEVICES={gpu} OMP_NUM_THREADS=4 {command}; "
        f"EXIT_CODE=$?; printf '%s' \"$EXIT_CODE\" > {status_file}"
    )
    # Create window (use unique index suffix to avoid duplicate names)
    win_idx = int(time.time() * 1000) % 100000
    subprocess.run(
        ["tmux", "new-window", "-t", session, "-n", f"{window}_{win_idx}"],
        capture_output=True,
    )
    # Rename to desired name (overwrite any existing)
    subprocess.run(
        ["tmux", "rename-window", "-t", f"{session}:{window}_{win_idx}", window],
        capture_output=True,
    )
    # Send command
    subprocess.run(
        ["tmux", "send-keys", "-t", f"{session}:{window}", full_cmd, "Enter"],
        capture_output=True,
    )


def check_tmux_window_status(session: str, window: str) -> str:
    """Return job status: 'running', 'success', or 'failed'.

    Uses the exit-code file as the source of truth for completion.
    Falls back to checking tmux window existence only to detect killed windows.
    """
    status_file = os.path.join(PROJECT_ROOT, "logs", f"{session}_status", f"{window}.exitcode")
    if os.path.isfile(status_file):
        try:
            with open(status_file) as f:
                exit_code = int(f.read().strip())
            return "success" if exit_code == 0 else "failed"
        except (OSError, ValueError):
            return "failed"

    # No exit-code file yet — check if the tmux window still exists
    result = subprocess.run(
        ["tmux", "list-panes", "-t", f"{session}:{window}"],
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        return "failed"  # window killed externally
    return "running"


def main():
    parser = argparse.ArgumentParser(description="Experiment runner & GPU scheduler")
    parser.add_argument("--suite", required=True, choices=list(SUITES.keys()))
    parser.add_argument("--gpus", type=int, nargs="+", default=[0, 1, 2, 3])
    parser.add_argument("--session", default="cbrm_suite", help="tmux session name")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without running")
    parser.add_argument("--max-per-gpu", type=int, default=1, help="Max concurrent jobs per GPU")
    parser.add_argument("--poll-interval", type=int, default=30, help="Seconds between polls")
    parser.add_argument("--min-gpu-mb", type=int, default=9000, help="Min free GPU MB to launch")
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

    # Reset scheduler status files for this session
    status_dir = os.path.join(PROJECT_ROOT, "logs", f"{args.session}_status")
    shutil.rmtree(status_dir, ignore_errors=True)
    os.makedirs(status_dir, exist_ok=True)

    # Create tmux session
    subprocess.run(["tmux", "kill-session", "-t", args.session], capture_output=True)
    subprocess.run(["tmux", "new-session", "-d", "-s", args.session, "-n", "scheduler"])

    # Schedule experiments
    completed = set()
    failed = set()
    skipped = set()
    running: Dict[str, int] = {}  # name -> gpu
    queue = list(experiments)
    gpu_cycle = itertools.cycle(args.gpus)

    print(f"Scheduling on GPUs: {args.gpus}")

    while queue or running:
        # Check for finished jobs
        finished_jobs = []
        for name in list(running):
            status = check_tmux_window_status(args.session, name)
            if status != "running":
                finished_jobs.append((name, status))

        for name, status in finished_jobs:
            gpu = running.pop(name)
            if status == "success":
                completed.add(name)
                print(f"  [DONE] {name} (GPU {gpu})")
            else:
                failed.add(name)
                print(f"  [FAILED] {name} (GPU {gpu})")

        # Wait for GPU memory to be freed before launching new jobs
        if finished_jobs:
            time.sleep(10)

        # Count jobs per GPU
        gpu_load = {g: 0 for g in args.gpus}
        for name, gpu in running.items():
            gpu_load[gpu] = gpu_load.get(gpu, 0) + 1

        # Launch ready experiments
        still_queued = []
        for exp in queue:
            # Check dependency
            if exp.depends_on:
                if exp.depends_on in failed or exp.depends_on in skipped:
                    skipped.add(exp.name)
                    print(f"  [SKIP] {exp.name} (dependency failed: {exp.depends_on})")
                    continue
                if exp.depends_on not in completed:
                    still_queued.append(exp)
                    continue

            # Find a free GPU (check both scheduler state AND actual memory)
            free_gpu = None
            for g in args.gpus:
                if gpu_load.get(g, 0) < args.max_per_gpu:
                    free_mb = gpu_free_memory_mb(g)
                    if free_mb < args.min_gpu_mb:
                        continue
                    free_gpu = g
                    break

            if free_gpu is None:
                still_queued.append(exp)
                continue

            # Launch
            print(f"  [LAUNCH] {exp.name} -> GPU {free_gpu} ({gpu_free_memory_mb(free_gpu)}MB free)")
            launch_in_tmux(args.session, exp.name, exp.command, free_gpu, PROJECT_ROOT)
            running[exp.name] = free_gpu
            gpu_load[free_gpu] = gpu_load.get(free_gpu, 0) + 1
            time.sleep(30)  # let process allocate GPU memory before next launch

        queue = still_queued

        if queue or running:
            time.sleep(args.poll_interval)

    if failed or skipped:
        print(
            f"\nSuite finished with issues: "
            f"{len(completed)} succeeded, {len(failed)} failed, {len(skipped)} skipped"
        )
        if failed:
            print("Failed experiments:")
            for name in sorted(failed):
                print(f"  - {name}")
        if skipped:
            print("Skipped experiments:")
            for name in sorted(skipped):
                print(f"  - {name}")
        sys.exit(1)

    print(f"\nAll {len(experiments)} experiments complete!")
    print(f"tmux session: {args.session}")
    print(f"  tmux attach -t {args.session}")


if __name__ == "__main__":
    main()
