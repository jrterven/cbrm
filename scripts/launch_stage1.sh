#!/usr/bin/env bash
# ============================================================
# launch_stage1.sh — Launch Stage-1 training in a named tmux session
#
# Usage:
#   bash scripts/launch_stage1.sh --config cifar100lt_bs_if100 --seed 1 --gpu 0
#   bash scripts/launch_stage1.sh --config cifar100lt_ce_if100 --seed 1 --ddp 0,1,2,3
# ============================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
CONDA_ENV="cbrm"

# Defaults
CONFIG=""
SEED=1
GPU=""
DDP_GPUS=""
SESSION_NAME=""
EXTRA_ARGS=""

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --config)  CONFIG="$2"; shift 2 ;;
        --seed)    SEED="$2"; shift 2 ;;
        --gpu)     GPU="$2"; shift 2 ;;
        --ddp)     DDP_GPUS="$2"; shift 2 ;;
        --session) SESSION_NAME="$2"; shift 2 ;;
        *)         EXTRA_ARGS="$EXTRA_ARGS $1"; shift ;;
    esac
done

if [[ -z "$CONFIG" ]]; then
    echo "Usage: bash scripts/launch_stage1.sh --config <experiment_config> --seed <seed> [--gpu <id> | --ddp <id,id,...>]"
    echo ""
    echo "Examples:"
    echo "  bash scripts/launch_stage1.sh --config cifar100lt_bs_if100 --seed 1 --gpu 0"
    echo "  bash scripts/launch_stage1.sh --config cifar100lt_ce_if100 --seed 1 --ddp 0,1,2,3"
    exit 1
fi

# Session name
if [[ -z "$SESSION_NAME" ]]; then
    SESSION_NAME="s1_${CONFIG}_s${SEED}"
fi

# Log file
LOG_DIR="$PROJECT_ROOT/logs"
mkdir -p "$LOG_DIR"
LOGFILE="$LOG_DIR/${SESSION_NAME}.log"

echo "=== Launch Stage 1 ==="
echo "Config:  $CONFIG"
echo "Seed:    $SEED"
echo "Session: $SESSION_NAME"
echo "Log:     $LOGFILE"

if [[ -n "$DDP_GPUS" ]]; then
    # Multi-GPU DDP mode
    NUM_GPUS=$(echo "$DDP_GPUS" | tr ',' '\n' | wc -l)
    CMD="cd $PROJECT_ROOT && CUDA_VISIBLE_DEVICES=$DDP_GPUS OMP_NUM_THREADS=4 \
        conda run --no-capture-output -n $CONDA_ENV \
        torchrun --nproc_per_node=$NUM_GPUS scripts/train_stage1.py \
        experiment=$CONFIG seed=$SEED $EXTRA_ARGS 2>&1 | tee $LOGFILE"
    echo "Mode:    DDP ($NUM_GPUS GPUs: $DDP_GPUS)"
else
    # Single GPU mode
    GPU=${GPU:-0}
    CMD="cd $PROJECT_ROOT && CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=4 \
        conda run --no-capture-output -n $CONDA_ENV \
        python scripts/train_stage1.py \
        experiment=$CONFIG seed=$SEED $EXTRA_ARGS 2>&1 | tee $LOGFILE"
    echo "Mode:    Single GPU ($GPU)"
fi

# Launch in tmux
tmux new-session -d -s "$SESSION_NAME" -n train 2>/dev/null || true
tmux send-keys -t "${SESSION_NAME}:train" "$CMD" Enter

echo ""
echo "Launched! Attach with:"
echo "  tmux attach -t $SESSION_NAME"
