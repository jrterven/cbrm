#!/usr/bin/env bash
# ============================================================
# launch_stage2.sh — Launch Stage-2 (cRT or CBRM) training in tmux
#
# Usage:
#   bash scripts/launch_stage2.sh --config cifar100lt_cbrm_bs_if100_stage2 \
#       --seed 1 --gpu 0 --checkpoint outputs/cifar100_cbrm_bs_if100_s1_seed1/best.pt
#
#   bash scripts/launch_stage2.sh --config cifar100lt_crt_if100_stage2 \
#       --seed 1 --gpu 1 --checkpoint outputs/cifar100_crt_if100_s1_seed1/best.pt
# ============================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
CONDA_ENV="cbrm"

# Defaults
CONFIG=""
SEED=1
GPU="0"
DDP_GPUS=""
CHECKPOINT=""
SESSION_NAME=""
EXTRA_ARGS=""

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --config)      CONFIG="$2"; shift 2 ;;
        --seed)        SEED="$2"; shift 2 ;;
        --gpu)         GPU="$2"; shift 2 ;;
        --ddp)         DDP_GPUS="$2"; shift 2 ;;
        --checkpoint)  CHECKPOINT="$2"; shift 2 ;;
        --session)     SESSION_NAME="$2"; shift 2 ;;
        *)             EXTRA_ARGS="$EXTRA_ARGS $1"; shift ;;
    esac
done

if [[ -z "$CONFIG" ]] || [[ -z "$CHECKPOINT" ]]; then
    echo "Usage: bash scripts/launch_stage2.sh --config <experiment> --checkpoint <path> --seed <seed> [--gpu <id>]"
    echo ""
    echo "Examples:"
    echo "  bash scripts/launch_stage2.sh --config cifar100lt_cbrm_bs_if100_stage2 \\"
    echo "      --checkpoint outputs/cifar100_cbrm_bs_if100_s1_seed1/best.pt --seed 1 --gpu 0"
    exit 1
fi

# Session name
if [[ -z "$SESSION_NAME" ]]; then
    SESSION_NAME="s2_${CONFIG}_s${SEED}"
fi

# Log file
LOG_DIR="$PROJECT_ROOT/logs"
mkdir -p "$LOG_DIR"
LOGFILE="$LOG_DIR/${SESSION_NAME}.log"

echo "=== Launch Stage 2 ==="
echo "Config:     $CONFIG"
echo "Checkpoint: $CHECKPOINT"
echo "Seed:       $SEED"
echo "Session:    $SESSION_NAME"
echo "Log:        $LOGFILE"

if [[ -n "$DDP_GPUS" ]]; then
    NUM_GPUS=$(echo "$DDP_GPUS" | tr ',' '\n' | wc -l)
    CMD="cd $PROJECT_ROOT && CUDA_VISIBLE_DEVICES=$DDP_GPUS OMP_NUM_THREADS=4 \
        conda run --no-capture-output -n $CONDA_ENV \
        torchrun --nproc_per_node=$NUM_GPUS scripts/train_stage2.py \
        experiment=$CONFIG seed=$SEED stage1_checkpoint=$CHECKPOINT $EXTRA_ARGS 2>&1 | tee $LOGFILE"
    echo "Mode:       DDP ($NUM_GPUS GPUs)"
else
    CMD="cd $PROJECT_ROOT && CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=4 \
        conda run --no-capture-output -n $CONDA_ENV \
        python scripts/train_stage2.py \
        experiment=$CONFIG seed=$SEED stage1_checkpoint=$CHECKPOINT $EXTRA_ARGS 2>&1 | tee $LOGFILE"
    echo "Mode:       Single GPU ($GPU)"
fi

tmux new-session -d -s "$SESSION_NAME" -n train 2>/dev/null || true
tmux send-keys -t "${SESSION_NAME}:train" "$CMD" Enter

echo ""
echo "Launched! Attach with:"
echo "  tmux attach -t $SESSION_NAME"
